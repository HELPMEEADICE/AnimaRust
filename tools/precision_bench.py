"""Serial Forge and native cold/hot benchmark. Run with the Forge interpreter -I -B."""
import argparse
from contextlib import redirect_stdout
import csv
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import struct
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from forge_bench import FILES, NEGATIVE, PROMPT, SOLVERS as FORGE_SOLVERS, isolate, worker_command
from benchmark_report import SOLVERS

GPU_FIELDS = ("timestamp,name,uuid,driver_version,memory.used,memory.total,temperature.gpu,"
              "clocks.sm,clocks.mem,utilization.gpu,utilization.memory,power.draw")
ENGINES = ("forge", "cuda", "vulkan")
MIB = 2**20


def write(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")


def table(path, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def statistics_row(values):
    ordered = sorted(values)
    if not ordered or not all(math.isfinite(v) and v >= 0 for v in ordered):
        raise ValueError("Invalid benchmark sample")

    def percentile(fraction):
        i = (len(ordered) - 1) * fraction
        low = math.floor(i)
        return ordered[low] + (ordered[math.ceil(i)] - ordered[low]) * (i - low)

    return dict(n=len(values), mean=statistics.fmean(values), median=statistics.median(values),
                p90=percentile(.90), p95=percentile(.95), stddev=statistics.pstdev(values),
                min=ordered[0], max=ordered[-1])


def runs(c):
    # Rotate the start order. The first image in every process is always cold.
    for index in range(c["cold"]):
        engines = c["engines"]
        offset = index % len(engines)
        count = 1 if index + 1 < c["cold"] else 1 + c["warmup"] + c["hot"]
        for backend in engines[offset:] + engines[:offset]:
            yield backend, index + 1, count


def gpu_sample(*, capability=False):
    fields = GPU_FIELDS + (",compute_cap" if capability else "")
    command = ["nvidia-smi", "-i", "0", "--query-gpu=" + fields, "--format=csv,noheader,nounits"]
    result = subprocess.check_output(command, text=True, stderr=subprocess.STDOUT, timeout=10)
    values = next(csv.reader([result.strip()], skipinitialspace=True))
    return dict(zip(fields.split(","), values, strict=True))


VK_LARGE = "ANIMA_VK_LARGE_EPILOGUES"
VK_LARGE_MARKER = "Vulkan ANIMA_VK_LARGE_EPILOGUES=1: M=2304/4096/4608/8192 round128=true gelu128=true"


def worker_environment(env, command, *, vk_large_epilogues=False):
    # Never inherit shell experiment flags. Only the named test may opt in.
    child = {k: v for k, v in env.items() if not k.upper().startswith("ANIMA_")}
    if vk_large_epilogues:
        if (command[1:4] not in (["validate", "--backend", "vulkan"],
                                 ["benchmark", "--backend", "vulkan"])
                or "--attention" not in command or command[command.index("--attention") + 1] != "fp16"):
            raise ValueError("Large epilogue test requires the explicit Vulkan FP16 CLI")
        child[VK_LARGE] = "1"
    return child


def monitor(directory, command, *, env, cwd=None, check=True, vk_large_epilogues=False):
    """Keep management API polling off the measured thread. No CUDA context here."""
    import psutil

    samples, host, warnings = [], [], []
    done = threading.Event()

    def poll_gpu():
        while not done.is_set():
            try:
                samples.append(gpu_sample())
            except (subprocess.SubprocessError, ValueError, OSError, StopIteration) as exc:
                warnings.append(str(exc))
                return
            done.wait(0.25)

    env = worker_environment(env, command, vk_large_epilogues=vk_large_epilogues)
    if cwd is None:
        # Same fresh process-local CUDA cache convention as Forge's isolate().
        cache = directory / "cuda-cache"
        cache.mkdir()
        env["CUDA_CACHE_PATH"] = str(cache)
    write(directory / "launch.json", dict(argv=command, cwd=str(cwd or Path.cwd()),
                                          env={k: env[k] for k in ("CUDA_CACHE_PATH", "CUDA_VISIBLE_DEVICES",
                                               "CUDA_MODULE_LOADING", "NVIDIA_TF32_OVERRIDE", VK_LARGE) if k in env}))
    thread = threading.Thread(target=poll_gpu)
    psutil.cpu_percent()
    thread.start()
    try:
        with (directory / "stdout.log").open("xb") as stdout, (directory / "stderr.log").open("xb") as stderr:
            start_ns, start = time.time_ns(), time.perf_counter()
            with subprocess.Popen(command, cwd=cwd, env=env, stdout=stdout, stderr=stderr) as proc:
                try:
                    child = psutil.Process(proc.pid)
                    while proc.poll() is None:
                        memory = child.memory_info()
                        cpu = child.cpu_times()
                        host.append(dict(elapsed_s=time.perf_counter() - start, rss=memory.rss,
                                         peak_rss=getattr(memory, "peak_wset", memory.rss),
                                         system_used=psutil.virtual_memory().used,
                                         system_cpu_percent=psutil.cpu_percent(),
                                         user_s=cpu.user, kernel_s=cpu.system))
                        try:
                            proc.wait(timeout=.10)
                        except subprocess.TimeoutExpired:
                            pass
                except psutil.NoSuchProcess:
                    proc.wait()
                except BaseException:
                    if proc.poll() is None:
                        proc.terminate()
                    raise
            elapsed = time.perf_counter() - start
    finally:
        done.set()
        thread.join()
        if samples:
            table(directory / "gpu.csv", samples)
        if host:
            table(directory / "host.csv", host)
    peak_gpu = [float(s["memory.used"]) for s in samples if s["memory.used"].isdecimal()]
    write(directory / "process.json", dict(
        started_ns=start_ns, process_s=elapsed, returncode=proc.returncode, warnings=warnings,
        peak_gpu_device_mib=max(peak_gpu, default=None),
        peak_process_rss_mib=max((s["peak_rss"] / MIB for s in host), default=None),
        peak_system_used_mib=max((s["system_used"] / MIB for s in host), default=None),
    ))
    if check and proc.returncode:
        raise RuntimeError(f"Worker exited {proc.returncode}, see {directory}/stderr.log and stdout.log")


def native_command(c, backend, count, directory):
    model, encoder, vae = c["files"]
    action = "generate" if c.get("save_images") else "benchmark"
    command = [c["exe"], action, "--backend", backend, "--device", "0",
               "--model", model, "--text-encoder", encoder, "--vae", vae,
               "--output", str(directory / "first.png"), "--batch-size", str(count),
               "--sampler", c["solver"], "--scheduler", c["scheduler"]]
    for flag in ("prompt", "negative", "seed", "cfg", "shift", "width", "height",
                 "steps", "precision", "memory"):
        command.extend(("--" + flag, str(c[flag])))
    for flag in ("dit_precision", "text_precision", "vae_precision", "attention"):
        if c[flag]:
            command.extend(("--" + flag.replace("_", "-"), c[flag]))
    for path, strength in c["lora"]:
        command.extend(("--lora", f"{path}:{strength}"))
    if c["rng"] == "NV":
        command.append("--nv-rng")
    if c["serial_cfg"]:
        command.append("--serial-cfg")
    if c["noise"]:
        command.extend(("--noise", c["noise"]))
    if c.get("paired_requests"):
        command.extend(("--benchmark-rgb-dir", str(directory / "rgb")))
    return command


def cfg_batch(c):
    return 1 if c["serial_cfg"] or c["cfg"] == 1 else 2


def image_name(backend, index, count):
    if count == 1 or (backend == "forge" and index == 0):
        return "first.png"
    return f"first-{index + 1:04}.png"


def check_cfg(c, job):
    expected = cfg_batch(c)
    if job["backend"] == "forge":
        # Each guided step evaluates two branches. The serial execution has
        # twice as many forward calls, while CFG=1 skips the negative branch.
        calls = c["steps"] * (1 if c["cfg"] == 1 else 2) // expected
        if job["cfg_batches"] != [expected] * calls:
            raise ValueError(f"Unexpected Forge CFG calls for seed {job['seed']}")
    elif job["cfg_batch"] != expected:
        raise ValueError(f"{job['backend']} seed {job['seed']} used CFG batch "
                         f"{job['cfg_batch']}, expected {expected}")


def check_sage_config(c, *, automatic=False):
    # Explicit Sage applies to every selected native backend. Automatic
    # selection can pair CUDA Sage with a separate Vulkan fallback.
    if (not automatic and "vulkan" in c["engines"]) or c["forge_precision"] != "default":
        raise ValueError("Sage requires Forge default and CUDA SM89, no Vulkan")
    if (c["memory"] not in (("high", "auto") if automatic else ("high",)) or c["precision"] != "auto"
            or any(c[k + "_precision"] not in (None, "auto") for k in ("dit", "text", "vae"))):
        raise ValueError("Sage requires High memory and Auto precision for every component")
    if cfg_batch(c) != 2 or c["lora"]:
        raise ValueError("Sage requires batched CFG with CFG > 1 and no LoRA")
    if c.get("paired_large"):
        from sage_matrix import LARGE_RESOLUTIONS

        if (not c.get("paired_requests") or (c["width"], c["height"]) not in LARGE_RESOLUTIONS
                or c["attention"] not in ("sage", "auto") or c["memory"] != "high"
                or (c["solver"], c["steps"], c["cfg"], c["shift"]) != ("dpmpp-2m", 12, 4., 1.)
                or (c["prompt"], c["negative"], c["seed"]) != (PROMPT, NEGATIVE, 1234)):
            raise ValueError("--paired-large requires --paired-requests, --attention sage or auto, High memory, "
                             "a supported large resolution, the default prompts, seed 1234, 12-step DPM++ 2M "
                             "Normal, CFG 4 and shift 1")
    elif (c["width"], c["height"]) != (512, 512):
        raise ValueError("Sage requires 512x512 outside --paired-large")


# Locked to the independently recorded ConvRot256 40-block capture.
CONVROT_FILES = (
    "cfb6ee2dde085de2b1c52b3fbe098dbc8c9ebd24f290c59755ab2c5f9291d396",
    "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba",
    "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f",
)
CONVROT_RGB = "98da09bd728d0e9aba382a939cfdbd4057f67b2a3a707216c5ead920cf3d53a9"


def convrot_reference(c):
    if tuple(c["sha256"][f] for f in c["files"]) != CONVROT_FILES:
        raise ValueError("Expected locked ConvRot256, Qwen and Wan files")
    return CONVROT_RGB


def check_sage_forge(report, *, convrot=False):
    if report.get("sm") != [8, 9] or report.get("profile") != "default":
        raise ValueError("Sage requires Forge default on SM89")
    expected = dict(dit="attention_sage", qwen="attention_pytorch", vae="pytorch_attention_vae")
    for name, function in expected.items():
        if report.get("attention", {}).get(name) != function:
            raise ValueError(f"Unexpected Forge {name} attention, expected {function}")
    for name in ("dit", "text", "vae"):
        counts = report.get("precision", {}).get(name, {})
        if convrot and name == "dit":
            if (counts != {"torch.bfloat16": 2786883584}
                    or report.get("packed_parameters", {}).get(name) != {"TensorWiseINT8Layout": 640}):
                raise ValueError("Expected 640 Forge INT8 projections and the 40-block parameter count")
            continue
        if (set(counts) != {"torch.bfloat16"} or counts["torch.bfloat16"] <= 0
                or report.get("packed_parameters", {}).get(name) != {}):
            raise ValueError(f"Sage requires unpacked BF16 Forge {name} weights")


def check_sage_native(plan, jobs, *, convrot=False):
    # A CLI supporting --attention does not by itself guarantee the SM89 pipeline ran.
    expected = dict(mode="auto", sage=True, accelerated_bf16=True, dit="bf16",
                    source_text_weights=True, text="fp32-dense", residual="bf16",
                    sampler="fp32", quantized=False, resolution=[512, 512], condition_rows=512, fallback=None)
    gemm = ("cuBLASLt", "BF16", "FP32")
    if convrot:
        expected.update(quantized=True, dit_blocks=40)
        if (not (plan.get("quantization") or "").startswith("ConvRot256 W8A8")
                or any(s not in (plan.get("gemm_plan") or "") for s in ("dp4a", "cuBLASLt INT8 TN", "FP32"))):
            raise ValueError("Missing native W8A8 projections")
        gemm = ("40 blocks", "INT32", "BF16")
    for key, value in expected.items():
        if key not in plan or type(plan[key]) is not type(value) or plan[key] != value:
            raise ValueError(f"Unexpected CUDA Sage {key}, expected {value!r}")
    for key, markers in (("attention", ("SageAttention", "SM89", "INT8", "E4M3FN")),
                         ("gemm", gemm),
                         ("vae", ("BF16", "FP32")), ("vae_attention", ("BF16", "FP32"))):
        if any(marker not in (plan.get(key) or "") for marker in markers):
            raise ValueError(f"Unexpected CUDA Sage {key} kernel")
    for job in jobs:
        if job.get("memory") != "High":
            raise ValueError(f"CUDA Sage seed {job['seed']} did not use High memory")


def check_fp16_native(plan):
    attention = plan.get("attention")
    if (plan.get("sage") is not False or plan.get("accelerated_bf16") is not False
            or plan.get("dit") != "fp16" or not isinstance(attention, str)
            or "FP16" not in attention or "SageAttention" in attention
            or plan.get("fallback") is not None):
        raise ValueError("Expected native FP16 DiT attention with Sage disabled and no fallback")


def check_native_route(c, backend, plan, jobs):
    requested = c["attention"]
    # Older CLIs omit this flag. A missing flag is kept as unknown and
    # cannot establish either a pinned FP16 route or a Sage comparison.
    if "sage" in plan and type(plan["sage"]) is not bool:
        raise ValueError(f"Invalid {backend} Sage flag")
    if requested == "fp16":
        check_fp16_native(plan)
    if requested in ("sage", "sage-int8") or plan.get("sage") or c.get("paired_large"):
        if backend != "cuda" or c["gpu"].get("compute_cap") != "8.9":
            raise ValueError("Sage requires CUDA on an NVIDIA SM89 GPU")
        if requested not in (None, "auto", "sage", "sage-int8"):
            raise ValueError(f"Unexpected Sage pipeline for --attention {requested}")
        check_sage_config(c, automatic=requested not in ("sage", "sage-int8"))
        if c.get("paired_large"):
            # Share the full-network validator without relaxing the original
            # 512x512 check. Even Auto must actually select large SM89 Sage.
            from sage_matrix import check_cli

            for job in jobs:
                if job.get("precision") != plan:
                    raise ValueError("Unexpected large CLI precision plan")
                check_cli(job, dict(args=c, gpu=c["gpu"]["name"]), 28, large=True)
        else:
            check_sage_native(plan, jobs, convrot=requested == "sage-int8")
    elif (plan.get("accelerated_bf16") or plan.get("dit") == "bf16"
          or "SageAttention" in (plan.get("attention") or "")):
        raise ValueError("Native components indicate Sage without a confirmed Sage route")


def verified_routes(c, out, processes):
    """Resolve each engine from its recorded plans, independent of launch order.

    Auto may start CUDA before Forge. Check the Forge worker's complete
    parameter metadata once CUDA has actually selected the Sage pipeline.
    """
    routes = {}
    for engine in c["engines"]:
        plans = [p["precision"] for p in processes if p["engine"] == engine]
        if len(plans) != c["cold"] or any(p != plans[0] for p in plans):
            raise ValueError(f"Missing or different precision plans across {engine} processes")
        if engine != "forge":
            plan = plans[0]
            routes[engine] = {k: plan.get(k) for k in ("sage", "attention", "dit", "fallback")}
    if routes.get("cuda", {}).get("sage") and "forge" in c["engines"]:
        root = Path(c["forge_results"] or out)
        for launch in range(1, c["cold"] + 1):
            report = json.loads((root / f"forge-{launch}/results.json").read_bytes())
            check_sage_forge(report, convrot=c.get("attention") == "sage-int8")
            if report.get("gpu") != c["gpu"]["name"]:
                raise ValueError(f"Forge Sage GPU name differs in launch {launch}")
    return routes


def run(c, out, backend, launch, count, *, vk_large_epilogues=False):
    if vk_large_epilogues and backend != "vulkan":
        raise ValueError("The epilogue trial requires native Vulkan")
    reuse = backend == "forge" and c["forge_results"]
    folder = (Path(reuse) if reuse else out) / f"{backend}-{launch}"
    if not reuse:
        folder.mkdir()
        print(f"{folder.name} ({count} images)", flush=True)
    if backend == "forge":
        if not reuse:
            with (folder / "report.log").open("x", encoding="utf-8") as log, redirect_stdout(log):
                isolate(Path(c["forge"]), folder, count, False, c["solver"],
                        worker_script=HERE / "precision_bench_forge.py",
                        extra_args=["--config", str(out / "config.json")], runner=partial(monitor, folder))
        report = json.loads((folder / "results.json").read_text("utf-8"))
        if (report["models"] != c["files"] or report["rng"] != c["rng"]
                or report["profile"] != c["forge_precision"]):
            raise ValueError(f"Forge metadata mismatch in {folder}")
        if c.get("attention") in ("sage", "sage-int8"):
            check_sage_forge(report, convrot=c["attention"] == "sage-int8")
        jobs = report["images"]
        first = dict(started_unix_ns=report["started_unix_ns"], lora_s=report["lora_s"],
                     model_open_s=report["load_seconds"], initialize_s=report["initialize_seconds"])
        precision = {k: report[k] for k in ("profile", "precision", "attention", "flags")}
    else:
        options = {"vk_large_epilogues": True} if vk_large_epilogues else {}
        monitor(folder, native_command(c, backend, count, folder), env=os.environ, **options)
        jobs = [json.loads(line) for line in (folder / "stdout.log").read_text("utf-8").splitlines()]
        first = jobs[0]
        precision = first["precision"]
        if (not isinstance(precision, dict) or precision.get("mode") != c["precision"]
                or any(j["precision"] != precision for j in jobs)):
            raise ValueError(f"Missing or changing native precision in {folder}")
        check_native_route(c, backend, precision, jobs)
        write(folder / "results.json", jobs)
    if len(jobs) != count:
        raise ValueError(f"Missing images in {folder}")
    proc = json.loads((folder / "process.json").read_text("utf-8"))
    if proc["returncode"] != 0:
        raise ValueError(f"Unsuccessful worker in {folder}")
    png = folder / image_name(backend, 0, count)
    with (folder / "gpu.csv").open(encoding="utf-8") as file:
        gpu = next(csv.DictReader(file))
    if gpu["uuid"] != c["gpu"]["uuid"] or gpu["driver_version"] != c["gpu"]["driver_version"]:
        raise ValueError("GPU or driver changed during benchmarking")
    results, steps = [], []
    for i, job in enumerate(jobs):
        check_cfg(c, job)
        if (job["backend"] != backend or job["seed"] != c["seed"] + i
                or gpu["name"].lower() not in job["device_name"].lower()
                or len(job["steps_s"]) != c["steps"] or not job["denoise_s"] > 0
                or any(not math.isfinite(t) or t < 0 for t in job["steps_s"])
                or (job["png_s"] is None) != (i > 0 and not c.get("save_images", False))):
            raise ValueError(f"Unexpected record in {folder}: {job}")
        key = dict(engine=backend, launch=launch, index=i, seed=job["seed"],
                   phase="cold" if not i else "warmup" if i <= c["warmup"] else "hot")
        if c.get("save_images"):
            from PIL import Image

            saved = folder / image_name(backend, i, count)
            key["png_sha256"] = sha256(saved)
            with Image.open(saved) as image:
                key["rgb_sha256"] = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
        results.append(dict(
            **key, **{k: job[k] for k in ("inference_s", "text_s", "denoise_s", "vae_s",
                                          "it_s", "png_s", "peak_mib")},
            step_mean_s=job["denoise_s"] / c["steps"],
            inference_png_s=None if i else job["inference_s"] + job["png_s"],
            startup_s=None if i else (first["started_unix_ns"] - proc["started_ns"]) * 1e-9,
            first_png_wall_s=None if i else (png.stat().st_mtime_ns - proc["started_ns"]) * 1e-9,
            initialize_s=first.get("initialize_s") if not i else None,
            gpu_init_s=first.get("gpu_init_s") if not i else None,
            model_open_s=first["model_open_s"] if not i else None,
            lora_s=first.get("lora_s") if not i and c["lora"] else None,
        ))
        steps.extend(dict(**key, step=n, seconds=t) for n, t in enumerate(job["steps_s"], 1))
    return results, steps, dict(engine=backend, launch=launch, png=str(png),
                                device=jobs[0]["device_name"], precision=precision, **proc)


def verify_previous(c):
    """Only read a completed, matching Forge run. Never write to its directory."""
    root = Path(c["forge_results"])
    previous = json.loads((root / "report.json").read_text("utf-8"))
    old = previous["config"]
    if "forge" not in old["engines"] or old.get("forge_results"):
        raise ValueError("Use the original Forge results directory")
    if old.get("paired_requests") or c.get("paired_requests"):
        raise ValueError("Paired request runs require fresh workers on both sides")
    if old.get("save_images", False) != c.get("save_images", False):
        raise ValueError("Do not combine image captures and timed benchmarks")
    for key in ("forge", "files", "lora", "prompt", "negative", "rng", "noise", "seed",
                "width", "height", "cfg", "shift", "steps", "solver", "scheduler",
                "batch_size", "serial_cfg", "forge_precision", "cold", "warmup", "hot", "smoke"):
        if old[key] != c[key]:
            raise ValueError(f"Different Forge input: {key}")
    for key in ("name", "driver_version", "uuid"):
        if old["gpu"][key] != c["gpu"][key]:
            raise ValueError(f"Different GPU or driver: {key}")
    for path in [*c["files"], *(pair[0] for pair in c["lora"]), c["noise"]]:
        if path and old["sha256"][path] != c["sha256"][path]:
            raise ValueError(f"Different file content: {path}")
    for engine, launch, count in runs(old):
        if engine != "forge":
            continue
        rows, _, proc = run(c, root, engine, launch, count)
        raw = [r for r in previous["images"] if r["engine"] == engine and r["launch"] == launch]
        if raw != rows:
            raise ValueError(f"Changed Forge timing records in launch {launch}")
        pixel_checks(c, [proc])
        if proc not in previous["processes"]:
            raise ValueError(f"Changed Forge process metadata or PNG in launch {launch}")


def verify_inputs(c, out):
    """Hash native RNG replays after measurement, never feed them to Forge."""
    element_count = c["width"] * c["height"] // 4
    count = 1 + c["warmup"] + c["hot"]
    draws = (c["steps"] if c["solver"] == "euler-a" else 1) - int(bool(c["noise"]))
    command = [c["inputs"], c["scheduler"], str(c["steps"]), str(c["shift"]), c["rng"],
               str(c["seed"]), str(count), str(element_count), str(draws)]
    raw = {}
    with subprocess.Popen(command, stdout=subprocess.PIPE) as child:
        def read(size):
            data = child.stdout.read(size)
            if len(data) != size:
                raise RuntimeError("Truncated benchmark_inputs output")
            return data

        grid = read(4 * (c["steps"] + 1))
        for seed in range(c["seed"], c["seed"] + count):
            hashes = [c["sha256"][c["noise"]]] if c["noise"] else []
            hashes.extend(hashlib.sha256(read(element_count * 4)).hexdigest() for _ in range(draws))
            raw[seed] = hashes
        if child.stdout.read(1) or child.wait():
            raise RuntimeError("Invalid benchmark_inputs output")
    errors = []
    root = Path(c["forge_results"] or out)
    for i in range(1, c["cold"] + 1):
        report = json.loads((root / f"forge-{i}/results.json").read_text("utf-8"))
        if struct.pack(f"<{c['steps'] + 1}f", *report["sigmas"]) != grid:
            errors.append(f"Different sigma grid for launch {i}")
        for job in report["images"]:
            if job["noise_sha256"] != raw[job["seed"]]:
                errors.append(f"Different draws for launch {i} seed {job['seed']}")
    return dict(argv=command, sigmas_sha256=hashlib.sha256(grid).hexdigest(),
                noise_sha256=raw, errors=errors)


def summary(rows):
    stats = []
    for engine, phase in dict.fromkeys((r["engine"], r["phase"]) for r in rows):
        group = [r for r in rows if r["engine"] == engine and r["phase"] == phase]
        for metric in rows[0]:
            if not metric.endswith(("_s", "_mib")):
                continue
            values = [r[metric] for r in group if r[metric] is not None]
            if values:
                if len(values) != len(group):
                    raise ValueError(f"Missing {metric} in {engine} {phase} results")
                stats.append(dict(engine=engine, phase=phase, metric=metric, **statistics_row(values)))
    return stats


def pixel_checks(c, processes):
    """First-image RGB diagnostics only. Full layer acceptance is separate."""
    import numpy as np
    from PIL import Image
    from compare import metrics, check

    limits = json.loads((HERE / "fp16-flow.json").read_text("utf-8"))
    images, checks = {}, []
    for p in processes:
        with Image.open(p["png"]) as image:
            if image.format != "PNG" or image.size != (c["width"], c["height"]):
                raise ValueError(f"Unexpected image {p['png']}")
            rgb = np.asarray(image.convert("RGB"))
            low, high = image.convert("L").getextrema()
            if low == high:
                raise ValueError(f"Constant image {p['png']}")
        p["first_rgb_sha256"] = hashlib.sha256(rgb.tobytes()).hexdigest()
        if p["engine"] == "forge":
            recorded = json.loads((Path(p["png"]).parent / "results.json").read_text("utf-8"))
            if recorded["images"][0]["rgb_sha256"] != p["first_rgb_sha256"]:
                raise ValueError("Saved PNG differs from the Forge RGB samples")
        images[p["engine"], p["launch"]] = rgb
    for (engine, launch), image in images.items():
        if engine == "forge" or ("forge", launch) not in images:
            continue
        result = metrics(images["forge", launch], image, image=True)
        checks.append(dict(engine=engine, launch=launch, metrics=result, errors=check("rgb", result, limits)))
    return checks


def check_request_config(c):
    check_sage_config(c, automatic=True)
    attention = ("sage", "auto") if c.get("paired_large") else (None, "auto")
    if c["attention"] == "sage-int8":
        if (c.get("paired_large") or not c.get("paired_requests") or c["memory"] != "high"
                or (c["solver"], c["steps"], c["prompt"], c["negative"], c["seed"])
                != ("dpmpp-2m", 12, PROMPT, NEGATIVE, 1234)):
            raise ValueError("ConvRot256 needs paired High 512 DPM++ 2M, 12 steps, default prompts and seed")
        attention = ("sage-int8",)
    if (set(c["engines"]) != {"forge", "cuda"} or c["attention"] not in attention
            or c["solver"] not in ("dpmpp-2m", "euler", "euler-a") or c["steps"] not in (12, 20, 28)
            or c["cfg"] != 4 or c["shift"] != 1
            or c["noise"] or c["rng"] != "CPU" or not c["inputs"] or c["forge_results"]
            or not c["prompt"] or not c["negative"] or c["prompt"] == c["negative"]
            or c["smoke"] or c["save_images"]):
        raise ValueError("--paired-requests needs fresh Forge and CUDA Auto, distinct prompts, CPU RNG, "
                         "--inputs, 12/20/28 steps with DPM++ 2M, Euler or Euler A, CFG 4, shift 1, "
                         "no injection, smoke or PNG capture")


def large_reference(c):
    """Pin the standard 28-block files and the first RGB independently of both timed workers."""
    from trace_sage_vae import LARGE_DIGESTS, LARGE_WEIGHTS

    if tuple(c["sha256"][f] for f in c["files"]) != LARGE_WEIGHTS:
        raise ValueError("--paired-large requires the locked standard DiT, Qwen3 and Wan VAE weights")
    digest = LARGE_DIGESTS[(c["width"], c["height"])].get("rgb.bin")
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("Missing independent Forge reference RGB digest")
    return digest


def request_records(c, out, processes, errors, grid_sha256):
    """Bind measured calls to the original worker commands, models and process order."""
    # The matrix tool imports our CLI checks. Load its header validator only
    # during the offline paired audit, after all timed workers have exited.
    from sage_matrix import model_depth

    records, commands = {}, []
    depths = set()
    function = FORGE_SOLVERS[c["solver"]][2] or "sample_euler"
    previous_end = 0
    for (engine, launch, count), proc in zip(runs(c), processes, strict=True):
        folder = out / f"{engine}-{launch}"
        command = json.loads((folder / "launch.json").read_bytes())
        commands.append(dict(engine=engine, launch=launch, **command))
        if ((proc["engine"], proc["launch"]) != (engine, launch) or proc["started_ns"] < previous_end
                or proc["warnings"] or proc["returncode"]):
            errors.append(f"{folder.name}: overlapping, unexpected or incomplete process")
        previous_end = proc["started_ns"] + round(proc["process_s"] * 1e9)
        with (folder / "gpu.csv").open(encoding="utf-8") as file:
            samples = list(csv.DictReader(file))
        if not samples or any(s[k] != c["gpu"][k] for s in samples for k in ("uuid", "driver_version")):
            errors.append(f"{folder.name}: GPU or driver mismatch")
        raw = json.loads((folder / "results.json").read_bytes())
        if engine == "forge":
            expected = worker_command(Path(c["forge"]), folder, count, False, c["solver"],
                                      worker_script=HERE / "precision_bench_forge.py",
                                      extra_args=["--config", str(out / "config.json")])
            commands[-1]["webui_argv"] = raw.get("webui_argv")
            jobs = raw["images"]
            if (raw.get("persistent_cond_cache") is not True or not raw.get("webui_argv")
                    or raw.get("function") != function):
                errors.append(f"{folder.name}: expected Forge {function} and persistent conditions")
            try:
                if raw.get("models") != c["files"]:
                    raise ValueError("unexpected model paths")
                if c.get("attention") == "sage-int8":
                    convrot_reference(c)
                    check_sage_forge(raw, convrot=True)
                    depths.add(40)
                else:
                    depths.add(model_depth(raw))
            except (ValueError, KeyError, TypeError, OSError) as exc:
                errors.append(f"{folder.name}: inconsistent BF16 model inventory: {exc}")
            sigmas = raw.get("sigmas", [])
            if (len(sigmas) != c["steps"] + 1 or
                    hashlib.sha256(struct.pack(f"<{len(sigmas)}f", *sigmas)).hexdigest() != grid_sha256):
                errors.append(f"{folder.name}: mismatched FP32 sigma grid")
        else:
            expected = native_command(c, engine, count, folder)
            jobs = raw
            plan = proc["precision"]
            if (plan.get("sage") is not True or type(plan.get("dit_blocks")) is not int
                    or any(job.get("precision") != plan for job in jobs)):
                errors.append(f"{folder.name}: expected consistent SM89 Sage plans with a DiT depth")
        if command["argv"] != expected:
            errors.append(f"{folder.name}: unexpected command")
        if {p.name for p in (folder / "rgb").glob("*")} != {f"{i}.rgb" for i in range(count)}:
            errors.append(f"{folder.name}: unexpected raw RGB files")
        records[engine, launch] = folder, jobs, proc["first_rgb_sha256"]
    # Compare against the checkpoint rather than accepting any supported pair
    # of depths. CUDA can precede Forge in the rotated launch order.
    depth = next(iter(depths)) if len(depths) == 1 else None
    allowed = (28,) if c.get("paired_large") else (28, 40)
    if depth not in allowed or any(p["precision"].get("dit_blocks") != depth
                                   for p in processes if p["engine"] == "cuda"):
        errors.append("CUDA DiT depth does not match a single 28- or 40-block BF16 checkpoint")
    return records, commands, depth


def request_report(c, out, processes, checks, inputs):
    """Compare only complete groups. Retain all paired observations on a failed audit."""
    import numpy as np
    from compare import check, metrics

    limits = HERE / "fp16-flow.json"
    thresholds = json.loads(limits.read_bytes())
    errors, pairs = [], []
    inputs = inputs or {}
    # In memory the replay keys are integers. A saved JSON report uses strings.
    raw_draws = inputs.get("noise_sha256", {})
    replay = {str(k): v for k, v in raw_draws.items()}
    seeds = {str(c["seed"] + i) for i in range(c["hot"] + c["warmup"] + 1)}
    draws = c["steps"] if c["solver"] == "euler-a" else 1
    if (inputs.get("errors") != [] or len(raw_draws) != len(seeds) or set(replay) != seeds
            or c["scheduler"] != SOLVERS[c["solver"]]):
        errors.append("Missing or mismatched sampler grid or RNG replay")
    if len(checks) != c["cold"] or any(item["errors"] for item in checks):
        errors.append("First PNG checks did not all pass")
    if json.loads((out / "config.json").read_bytes()) != c:
        errors.append("Driver config changed during the run")
    for name, digest in c["sha256"].items():
        if sha256(Path(name)) != digest:
            errors.append(f"Changed benchmark input: {name}")
    records, commands, depth = request_records(c, out, processes, errors, inputs.get("sigmas_sha256"))
    reference = None
    if c.get("attention") == "sage-int8":
        check_request_config(c)
        reference = convrot_reference(c)
        if reference != c["first_forge_rgb_f32_sha256"]:
            errors.append("ConvRot256 reference changed during the run")
    if c.get("paired_large"):
        check_request_config(c)
        reference = large_reference(c)
        if reference != c["first_forge_rgb_f32_sha256"]:
            errors.append("Large reference changed during the run")
    for launch in range(1, c["cold"] + 1):
        count = 1 if launch < c["cold"] else 1 + c["warmup"] + c["hot"]
        for i in range(count):
            seed = c["seed"] + i
            phase = "cold" if not i else "warmup" if i <= c["warmup"] else "hot"
            row = dict(launch=launch, index=i, seed=seed, phase=phase)
            problems, rgb = [], {}
            for engine in ("forge", "cuda"):
                folder, jobs, first = records[engine, launch]
                job = jobs[i]
                seconds, hits = job.get("request_rgb_s"), job.get("condition_cache_hits")
                row[engine + "_request_rgb_s"] = seconds
                row[engine + "_condition_cache_hits"] = hits
                row[engine + "_rgb_sha256"] = None
                if (job["seed"] != seed or type(seconds) not in (int, float)
                        or not 0 < seconds <= job["inference_s"]):
                    problems.append(f"{engine} invalid seed or request timing")
                if type(hits) is not int or hits != (2 if i else 0):
                    problems.append(f"{engine} unexpected condition cache hits")
                if engine == "forge":
                    prefix = c["prompt"] + "\nNegative prompt: " + c["negative"] + "\n"
                    if not job["infotext"].startswith(prefix):
                        problems.append("Forge prompt changed")
                    noise = replay.get(str(seed))
                    row["rng_exact"] = (isinstance(noise, list) and len(noise) == draws
                                        and all(isinstance(h, str) and len(h) == 64
                                                and all(ch in "0123456789abcdef" for ch in h) for h in noise)
                                        and job.get("noise_sha256") == noise)
                    if not row["rng_exact"]:
                        problems.append(f"Expected {draws} matching RNG draw(s)")
                try:
                    data = (folder / "rgb" / f"{i}.rgb").read_bytes()
                    rgb[engine] = np.frombuffer(data, dtype=np.uint8).reshape(c["height"], c["width"], 3)
                    digest = row[engine + "_rgb_sha256"] = hashlib.sha256(data).hexdigest()
                    if (not i and digest != first) or (engine == "forge" and digest != job["rgb_sha256"]):
                        problems.append(f"{engine} RGB differs from the recorded image")
                    if reference and not i:
                        # forge_precision stores rgb.bin as little-endian HWC FP32.
                        if hashlib.sha256(rgb[engine].astype("<f4")).hexdigest() != reference:
                            problems.append(f"{engine} first RGB differs from the independent large Forge capture")
                except (OSError, ValueError) as exc:
                    problems.append(f"{engine} RGB unavailable: {exc}")
            values, outside = {}, []
            if len(rgb) == 2:
                values = metrics(rgb["forge"], rgb["cuda"], image=True)
                outside = check("rgb", values, thresholds)
                problems.extend(outside)
            row.update(rgb_passed=bool(values) and not outside,
                       rgb_exact=len(rgb) == 2 and row["forge_rgb_sha256"] == row["cuda_rgb_sha256"])
            if not row["rgb_exact"]:
                problems.append("RGB bytes differ or are unavailable")
            for key in ("max_abs", "mean_abs", "rmse", "relative_rmse", "cosine", "psnr_db", "ssim"):
                row[key] = values.get(key)
            row["errors"] = " | ".join(problems)
            if problems:
                errors.append(f"Launch {launch}, seed {seed}: {row['errors']}")
            pairs.append(row)
    result = dict(scope="Prepared request API call through returned host RGB, wall seconds",
                  strict_comparison=False, eligible=not errors, errors=errors, pairs=pairs,
                  dit_blocks=depth, model_sha256={k: c["sha256"][k] for k in c["files"]},
                  solver=c["solver"], scheduler=c["scheduler"], steps=c["steps"], draws_per_image=draws,
                  commands=commands, driver_argv=c["driver_argv"], limits_sha256=sha256(limits),
                  caveats=[
                      "process_images and Engine.generate include different internal management and instrumentation.",
                      "Both return host RGB. Request construction, outer teardown, explicit final sync, file I/O "
                      "and hash checks are excluded. Between-request work can affect clocks and caches.",
                      "Condition cache hits are observed. CUDA rebuilds cross K/V per image and reuses them across "
                      "steps. Forge recomputes them. Matching RGB does not establish full-layer equivalence.",
                      "Native sampler grid and noise were replayed outside timing. Stage and step clocks still differ.",
                  ])
    if reference:
        result.update(paired_large=bool(c.get("paired_large")), resolution=[c["width"], c["height"]], attention=c["attention"],
                      first_forge_rgb_f32_sha256=reference)
        result["caveats"].append("Only seed 1234 is also checked against an independent Forge capture. "
                                 "All seeds require exact RGB agreement between the timed workers.")
    if not errors:
        hot = [r for r in pairs if r["phase"] == "hot"]
        result["hot"] = {engine: statistics_row([r[engine + "_request_rgb_s"] for r in hot])
                         for engine in ("forge", "cuda")}
        result["cuda_over_forge_median"] = result["hot"]["cuda"]["median"] / result["hot"]["forge"]["median"]
    return result


def configure(args):
    forge = args.forge.resolve()
    out = args.out.resolve()
    if out.is_relative_to(forge.parent) or out.exists():
        raise ValueError("Use a new directory outside the Forge installation")
    sage = args.attention in ("sage", "sage-int8")
    if args.attention == "sage-int8" and not getattr(args, "paired_requests", False):
        raise ValueError("sage-int8 requires --paired-requests")
    if getattr(args, "paired_large", False) and not getattr(args, "paired_requests", False):
        raise ValueError("--paired-large requires --paired-requests")
    if args.memory is None:
        args.memory = "high" if sage else "auto"
    if args.engines is None:
        engines = ("forge", "cuda") if sage or getattr(args, "paired_requests", False) else ENGINES
        args.engines = list(engines[1:] if args.forge_results else engines)
    if args.forge_results:
        if "forge" in args.engines or out.is_relative_to(args.forge_results.resolve()):
            raise ValueError("Use a separate native output directory with --forge-results")
        args.engines = ["forge", *args.engines]
    if len(set(args.engines)) != len(args.engines):
        raise ValueError("Duplicate engine")
    if args.smoke:
        args.cold, args.warmup, args.hot = 1, 0, 1
    elif args.cold < 3 or args.warmup < 3 or args.hot < 10:
        raise ValueError("Need >=3 cold starts, >=3 warmups and >=10 hot samples")
    if (min(args.width, args.height) <= 0 or args.width % 16 or args.height % 16
            or not 1 <= args.steps <= 1000 or not 0 <= args.seed <= 2**32 - args.hot - args.warmup - 1
            or not (math.isfinite(args.shift) and args.shift > 0 and math.isfinite(args.cfg)
                    and args.cfg >= 1)):
        raise ValueError("Unsupported size, steps, seed, shift or CFG")
    if "<lora:" in args.prompt.lower():
        raise ValueError("Use --lora PATH:WEIGHT for both runtimes")
    c = vars(args).copy()
    # Only resolve new benchmark requests here. native_command also reconstructs
    # archived launch records, which must retain their original flag lists.
    c["requested_attention"] = args.attention
    if (args.forge_precision == "fp16" and args.attention in (None, "auto")
            and (args.dit_precision or args.precision) != "precise"):
        c["attention"] = "fp16"
    if sage:
        check_sage_config(c)
    if c.get("paired_requests"):
        check_request_config(c)
        c["driver_argv"] = list(sys.orig_argv)
    c.update(forge=str(forge), out=str(out), scheduler=SOLVERS[args.solver], batch_size=1,
             cfg_batch=cfg_batch(c),
             forge_results=str(args.forge_results.resolve()) if args.forge_results else None,
             exe=str(args.exe.resolve()), lora=[], noise=None, files=[])
    for option, default in zip(("model", "text_encoder", "vae"), FILES):
        path = c.pop(option) or forge / "models" / default
        c["files"].append(str(path.resolve(strict=True)))
    paths = list(c["files"])
    if set(args.engines) != {"forge"}:
        paths.append(c["exe"])
    if args.inputs:
        c["inputs"] = str(args.inputs.resolve(strict=True))
        paths.append(c["inputs"])
    for arg in args.lora:
        path, value = arg.rsplit(":", 1)
        path, weight = str(Path(path).resolve(strict=True)), float(value)
        if not math.isfinite(weight):
            raise ValueError("Non-finite LoRA strength")
        c["lora"].append([path, weight])
        paths.append(path)
    if args.noise:
        if args.noise.stat().st_size != args.width * args.height:
            raise ValueError("Wrong float32 NCHW noise byte count")
        c["noise"] = str(args.noise.resolve())
        paths.append(c["noise"])
    c.update(system=platform.platform(), python=sys.version, sha256={p: sha256(Path(p)) for p in paths})
    if c.get("paired_large"):
        c["first_forge_rgb_f32_sha256"] = large_reference(c)
    if c["attention"] == "sage-int8":
        c["first_forge_rgb_f32_sha256"] = convrot_reference(c)
    return c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forge", type=Path, required=True)
    parser.add_argument("--exe", type=Path, default=Path("target/release/anima-cli.exe"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engines", choices=ENGINES, nargs="+")
    parser.add_argument("--forge-results", type=Path, help="Reuse a read-only matching Forge benchmark")
    parser.add_argument("--inputs", type=Path, help="Release benchmark_inputs example for exact RNG and grid checks")
    parser.add_argument("--precision", choices=["auto", "precise", "fast"], default="auto")
    for component in ("dit", "text", "vae"):
        parser.add_argument(f"--{component}-precision", choices=["auto", "precise", "fast"])
    parser.add_argument("--attention", choices=["auto", "reference", "fp16", "sage", "sage-int8"],
                        help="Forge default leaves Auto to the CLI. The fp16 profile pins mixed DiT to FP16.")
    parser.add_argument("--forge-precision", choices=["default", "fp16"], default="default")
    parser.add_argument("--memory", choices=["auto", "high", "normal", "low", "cpu-offload"],
                        help="Default: high for Sage, auto otherwise")
    parser.add_argument("--serial-cfg", action="store_true", help="Run both engines with serial CFG")
    parser.add_argument("--rng", choices=["CPU", "NV"], default="CPU")
    parser.add_argument("--noise", type=Path, help="Reuse one fixed f32 initial noise on all runs")
    parser.add_argument("--solver", choices=SOLVERS, default="dpmpp-2m")
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--negative", default=NEGATIVE)
    parser.add_argument("--lora", action="append", default=[], metavar="PATH:WEIGHT")
    for flag in ("model", "text-encoder", "vae"):
        parser.add_argument("--" + flag, type=Path)
    for flag, default in dict(width=512, height=512, steps=12, seed=1234, cfg=4., shift=1.,
                              cold=3, warmup=3, hot=10).items():
        parser.add_argument("--" + flag, type=type(default), default=default)
    parser.add_argument("--smoke", action="store_true", help="Diagnostic only, 1 cold and 1 subsequent image")
    parser.add_argument("--save-images", action="store_true",
                        help="Capture all PNGs for check_bench_images.py in a separate non-timing run")
    parser.add_argument("--paired-requests", action="store_true", default=argparse.SUPPRESS,
                        help="Compare warm prepared requests through host RGB return. Requires --inputs, "
                             "28/40-block SM89 Sage, 12/20/28 steps and a CLI with --benchmark-rgb-dir.")
    parser.add_argument("--paired-large", action="store_true", default=argparse.SUPPRESS,
                        help="Separate --paired-requests profile for 768x768, 1024x1024, 832x1216 or 1216x832. "
                             "Use the standard 28-block model, --attention sage or auto and --memory high.")
    args = parser.parse_args()
    c = configure(args)
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("This paired NVIDIA benchmark requires nvidia-smi")
    explicit_sage = c["attention"] in ("sage", "sage-int8")
    auto_cuda = ("cuda" in c["engines"] and c["attention"] in (None, "auto")
                 and c["forge_precision"] == "default" and c["precision"] == "auto")
    c["gpu"] = gpu_sample(capability=True) if explicit_sage or auto_cuda else gpu_sample()
    if (explicit_sage or c.get("paired_requests")) and c["gpu"].get("compute_cap") != "8.9":
        raise ValueError("Sage requires an NVIDIA SM89 GPU")
    out = Path(c["out"])
    if c["forge_results"]:
        verify_previous(c)
    out.mkdir(parents=True)
    write(out / "config.json", c)
    rows, steps, processes = [], [], []
    for backend, launch, count in runs(c):
        images, intervals, proc = run(c, out, backend, launch, count)
        rows.extend(images)
        steps.extend(intervals)
        processes.append(proc)
    routes = verified_routes(c, out, processes)
    table(out / "images.csv", rows)
    stats = []
    if not args.save_images:
        table(out / "steps.csv", steps)
        stats = summary(rows)
        stats.extend(summary([
            dict(engine=p["engine"], phase="single_process" if p["launch"] < c["cold"] else "series_process",
                 **{k: p[k] for k in ("process_s", "peak_gpu_device_mib", "peak_process_rss_mib",
                                      "peak_system_used_mib") if k in p})
            for p in processes
        ]))
        table(out / "summary.csv", stats)
    checks = pixel_checks(c, processes)
    inputs = verify_inputs(c, out) if c["inputs"] and "forge" in c["engines"] else None
    limits = [
        "Diagnostic timings only. Check effective component precision and full-layer regression separately.",
        f"Verified CFG batch {c['cfg_batch']} for every image in the selected engines.",
        "Warm requests reuse each engine's own caches. Model files were hashed before timing. OS and driver caches may be warm.",
        "Forge wall time includes process_images and final sync. Native inference_s covers Engine.generate.",
        "Forge stages use CUDA event intervals including launch gaps. Native stages use wall time.",
        "Forge steps start at the first DiT call, ending at the next step or sample return.",
        "Native steps use completion callbacks. The first includes noise generation after text.",
        "Process memory spans the entire process. GPU polling covers the whole device, allocator peaks are cumulative.",
        "Forge initialization includes imports, WebUI and CUDA. Native device initialization is split out.",
        "First PNG wall time uses the output file modification timestamp. It includes startup.",
        "Percentiles use linear interpolation. Standard deviation uses population variance.",
    ]
    if c["forge_results"]:
        limits.append("Forge was run earlier. Check both telemetry logs for clock, load and thermal differences.")
    if routes.get("cuda", {}).get("sage"):
        limits.append("Verified SM89 SageAttention selection on CUDA. Kernel reduction orders, prompt caches "
                      "and memory policies can differ. Timings do not establish arithmetic equivalence.")
        if c["attention"] == "sage-int8":
            limits.append("Forge reports 640 TensorWiseINT8Layout modules and BF16 compute. CUDA uses "
                          "ConvRot256 W8A8, dp4a or cuBLASLt INT32 products and BF16 residuals. "
                          "Only the initial seed has an independent untimed Forge RGB anchor.")
        elif "forge" in c["engines"]:
            limits.append("Forge default: checked loaded BF16 weights and configured attention functions "
                          "at each launch. These records do not trace every activation or kernel.")
        if "cuda" in c["engines"] and c["attention"] != "sage-int8":
            limits.append("CUDA Auto high: checked each CLI plan for source weights with FP32 dense text, "
                          "BF16 DiT and VAE, INT8 QK and E4M3FN PV. See the CLI memory accounting scope.")
    for engine in c["engines"]:
        plans = [p["precision"] for p in processes if p["engine"] == engine]
        if engine != "forge":
            if routes[engine]["sage"] is None:
                limits.append(f"{engine} did not report a Sage selection flag. Its route is unverified.")
            elif not routes[engine]["sage"] and c["forge_precision"] == "default":
                limits.append(f"{engine} selected {routes[engine]['attention']} without Sage. "
                              "Check differences from Forge default separately.")
            for key in ("cfg", "fallback", "differences", "memory_accounting"):
                if plans[0].get(key):
                    limits.append(f"{engine} {key}: {plans[0][key]}")
    if inputs:
        limits.append("Random draws and sigmas checked by replay of the sampler crate, outside the timed CLI.")
    elif not c["noise"]:
        limits.append("Independent RNG streams. Matching seeds alone do not prove identical initial noise.")
    if c["solver"] == "euler-a" and not inputs:
        limits.append("Ancestral increments are generated independently. Verify RNG equivalence separately.")
    if args.smoke:
        limits.append("Smoke run does not meet the sample count for a benchmark.")
    if args.save_images:
        limits.append("Image capture only. PNG output and progress change the workload. No performance comparison.")
    report = dict(config=c, native_routes=routes, processes=processes, images=rows, stats=stats,
                  first_rgb=checks, inputs=inputs, caveats=limits, strict_comparison=False)
    if c.get("paired_requests"):
        limits.append("Legacy inference_s retains its original boundaries. See paired_requests for host RGB calls.")
        paired = report["paired_requests"] = request_report(c, out, processes, checks, inputs)
        table(out / "paired-requests.csv", paired["pairs"])
        write(out / "paired-requests.json", paired)
    write(out / "report.json", report)
    if args.save_images:
        print("Captured all PNGs. Run check_bench_images.py for per-image comparisons.")
    elif c.get("paired_requests"):
        if not paired["eligible"]:
            raise SystemExit("Paired request checks failed. See paired-requests.json for all errors.")
        print(json.dumps(dict(scope=paired["scope"], hot=paired["hot"], strict_comparison=False), indent=2))
    else:
        print(json.dumps([s for s in stats if s["metric"] == "inference_s"], indent=2))
    if inputs and inputs["errors"]:
        raise SystemExit("Sigma or RNG mismatch. See report.json for all errors.")
    if any(c["errors"] for c in checks):
        raise SystemExit("First-image RGB outside locked limits. See report.json for all errors.")


if __name__ == "__main__":
    main()
