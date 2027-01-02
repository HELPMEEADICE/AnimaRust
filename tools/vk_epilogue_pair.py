"""Compare one Vulkan CLI with its large FP16 epilogues off and on.

Run with the Forge interpreter -I -B. Only Vulkan workers generate images.
The original FP16 Forge captures and Vulkan outputs are read-only.
Use --candidate-first to reverse all three launch pairs. If only the
earlier A55 archive is available, --a55 checks it against the complete
A70/A70b trace inventory before querying the GPU.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare
import mixed_matrix as matrix
import precision_bench as bench
import sage_lt_pair as pair
from check_sage_shapes import exact, read, unique
from sage_matrix import model_checks
from trace_sage_vae import LARGE_WEIGHTS


# Pin the successful A70 report (which includes the Forge manifest SHA)
# and the decoded A70 result.png separately. No A/B output defines a pin.
A70 = {
    768: ("6ad05d2ea2b967a760cece2c8fe32ff93e25182b6bccd4d0287e51a9b2451f83",
          "f9a33b966401007f8a346e2353c4ba981760b99deaa9b68658600f489f7d6588"),
    1024: ("34f70c0eccdb0da12bcbd9dff1bcc8f5fe2516f577a119bf74ef53a480975539",
           "56633d8dfa7f2f257dd8e908db51dae1bd4f105c78c8baf250d1d8c6f257ca2b"),
}
A55_REPORT = {
    768: "b699e953a780884786c81b39a4fcf838e4f1e972289c370b59938c771c259fc4",
    1024: "86b7f7b84000ba0be0ad9bec4be7e4cb64965bc05a6177851ae3b94d166f97f7",
}
INVENTORY = Path(__file__).resolve().parents[1] / "docs/benchmark/vk-large-epilogues-a70b.csv"
INVENTORY_SHA = "b9fe71a65dfba5b7712271162a00bdc1bf7ea3c4ded2b773a54d38a0cb07b65a"
FAILURES = (ValueError, TypeError, KeyError, OSError, IndexError, RuntimeError, StopIteration)


def case_name(size):
    return f"fp16-{size}x{size}-12-dpmpp-2m-01"


def verify_a55_trace(folder, size):
    exact("A70b CSV SHA256", bench.sha256(INVENTORY), INVENTORY_SHA)
    with INVENTORY.open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["role"] == "a70_vs_a70b" and r["phase"] == "trace"
                and r["width"] == r["height"] == str(size)]
    exact("A70b inventory size", [len(rows), len({r["metric"] for r in rows})], [65, 65])
    exact("A55 trace inventory", sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*.bin")),
          sorted(r["metric"] + ".bin" for r in rows))
    for row in rows:
        path = folder / (row["metric"] + ".bin")
        digest = bench.sha256(path)
        exact(f"A55 vs A70 and A70b {path.name}", [path.stat().st_size, digest, digest],
              [int(row["trace_bytes"]), row["sample_01"], row["sample_02"]])
    return dict(inventory_sha256=INVENTORY_SHA, trace_count=len(rows),
                trace_bytes=sum(int(r["trace_bytes"]) for r in rows))


def source(args, size, cache):
    case = case_name(size)
    archive = "A55" if args.a55 else "A70"
    root = args.a55 or args.a70
    ref, base = args.references / case, root / case / "vulkan"
    old, digest = read(base / "report.json")
    exact(f"locked {archive} report", digest, A55_REPORT[size] if args.a55 else A70[size][0])
    exact(f"{archive} acceptance", [old["case"], old["backend"], old["profile"], old["passed"], old["nodes"]],
          [case, "vulkan", "fp16", True, 55])
    limits, limits_sha = read(matrix.LIMITS)
    original, _ = read(root / "config.json")
    exact(f"{archive} thresholds", [limits, limits_sha], [original["limits"], original["limits_sha256"]])
    meta, manifest_sha = read(ref / "manifest.json")
    exact("independent Forge FP16 manifest", manifest_sha, old["checks"]["manifest_sha256"])
    a = meta["args"]
    if args.out.is_relative_to(Path(a["forge"]).resolve().parent):
        raise ValueError("Keep outputs outside Forge")
    opts = dict(prompt=bench.PROMPT, negative=bench.NEGATIVE, seed=1234, cfg=4., shift=1., steps=12,
                width=size, height=size, sampler="dpmpp-2m", scheduler="normal", profile="fp16", lora=[])
    exact("seeded FP16 DPM++ 2M reference", {key: a[key] for key in opts}, opts)
    # matrix.launch builds an argument list only. It checks infotext, model
    # selection, native RNG and that no step inputs override free sampling.
    _, batch = matrix.launch(args.exe, "vulkan", base, meta)
    exact("batched CFG", batch, 2)
    checks = matrix.verify(ref, expected_shift=1.)
    exact("Forge nodes and RNG", [checks["nodes"], checks["draws"], checks["rgb"]],
          [55, 1, old["checks"]["rgb"]])
    files = meta["models"]
    weights = dict(zip(files, LARGE_WEIGHTS, strict=True))
    model_checks(meta, dict(files=files, sha256=weights), cache)
    with Image.open(base / "result.png") as png:
        if png.format != "PNG" or png.size != (size, size):
            raise ValueError(f"Unexpected {archive} PNG")
        baseline = np.asarray(png.convert("RGB"))
    rgb_sha = hashlib.sha256(baseline.tobytes()).hexdigest()
    exact("A70 decoded RGB", rgb_sha, A70[size][1])
    forge = compare.raw(ref, "rgb", baseline.shape)
    metrics = compare.metrics(forge, baseline, image=True)
    exact("A70 vs Forge", compare.check("rgb", metrics, limits), [])
    details = {archive.lower(): str(base), archive.lower() + "_report_sha256": digest,
               archive.lower() + "_precision": old["stats"]["precision"]}
    if args.a55:
        details["a55_vs_a70"] = verify_a55_trace(base / "trace", size)
    return dict(case=case, reference=str(ref), **details,
                a70_rgb_sha256=rgb_sha, a70_forge_metrics=metrics,
                manifest_sha256=manifest_sha, forge_checks=checks, limits=limits, limits_sha256=limits_sha,
                files=files, sha256=weights, device=meta["gpu"], **opts), forge


def plan(c, enabled, *, initial=False):
    # Batched CFG. Each block has four spatial self projections, two
    # cross projections and one MLP expansion. Text K/V are not spatial.
    m = 2 * (c["width"] // 16) * (c["height"] // 16)
    blocks = 28 * c["steps"]
    active = enabled and not initial
    counts = [dict(kernel="round128", mnk=[m, 2048, 2048], count=6 * blocks),
              dict(kernel="gelu128", mnk=[m, 8192, 2048], count=blocks)] if active else []
    expected = dict(c["a55_precision" if "a55" in c else "a70_precision"],
                    vulkan_large_epilogues_enabled=enabled, vulkan_large_epilogues=active,
                    vulkan_large_epilogue_dispatches=counts)
    if "a55" in c:
        # A58 made the pre-existing small round128 path the default on
        # 10de:2702. Require it on BOTH sides, without editing the A55 plan.
        expected["gemm"] = expected["gemm"].replace(
            " / FP32 accumulation", " / round128 for dense 2048^3 / FP32 accumulation")
    if enabled:
        # Only the two kernel shape lists change in the pre-existing plan.
        rows = "2048|2304|4096|4608|8192"
        expected["gemm"] = expected["gemm"].replace("2048^3", f"[{rows},2048,2048]")
        expected["packed_mlp_kernel"] = expected["packed_mlp_kernel"].replace(
            "|2048,8192,2048]", f"|{rows},8192,2048]")
    return expected


def check_process(c, folder, proc, count, enabled, previous_end):
    cmd, _ = read(folder / "launch.json")
    exact("Vulkan benchmark command", cmd["argv"], bench.native_command(c, "vulkan", count, folder))
    exact("working directory", cmd["cwd"], str(Path.cwd()))
    flags = {k: v for k, v in cmd["env"].items() if k.upper().startswith("ANIMA_")}
    exact("opt-in environment", flags, {bench.VK_LARGE: "1"} if enabled else {})
    lines = (folder / "stderr.log").read_text("utf-8").splitlines()
    exact("Vulkan opt-in marker", [line for line in lines if bench.VK_LARGE in line],
          [bench.VK_LARGE_MARKER] if enabled else [])
    prefix = c["device"] + " precision: "
    initial = [json.loads(line[len(prefix):], object_pairs_hook=unique) for line in lines if line.startswith(prefix)]
    exact("initial precision", initial, [plan(c, enabled, initial=True)])
    exact("Vulkan PNG inventory", sorted(p.name for p in folder.glob("*.png")),
          [bench.image_name("vulkan", 0, count)])
    exact("raw RGB inventory", sorted(p.name for p in (folder / "rgb").iterdir()),
          sorted(f"{i}.rgb" for i in range(count)))
    if (proc["started_ns"] < previous_end or proc["warnings"] or not math.isfinite(proc["process_s"])
            or proc["process_s"] <= 0):
        raise ValueError("Overlapping workers or unreliable telemetry")
    with (folder / "gpu.csv").open(encoding="utf-8") as f:
        samples = list(csv.DictReader(f))
    if not samples or any(s[k] != c["gpu"][k] for s in samples for k in ("name", "driver_version", "uuid")):
        raise ValueError("Missing or inconsistent GPU samples")
    with (folder / "host.csv").open(encoding="utf-8") as f:
        host = list(csv.DictReader(f))
    if not host or not proc["peak_process_rss_mib"]:
        raise ValueError("Missing host samples")
    exact("sampled peaks", [proc["peak_gpu_device_mib"], proc["peak_process_rss_mib"], proc["peak_system_used_mib"]],
          [max(float(s["memory.used"]) for s in samples if s["memory.used"].isdecimal()),
           max(int(h["peak_rss"]) for h in host) / bench.MIB, max(int(h["system_used"]) for h in host) / bench.MIB])
    proc.update(command=cmd, gpu_samples=len(samples), host_samples=len(host), count=count,
                phase="single_process" if count == 1 else "series_process")
    for k in ("temperature.gpu", "clocks.sm", "power.draw", "utilization.gpu"):
        values = [float(s[k]) for s in samples if s[k] not in ("N/A", "[N/A]", "[Not Supported]")]
        if values:
            proc[k + "_min"], proc[k + "_max"] = min(values), max(values)


def worker(c, out, role, launch, count, previous_end):
    enabled = role == "candidate"
    root = out / role
    root.mkdir(exist_ok=True)
    folder = root / f"vulkan-{launch}"
    exact("single executable hash", bench.sha256(Path(c["exe"])), c["exe_sha256"])
    images, steps, proc = bench.run(c, root, "vulkan", launch, count, vk_large_epilogues=enabled)
    check_process(c, folder, proc, count, enabled, previous_end)
    jobs, _ = read(folder / "results.json")
    lines = (folder / "stdout.log").read_text("utf-8").splitlines()
    exact("worker results vs stdout", jobs, [json.loads(line, object_pairs_hook=unique) for line in lines])
    for i, (row, job) in enumerate(zip(images, jobs, strict=True)):
        exact(f"dispatch counts and precision index {i}", job["precision"], plan(c, enabled))
        expected = dict(memory="High", device_name=c["device"], condition_cache_hits=2 if i else 0,
                        loras=[], merge_lora=False, merged_matrices=0, vulkan_precise=False)
        exact(f"request metadata index {i}", {k: job[k] for k in expected}, expected)
        if not 0 < job["request_rgb_s"] <= job["inference_s"]:
            raise ValueError(f"Unexpected request timing index {i}")
        row.update(request_rgb_s=job["request_rgb_s"], condition_cache_hits=job["condition_cache_hits"],
                   live_mib=job["live_mib"], image_s=job["image_s"], load_s=None if i else job["load_s"],
                   precision_init_s=None if i else job["precision_init_s"])
    for row in (*images, *steps, proc):
        row.update(engine=role, backend="vulkan", enabled=enabled)
    return images, steps, proc


def compare_pairs(c, out, images, forge, errors):
    timings = {(r["launch"], r["index"], r["engine"]): r for r in images}
    seeds = {role: {} for role in pair.ROLES}
    for first, launch, count in bench.runs(c):
        if first != "baseline":
            continue
        for i in range(count):
            result = dict(launch=launch, index=i, seed=c["seed"] + i, errors=[], rgb_exact=False,
                          phase="cold" if not i else "warmup" if i <= c["warmup"] else "hot")
            rgb = {}
            for role in pair.ROLES:
                folder = out / role / f"vulkan-{launch}"
                row = timings.get((launch, i, role))
                if row is not None:
                    for key in ("request_rgb_s", "inference_s", "denoise_s", "vae_s"):
                        result[role + "_" + key] = row[key]
                try:
                    png = folder / bench.image_name("vulkan", 0, count)
                    rgb[role], digest = pair.image(c, folder, i, png)
                    result[role + "_rgb_sha256"] = digest
                    prior = seeds[role].setdefault(digest, result["seed"])
                    if prior != result["seed"]:
                        result["errors"].append(f"{role} repeated RGB for distinct seeds {prior} and {result['seed']}")
                    if not i:
                        if digest != c["a70_rgb_sha256"]:
                            result["errors"].append(f"{role} first image differs from A70")
                        scores = compare.metrics(forge, rgb[role], image=True)
                        for key in ("psnr_db", "ssim"):
                            result[role + "_forge_" + key] = scores[key]
                        result["errors"].extend(f"{role} Forge: {e}" for e in compare.check("rgb", scores, c["limits"]))
                except FAILURES as exc:
                    result["errors"].append(f"{role} RGB: {exc}")
            if len(rgb) == 2:
                diff = np.abs(rgb["baseline"].astype("i2") - rgb["candidate"])
                result.update(rgb_exact=not diff.any(), different_bytes=int(np.count_nonzero(diff)),
                              max_abs=int(diff.max()), mean_abs=float(diff.mean()))
                if not result["rgb_exact"]:
                    result["errors"].append("RGB bytes differ")
            if result["errors"]:
                errors.append(f"Launch {launch}, index {i}: " + " | ".join(result["errors"]))
            yield result


def run_case(c, out, forge):
    out.mkdir()
    bench.write(out / "config.json", c)
    images, steps, processes, errors = [], [], [], []
    previous_end = 0
    for role, launch, count in bench.runs(c):
        print(c["case"], role, flush=True)
        try:
            samples, times, proc = worker(c, out, role, launch, count, previous_end)
            previous_end = proc["started_ns"] + round(proc["process_s"] * 1e9)
            images.extend(samples)
            steps.extend(times)
            processes.append(proc)
        except FAILURES as exc:
            errors.append(f"{role}-{launch}: {exc}")
    pairs = list(compare_pairs(c, out, images, forge, errors))
    for key, rows in (("images", images), ("steps", steps), ("pairs", pairs)):
        if rows:
            fields = dict.fromkeys(k for row in rows for k in row)
            bench.table(out / (key + ".csv"), [dict(fields, **row) for row in rows])
    report = dict(config=c, processes=processes, images=images, pairs=pairs, errors=errors, strict_comparison=False,
                  scope="One Vulkan executable. Timed request through host RGB. PNG and raw RGB writes excluded.",
                  caveats=["Only seed 1234 has independent Forge and A70 image references. Other seeds compare A/B.",
                           "CLI dispatch counts do not measure kernel time. This is not a layer regression.",
                           "One hot series per mode. Driver and OS caches, clocks and temperature can differ."])
    try:
        exact("config", read(out / "config.json")[0], c)
        exact("single executable hash", bench.sha256(Path(c["exe"])), c["exe_sha256"])
        model_checks(dict(models=c["files"], args=dict(lora=[])), c, {})
        exact("complete run", [len(processes), len(images), len(steps), len(pairs)], [6, 32, 384, 16])
        if not errors:
            stats = bench.summary(images) + bench.summary(processes)
            report.update(stats=stats, deltas=list(pair.deltas(stats, pairs)))
            bench.table(out / "summary.csv", stats)
            bench.table(out / "deltas.csv", report["deltas"])
    except FAILURES as exc:
        errors.append(str(exc))
    report.update(eligible=not errors)
    bench.write(out / "report.json", report)
    print(errors or [d for d in report["deltas"] if d["phase"] == "hot"], flush=True)
    return report


def run(args):
    if args.out.exists() or any(args.out.is_relative_to(p) for p in (args.a55 or args.a70, args.references)):
        raise ValueError("Use a fresh output outside the original captures")
    if not args.sizes or len(args.sizes) != len(set(args.sizes)):
        raise ValueError("Expected unique image sizes")
    cache = {}
    sources = [source(args, size, cache) for size in args.sizes]
    gpu = bench.gpu_sample()
    for c, _ in sources:
        exact("original device name", gpu["name"], c["device"])
    args.out.mkdir(parents=True, exist_ok=False)
    config = dict(exe=str(args.exe), exe_sha256=bench.sha256(args.exe), gpu=gpu,
                  driver_argv=list(sys.orig_argv), python=sys.version, system=platform.platform(),
                  sizes=list(args.sizes), cold=3, warmup=3, hot=10, paired_requests=True, memory="high",
                  engines=list(reversed(pair.ROLES)) if args.candidate_first else list(pair.ROLES),
                  precision="auto", dit_precision=None, text_precision=None, vae_precision=None,
                  attention="fp16", serial_cfg=False, rng="CPU", noise=None, solver="dpmpp-2m")
    bench.write(args.out / "config.json", config)
    cases, deltas = [], []
    for c, forge in sources:
        out = args.out / c["case"]
        report = run_case(dict(c, **config), out, forge)
        cases.append(dict(case=c["case"], eligible=report["eligible"], errors=report["errors"],
                          report_sha256=bench.sha256(out / "report.json")))
        deltas.extend(dict(case=c["case"], **delta) for delta in report.get("deltas", []))
    if deltas:
        bench.table(args.out / "deltas.csv", deltas)
    passed = all(r["eligible"] for r in cases)
    bench.write(args.out / "report.json", dict(config=config, eligible=passed, strict_comparison=False,
                                             cases=cases, deltas=deltas))
    return int(not passed)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True, help="A single Vulkan-only CLI with the opt-in experiment")
    parser.add_argument("--references", type=Path, default=Path("artifacts/mp/large/highres-forge"))
    archive = parser.add_mutually_exclusive_group()
    archive.add_argument("--a70", type=Path, help="Original A70 Vulkan matrix directory (default)")
    archive.add_argument("--a55", type=Path, help="Explicit A55 archive with both A70 and A70b tensor checks")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", choices=tuple(A70), default=list(A70))
    parser.add_argument("--candidate-first", action="store_true")
    args = parser.parse_args(argv)
    if not args.a55 and not args.a70:
        args.a70 = Path("artifacts/mp/nvme/highres-a70-vk")
    for key in ("exe", "references", "a55" if args.a55 else "a70", "out"):
        setattr(args, key, getattr(args, key).resolve(strict=key != "out"))
    return args


if __name__ == "__main__":
    sys.exit(run(parse_args()))
