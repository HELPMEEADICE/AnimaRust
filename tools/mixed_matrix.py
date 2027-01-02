"""Free-running Auto validation against isolated Forge captures.

Build anima-cli and the anima-sampler example benchmark_inputs in release
mode. Run with the Forge interpreter -I -B. Only the Python comparator sees
the reference paths. No reference data is injected into the Rust sampler.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check_forge_precision import verify
from compare import compare
from precision_bench import VK_LARGE, VK_LARGE_MARKER, check_fp16_native, sha256, worker_environment, write

CORE = ("fp16", "fp16-euler", "fp16-euler-a-v2", "fp16-serial", "fp16-lora-v2")
QUANT = ("quant-fp8", "quant-gguf", "quant-int8")
GROUPS = {"core": CORE, "quant": QUANT, "all": CORE + QUANT}
SUFFIX = ".exe" if os.name == "nt" else ""
LIMITS = HERE / "fp16-flow.json"
FIELDS = ("model", "text_encoder", "vae", "prompt", "negative", "seed", "width", "height",
          "steps", "cfg", "shift", "sampler", "scheduler")
METRICS = ("max_abs", "mean_abs", "rmse", "relative_rmse", "cosine", "psnr_db", "ssim")


def expand(names):
    result = []
    for name in names:
        for case in GROUPS.get(name, (name,)):
            if not case or case in (".", "..") or Path(case).name != case or ":" in case:
                raise ValueError(f"Invalid capture directory {case!r}")
            if case not in result:
                result.append(case)
    return result


def launch(exe, device, folder, meta):
    a = meta["args"]
    if (meta["engine"] != "Anima" or meta["profile"] != a["profile"]
            or meta["rng"] != "CPU" or a["rng"] != "cpu" or meta.get("step_inputs_sha256")
            or a.get("noise") or "<lora:" in a["prompt"].lower()):
        raise ValueError("Expected seeded Forge capture with explicit LoRA list")
    if meta["models"] != [a[k] for k in FIELDS[:3]]:
        raise ValueError("Loaded model paths disagree with the recorded arguments")
    prefix = a["prompt"] + "\n"
    if a["negative"]:
        prefix += f"Negative prompt: {a['negative']}\n"
    if not meta["infotext"].startswith(prefix) or f"Seed: {a['seed']}," not in meta["infotext"]:
        raise ValueError("Prompt or seed disagrees with Forge infotext")
    calls = meta["cfg_batches"]
    serial = calls == [[0], [1]] * a["steps"] or calls == [[1], [0]] * a["steps"]
    if (not serial and calls != [[1, 0]] * a["steps"] and calls != [[0, 1]] * a["steps"]
            or a.get("serial", serial) != serial):
        raise ValueError("Unexpected CFG branches")
    command = [str(exe), "validate", "--backend", device, "--precision", "auto",
               "--memory", "high", "--dump", str(folder / "trace"),
               "--output", str(folder / "result.png")]
    # The historical FP16 captures used Forge's PyTorch attention profile.
    # Quantized default captures and the shared Sage launcher retain their
    # own routing. Do not infer precision from a capture directory name.
    if meta["profile"] == "fp16":
        command.extend(("--attention", "fp16"))
    for key in FIELDS:
        command.extend(("--" + key.replace("_", "-"), str(a[key])))
    if serial:
        command.append("--serial-cfg")
    if bool(a["lora"]) != bool(meta.get("lora_merges")):
        raise ValueError("LoRA list disagrees with observed Forge merges")
    for spec in a["lora"]:
        path, strength = spec.rsplit(":", 1)
        if not Path(path).is_file() or not math.isfinite(float(strength)):
            raise ValueError(f"Invalid LoRA {spec}")
        command.extend(("--lora", spec))
    if a["lora"] and not meta["online_lora"]:
        command.append("--merge-lora")
    return command, 1 if serial else 2


def check_draws(exe, ref, meta):
    """Independently replay the production native grid and RNG stream on CPU."""
    a = meta["args"]
    n = a["steps"]
    draws = n if a["sampler"] == "euler-a" else 1
    count = a["width"] * a["height"] // 4
    argv = [str(exe), a["scheduler"], str(n), str(a["shift"]), "CPU", str(a["seed"]),
            "1", str(count), str(draws)]
    raw = subprocess.check_output(argv)
    grid = struct.pack(f"<{n + 1}f", *meta["sigmas"])
    if len(raw) != len(grid) + 4 * count * draws or not raw.startswith(grid):
        raise ValueError("Different native sigma grid or draw count")
    for i in range(draws):
        path = ref / (f"diag/increment{i}.bin" if i else "noise.bin")
        start = len(grid) + i * 4 * count
        if raw[start:start + 4 * count] != path.read_bytes():
            raise ValueError(f"Different native RNG draw {i}")
    return dict(argv=argv, draws=draws, grid_and_draws_sha256=hashlib.sha256(raw).hexdigest())


def stages(ref, folder, keys, limits):
    """Keep evaluating downstream stages after a missing or non-finite tensor."""
    trace = folder / "trace"
    for stage in keys:
        try:
            diff = compare(ref, trace, stages=[stage], png=folder / "result.png", limits=limits)
            row, errors = diff["metrics"][stage], diff["errors"]
            name = stage + ".bin"
            exact = row["max_abs"] == 0 and (trace / name).read_bytes() == (ref / name).read_bytes()
            # compare.py permits PNG alone for diagnostics. The full trace always needs both.
            if not (trace / name).is_file():
                errors.append(f"Missing {name}")
        except (OSError, ValueError, KeyError) as error:
            row, errors, exact = {}, [str(error)], False
        yield dict(stage=stage, metrics=row, errors=errors, exact=exact)


def execute(command, folder, meta, device, cfg_batch, *, vk_large_epilogues=False):
    env = worker_environment(os.environ, command, vk_large_epilogues=vk_large_epilogues)
    if vk_large_epilogues:
        a = meta["args"]
        if (device != "vulkan" or meta["profile"] != "fp16" or a["lora"]
                or (a["width"], a["height"]) not in ((768, 768), (1024, 1024))):
            raise ValueError("Large epilogues need Vulkan FP16, no LoRA and a supported square")
    with (folder / "stdout.jsonl").open("xb") as out, (folder / "progress.log").open("xb") as log:
        proc = subprocess.run(command, stdout=out, stderr=log, env=env)
    if proc.returncode:
        raise RuntimeError(f"CLI exit {proc.returncode}, see {folder / 'progress.log'}")
    stats = json.loads((folder / "stdout.jsonl").read_bytes())
    errors = []
    for key, expected in (("backend", device), ("seed", meta["args"]["seed"]), ("cfg_batch", cfg_batch)):
        if stats.get(key) != expected:
            errors.append(f"{key}={stats.get(key)!r}, expected {expected!r}")
    if vk_large_epilogues:
        plan = stats["precision"]
        if plan.get("vulkan_large_epilogues") is not True or plan.get("vulkan_large_epilogues_enabled") is not True:
            errors.append("Missing Vulkan large epilogue activation in the CLI plan")
        m = (a["width"] // 16) * (a["height"] // 16) * cfg_batch
        blocks = 28 * a["steps"] * (2 // cfg_batch)
        expected = [dict(kernel="round128", mnk=[m, 2048, 2048], count=6 * blocks),
                    dict(kernel="gelu128", mnk=[m, 8192, 2048], count=blocks)]
        if plan.get("vulkan_large_epilogue_dispatches") != expected:
            errors.append("Unexpected Vulkan epilogue shapes or dispatch counts")
        if VK_LARGE_MARKER.encode() not in (folder / "progress.log").read_bytes().splitlines():
            errors.append("Vulkan did not activate both large epilogues")
    if stats["precision"]["mode"] != "auto" or len(stats["steps_s"]) != meta["args"]["steps"]:
        errors.append("Wrong precision or step count")
    if meta["profile"] == "fp16":
        try:
            check_fp16_native(stats["precision"])
        except ValueError as exc:
            errors.append(str(exc))
    return stats, errors


def convrot_command(command, meta, cfg_batch):
    a = meta["args"]
    if (meta["profile"] != "default" or meta["sm"] != [8, 9]
            or meta["packed_parameters"]["dit"] != {"TensorWiseINT8Layout": 640}
            or meta["attention"]["dit"] != "attention_sage"
            or (a["width"], a["height"], cfg_batch) != (512, 512, 2)
            or a["lora"] or "--attention" in command
            or sorted(k for k in meta["shapes"] if k.startswith("block")) != sorted(f"block{i}" for i in range(40))):
        raise ValueError("Expected a default SM89 40-block INT8 Forge capture with batched 512 CFG")
    return command + ["--attention", "sage-int8"]


def run(args, cases):
    experiment = getattr(args, "vk_large_epilogues", False)
    int8 = getattr(args, "sage_int8", False)
    if int8 and args.devices != ["cuda"]:
        raise ValueError("--sage-int8 requires --devices cuda")
    if experiment and args.devices != ["vulkan"]:
        raise ValueError("--vk-large-epilogues requires --devices vulkan")
    extra = {VK_LARGE: "1"} if experiment else {}
    limits = json.loads(LIMITS.read_bytes())
    for case in cases:
        try:
            meta = json.loads((args.references / case / "manifest.json").read_bytes())
            install = Path(meta["args"]["forge"]).resolve().parent
        except (KeyError, ValueError, TypeError, OSError):
            continue  # The job below will record an unreadable manifest.
        if args.out.is_relative_to(install):
            raise ValueError("Keep outputs outside Forge")
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "config.json", dict(exe=str(args.exe), exe_sha256=sha256(args.exe),
          inputs_sha256=sha256(args.inputs), limits=limits, limits_sha256=sha256(LIMITS),
          references=str(args.references), cases=cases, devices=args.devices, precision="auto", env=extra,
          attention_by_profile={"fp16": "fp16", "default": "sage-int8" if int8 else "auto"}))
    failures = 0
    with ((args.out / "summary.jsonl").open("x", encoding="utf-8") as jobs,
          (args.out / "metrics.jsonl").open("x", encoding="utf-8") as records,
          (args.out / "metrics.csv").open("x", encoding="utf-8", newline="") as out):
        csv_out = csv.DictWriter(out, fieldnames=["case", "backend", "profile", "passed",
                                 "stage", "stage_passed", "exact", *METRICS, "errors"], lineterminator="\n")
        csv_out.writeheader()
        for case in cases:
            ref = args.references / case
            try:
                meta = json.loads((ref / "manifest.json").read_bytes())
                checks = verify(ref)
                checks.update(manifest_sha256=sha256(ref / "manifest.json"),
                              native=check_draws(args.inputs, ref, meta))
                preflight_error = None
            except Exception as error:
                preflight_error = f"Reference error: {error}"
            for device in args.devices:
                folder = args.out / case / device
                folder.mkdir(parents=True)
                rows, errors = [], []
                job = dict(case=case, backend=device, profile=None, errors=errors,
                           strict_precision_match=False)
                if preflight_error:
                    errors.append(preflight_error)
                else:
                    try:
                        job.update(profile=meta["profile"], checks=checks,
                                   forge_precision=meta["precision"], forge_attention=meta["attention"])
                        command, cfg_batch = launch(args.exe, device, folder, meta)
                        if int8:
                            command = convrot_command(command, meta, cfg_batch)
                        write(folder / "launch.json", dict(argv=command, checks=checks, args=meta["args"], env=extra))
                        options = {"vk_large_epilogues": True} if experiment else {}
                        stats, mismatches = execute(command, folder, meta, device, cfg_batch, **options)
                        errors.extend(mismatches)
                        job["stats"] = stats
                        if int8:
                            plan = stats["precision"]
                            if (plan["sage"] is not True or plan["quantized"] is not True or plan["dit_blocks"] != 40
                                    or not plan["quantization"].startswith("ConvRot256 W8A8") or plan["fallback"] is not None):
                                errors.append("Missing explicit ConvRot256 W8A8 route")
                            from PIL import Image
                            with Image.open(folder / "result.png") as png:
                                if (png.mode != "RGB" or png.size != (512, 512)
                                        or hashlib.sha256(png.tobytes()).hexdigest() != checks["rgb"]):
                                    errors.append("Generated PNG pixels differ from Forge")
                    except Exception as error:
                        errors.append(str(error))
                    if (folder / "trace").is_dir():
                        rows.extend(stages(ref, folder, meta["shapes"], limits))
                    if len(rows) != checks["nodes"]:
                        errors.append(f"Missing trace: expected {checks['nodes']} nodes, found {len(rows)}")
                    if int8 and not all(row["exact"] for row in rows):
                        errors.append("ConvRot256 trace is not byte exact")
                failed = [row["stage"] for row in rows if row["errors"]]
                passed = not (errors or failed)
                failures += not passed
                job.update(passed=passed, nodes=len(rows), exact=sum(row["exact"] for row in rows),
                           first_failure=next(iter(failed), None), failed=failed)
                write(folder / "report.json", dict(job, stages=rows))
                for row in rows or [dict(stage="", metrics={}, errors=errors, exact=False)]:
                    record = dict(case=case, backend=device, profile=job["profile"], passed=passed,
                                  stage=row["stage"], stage_passed=not row["errors"], exact=row["exact"],
                                  **row["metrics"], errors=" | ".join(row["errors"]))
                    csv_out.writerow(record)
                    print(json.dumps(record, allow_nan=False), file=records)
                out.flush()
                records.flush()
                print(json.dumps(job, allow_nan=False), file=jobs, flush=True)
                print(case, device, "PASS" if passed else "FAIL", len(rows), "nodes",
                      "first", job["first_failure"], "failed", len(failed), *errors, flush=True)
    return int(bool(failures))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--references", type=Path, default=Path("artifacts/mp-forge"))
    p.add_argument("--exe", type=Path, default=Path("target/release/anima-cli" + SUFFIX))
    p.add_argument("--inputs", type=Path, default=Path("target/release/examples/benchmark_inputs" + SUFFIX))
    p.add_argument("--cases", nargs="+", default=["all"], help="core, quant, all or capture folder names")
    p.add_argument("--devices", nargs="+", choices=["cuda", "vulkan"], default=["cuda", "vulkan"])
    p.add_argument("--sage-int8", action="store_true", help="Check explicit 40-block SM89 ConvRot256 and exact PNG pixels")
    p.add_argument("--vk-large-epilogues", action="store_true",
                   help="Test both Vulkan FP16 large epilogues and verify their activation in the worker.")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.references, args.out = args.references.resolve(), args.out.resolve()
    args.exe, args.inputs = args.exe.resolve(strict=True), args.inputs.resolve(strict=True)
    if args.out.exists() or args.out.is_relative_to(args.references) or len(set(args.devices)) != len(args.devices):
        p.error("Use a fresh result path outside references and unique backends")
    return run(args, expand(args.cases))


if __name__ == "__main__":
    sys.exit(main())
