"""Replay a single terminal flow latent. No denoising or intermediate injection."""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare import compare, raw
from forge_bench import isolate
from precision_bench import sha256, statistics_row, table, write


def inputs(root):
    manifest = json.loads((root / "manifest.json").read_text("utf-8"))
    c = manifest["args"]
    h, w = c["height"], c["width"]
    if not all(isinstance(n, int) and 16 <= n <= 4096 and n % 16 == 0 for n in (h, w)):
        raise ValueError("Invalid image dimensions")
    if not isinstance(c["steps"], int) or c["steps"] < 1 or manifest.get("step_inputs_sha256"):
        raise ValueError("Expected an independent generation trace")
    step = f"step{c['steps']}"
    for key, shape in ((step, [1, 16, 1, h // 8, w // 8]), ("vae", [h, w, 3]), ("rgb", [h, w, 3])):
        if manifest["shapes"][key] != shape or not np.isfinite(raw(root, key, shape)).all():
            raise ValueError(f"Invalid reference {key}")
    return manifest, root / (step + ".bin")


def forge_worker(args, manifest, latent):
    """Time the real Forge decode entry point. The detached hook sees the unclipped output."""
    from forge_precision import load

    c = manifest["args"]
    files = [c[k] for k in ("model", "text_encoder", "vae")]
    model, parts, report = load(args.forge, args.out, manifest["profile"], files)
    from modules import devices, processing
    import torch

    w, h = c["width"], c["height"]
    z = torch.from_numpy(np.fromfile(latent, "<f4").reshape(1, 16, 1, h // 8, w // 8))
    outputs = []

    def observe(module, params, output):
        outputs.append(output[0].detach())

    parts["vae"].decoder.register_forward_hook(observe)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rows = []
    with torch.inference_mode():
        for i in range(args.count):
            start = time.perf_counter()
            decoded = processing.decode_latent_batch(model, z.to(devices.device), target_device=devices.cpu,
                                                      check_for_nans=True)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if len(outputs) != 1 or list(outputs[0].shape) != [1, 3, 1, h, w]:
                raise ValueError("Expected one complete Wan decoder call")
            y = outputs.pop()[0, :, 0].permute(1, 2, 0).float().contiguous().cpu().numpy()
            pixels = torch.stack(decoded).float().reshape(3, h, w).permute(1, 2, 0)
            rgb = (torch.clamp((pixels + 1) / 2, 0, 1) * 255).numpy().astype("uint8")
            if not np.isfinite(y).all() or not torch.isfinite(pixels).all():
                raise ValueError("Non-finite Forge output")
            if i == 0:
                first, first_rgb = y, rgb
            rows.append(dict(index=i, phase="first" if not i else "warmup" if i <= args.warmup else "hot",
                             seconds=elapsed, live_bytes=torch.cuda.memory_allocated(),
                             peak_bytes=torch.cuda.max_memory_allocated(),
                             repeat_exact=y.tobytes() == first.tobytes() and np.array_equal(rgb, first_rgb)))
    z.numpy().tofile(args.out / "latent.bin")
    first.tofile(args.out / "vae.bin")
    first_rgb.astype("<f4").tofile(args.out / "rgb.bin")
    Image.fromarray(first_rgb).save(args.out / "result.png")
    report.update(backend="forge", device=report["gpu"], width=w, height=h, samples=rows)
    write(Path("results.json"), report)


def run(args, backend, manifest, latent):
    target = args.out / backend
    c = manifest["args"]
    with (args.out / f"{backend}.log").open("x", encoding="utf-8") as log:
        if backend == "forge":
            def launch(cmd, **kwargs):
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, **kwargs)

            with redirect_stdout(log):
                isolate(args.forge, target, 1 + args.warmup + args.hot, False, c["sampler"],
                        worker_script=__file__, runner=launch,
                        extra_args=[str(args.reference), "--warmup", str(args.warmup)])
        else:
            cmd = [str(args.exe), "--backend", backend, "--precision", args.precision,
                   "--memory", args.memory, "--model", c["model"], "--latent", str(latent),
                   "--width", str(c["width"]), "--height", str(c["height"]), "--out", str(target),
                   "--warmup", str(args.warmup), "--hot", str(args.hot)]
            for key in ("text_encoder", "vae"):
                if c[key] != c["model"]:
                    cmd.extend(["--" + key.replace("_", "-"), c[key]])
            env = {k: v for k, v in os.environ.items() if not k.startswith("ANIMA_")}
            if args.profile:
                env["ANIMA_PROFILE"] = str(args.out / f"{backend}-profile.json")
            write(args.out / f"{backend}-command.json", cmd)
            subprocess.run(cmd, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
    return target


def check(args, backend, target, config, limits):
    r = json.loads((target / "results.json").read_text("utf-8"))
    if (r["backend"] != backend or r["width"] != config["width"] or r["height"] != config["height"]
            or sha256(target / "latent.bin") != config["latent_sha256"]
            or (backend != "forge" and r["precision"]["mode"] != args.precision)):
        raise ValueError("Different backend, dimensions, precision or latent bytes")
    phases = ["first"] + ["warmup"] * args.warmup + ["hot"] * args.hot
    samples = r["samples"]
    if [(s["index"], s["phase"]) for s in samples] != list(enumerate(phases)):
        raise ValueError("Incomplete benchmark series")
    stats = statistics_row([s["seconds"] for s in samples if s["phase"] == "hot"])
    result = compare(args.reference, target, ["vae", "rgb"], target / "result.png", limits)
    if not all(row["repeat_exact"] for row in samples):
        result["errors"].append("Repeated decodes differ at the same input")
    if args.profile and backend != "forge":
        profile = json.loads((args.out / f"{backend}-profile.json").read_text("utf-8"))
        result["errors"].extend(profile["errors"])
    with Image.open(target / "result.png") as image:
        low, high = image.convert("L").getextrema()
        if low == high:
            result["errors"].append("Constant luminance output")
    a = np.fromfile(args.reference / "rgb.bin", "<f4").reshape(-1, 3)
    b = np.fromfile(target / "rgb.bin", "<f4").reshape(-1, 3)
    result.update(backend=backend, device=r["device"], precision=r["precision"], hot_s=stats,
                  first_s=samples[0]["seconds"], peak_bytes=max(s["peak_bytes"] for s in samples),
                  rgb_mean_bias=(b - a).mean(axis=0, dtype=np.float64).tolist())
    write(target / "comparison.json", result)
    print(backend, json.dumps(dict(hot_s=stats, metrics=result["metrics"], errors=result["errors"])))
    return result, [dict(backend=backend, **s) for s in samples]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Complete reference containing stepN.bin, vae.bin, rgb.bin")
    parser.add_argument("--exe", type=Path, default=Path("target/release/examples/vae_bench.exe"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--devices", choices=("cuda", "vulkan"), nargs="+", default=["cuda", "vulkan"])
    parser.add_argument("--precision", choices=("auto", "precise", "fast"), default="auto")
    parser.add_argument("--memory", choices=("auto", "high", "normal", "low", "cpu-offload"), default="high")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--hot", type=int, default=10)
    parser.add_argument("--profile", action="store_true", help="Collect native GPU timings. Adds overhead")
    parser.add_argument("--forge", type=Path, help="Also replay through the corresponding isolated Forge profile")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--solver", help=argparse.SUPPRESS)
    parser.add_argument("--count", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.reference, args.out = args.reference.resolve(), args.out.resolve()
    manifest, latent = inputs(args.reference)
    c = manifest["args"]
    if args.worker:
        return forge_worker(args, manifest, latent)
    if not 3 <= args.warmup <= 10000 or not 10 <= args.hot <= 10000:
        parser.error("Require 3+ warmups and 10+ measurements")
    if args.forge:
        args.forge = args.forge.resolve()
        if manifest.get("profile") not in ("fp16", "default") or args.forge != Path(c["forge"]).resolve():
            parser.error("Use a matching, independently recorded Forge manifest for --forge")
    if (args.out.is_relative_to(args.reference) or args.out.exists()
            or (c.get("forge") and args.out.is_relative_to(Path(c["forge"]).resolve().parent))):
        parser.error("Use a new directory outside the reference and Forge installation")
    if len(set(args.devices)) != len(args.devices):
        parser.error("Duplicate backend")
    args.exe = args.exe.resolve(strict=True)
    args.out.mkdir(parents=True)
    limits = json.loads((HERE / "fp16-flow.json").read_text("utf-8"))
    config = dict(reference=str(args.reference), reference_profile=manifest.get("profile", "precise"),
                  width=c["width"], height=c["height"], latent=str(latent), latent_sha256=sha256(latent),
                  vae=c["vae"], vae_sha256=sha256(Path(c["vae"])), exe_sha256=sha256(args.exe),
                  precision=args.precision, memory=args.memory, warmup=args.warmup, hot=args.hot,
                  native_profiling=args.profile, scope="VAE only, wall seconds including readback")
    write(args.out / "config.json", config)
    runs, samples, errors = [], [], []
    for backend in (["forge"] if args.forge else []) + args.devices:
        try:
            target = run(args, backend, manifest, latent)
            result, rows = check(args, backend, target, config, limits)
            samples.extend(rows)
            runs.append(result)
            errors.extend(f"{backend}: {e}" for e in result["errors"])
        except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
            errors.append(f"{backend}: {exc} (see {backend}.log)")
    if sha256(latent) != config["latent_sha256"]:
        errors.append("Reference latent changed during replay")
    if samples:
        table(args.out / "samples.csv", samples)
        table(args.out / "summary.csv", [dict(backend=r["backend"], first_s=r["first_s"],
                                             peak_bytes=r["peak_bytes"], **r["hot_s"]) for r in runs])
    write(args.out / "report.json", dict(config=config, runs=runs, errors=errors))
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
