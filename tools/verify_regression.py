"""Recompute all 22 GPU runs independently from their saved traces and PNGs.

This CPU-only check uses the fixed fp16-flow profile and also compares the
independent Python measurements against every metric emitted by Rust validate.
"""
import argparse
import csv
import json
from pathlib import Path, PureWindowsPath
import tempfile

from PIL import Image
import check_reports
import compare


CASES = ("", "29", "8", "_lora", "29_lora", "8_lora", "fp8", "fp8_lora",
         "gguf", "aio_lora", "silver")
FIELDS = ("stage", "max_abs", "mean_abs", "rmse", "relative_rmse", "cosine", "psnr_db", "ssim")
# Native diagnostics have no corresponding tensor in the historical 22 references.
DIAGNOSTICS = {"time_norm", "time_global", "patch", "modulation", "ada",
               "q_proj", "k_proj", "key", "value", "sdpa"}


def expected(case):
    depth = 40 if case in ("29", "8", "29_lora", "8_lora", "silver") else 28
    steps = 8 if case == "aio_lora" else 12
    both = ("qwen_ids", "t5_ids", "text", "cond", "pred")
    stages = {prefix + name for prefix in ("", "neg_") for name in both}
    stages.update(("noise", "rope", "attn", "vae", "rgb"))
    stages.update(f"block{i}" for i in range(depth))
    stages.update(f"step{i}" for i in range(1, steps + 1))
    return stages, steps


def check_inputs(ref, run, case, backend):
    manifest = json.loads((ref / "manifest.json").read_text("utf-8"))
    args = manifest["args"]
    required, steps = expected(case)
    lines = (run / "report.jsonl").read_text("utf-8-sig").splitlines()
    summary = json.loads(lines[-1])
    current = "precision" in summary
    if current:
        plan = summary["precision"]
        if (plan.get("mode") != "precise" or not plan.get("attention") or not plan.get("gemm")):
            raise ValueError("expected the Precise execution plan")
    vulkan_precise = current and backend == "vulkan"
    if (len(lines) != len(required) + 1 or summary["backend"] != backend or summary["seed"] != 1234
            or (backend == "vulkan" and summary["vulkan_precise"] is not vulkan_precise)):
        raise ValueError("incomplete native report or unexpected backend, seed or mode")
    candidate = {p.stem for p in (run / "trace").glob("*.bin")}
    if current:
        candidate -= DIAGNOSTICS
    if set(manifest["shapes"]) != required or candidate != required:
        raise ValueError("missing or unexpected reference/candidate stages")
    cfg = 1 if case == "aio_lora" else 4
    strength = 0.35 if case == "aio_lora" else 0.6
    adapters = [s.rsplit(":", 1) for s in args.get("lora", [])]
    scales = [float(scale) for _, scale in adapters]
    if (args["steps"] != steps or args["cfg"] != cfg or args["shift"] != 1
            or args["seed"] != 1234 or args["width"] != 512 or args["height"] != 512
            or args.get("sampler", "euler") != "euler" or args.get("scheduler", "uniform") != "uniform"
            or scales != ([strength] if case.endswith("_lora") else [])):
        raise ValueError("unexpected reference parameters")
    with Image.open(run / "result.png") as picture:
        metadata = picture.info["parameters"]
        # Saved manifests may carry either Windows or POSIX paths.
        model = PureWindowsPath(args["model"]).name
        loras = ", ".join(f'("{PureWindowsPath(name).name}", {float(scale):g})' for name, scale in adapters)
        label = "vulkan-precise" if vulkan_precise else backend
        if (picture.size != (512, 512)
                or not metadata.startswith(f"{args['prompt']}\nNegative prompt: {args['negative']}\n")
                or f"Steps: {steps}, Sampler: Euler, Scheduler: Uniform, Shift: 1, CFG scale: {cfg}, Seed: 1234," not in metadata
                or f"Model: {model}, LoRA: [{loras}]," not in metadata
                or f"Backend: {label}, RNG: injected," not in metadata):
            raise ValueError("unexpected PNG parameters")


def verify(ref, run, case, backend, out, limits):
    check_inputs(ref, run, case, backend)
    result = compare.compare(ref, run / "trace", png=run / "result.png", limits=limits)
    if not result["full_trace"] or result["errors"]:
        raise ValueError(f"failed parity: {result['errors']}")
    rows = result["metrics"]
    path = out / f"{backend}{case}.csv"
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for stage, values in rows.items():
            writer.writerow({"stage": stage, **values})
    count, difference = check_reports.verify(path, run / "report.jsonl")
    if difference > 1e-9:
        raise ValueError(f"native and Python measurements differ by {difference}")
    exact = sum(r["max_abs"] == 0 for r in rows.values())
    rgb = rows["rgb"]
    print(f"{backend}{case} stages={count} exact={exact} PSNR={float(rgb['psnr_db']):.4f} "
          f"SSIM={rgb['ssim']:.7f} metric_delta={difference:.4g}", flush=True)
    return count, exact, difference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="matrix.ps1 output directory")
    parser.add_argument("--root", type=Path, default=Path("artifacts"), help="parent of reference*")
    parser.add_argument("--out", type=Path, required=True, help="new directory for verified CSV files")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("pick a new output directory to preserve previous reports")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    profile = json.loads(Path(__file__).with_name("fp16-flow.json").read_text("utf-8"))
    total = matched = 0
    worst = 0.0
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        for backend in ("cuda", "vulkan"):
            for case in CASES:
                ref = args.root / f"reference{case}"
                run = args.run / f"{backend}{case}"
                try:
                    count, exact, difference = verify(ref, run, case, backend, Path(tmp), profile)
                except (OSError, ValueError, KeyError, IndexError) as error:
                    raise SystemExit(f"{run}: {error}") from error
                total += count
                matched += exact
                worst = max(worst, difference)
        Path(tmp).rename(args.out)
    print(f"{2 * len(CASES)} runs, {total} stages, {matched} exact, max metric delta {worst:.7g}")


if __name__ == "__main__":
    main()
