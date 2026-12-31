"""Run independent seeded trajectories against the strict CLI profile.

The reference executable is only used with --export. The native executable
receives no latent, intermediate prediction, cache or random numbers.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

CASES = [(384, 256, 1234, 8), (384, 256, 1235, 8),
         (512, 512, 114514, 8), (512, 512, 1234, 20)]
PAIRS = [("euler-a", "simple"), ("dpmpp-2m", "normal")]
ROOT = Path(__file__).resolve().parent


def inputs(args):
    for w, h, seed, steps in CASES:
        for sampler, scheduler in PAIRS:
            name = f"{w}-{h}-{seed}-{steps}"
            folder = args.references / name / sampler / "ref"
            if args.original and (w, h, seed, steps) == CASES[0]:
                folder = args.original / f"solver-{sampler}" / "ref"
            if args.export and not (folder / "manifest.json").exists():
                folder.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run([sys.executable, "-B", str(ROOT / "reference.py"),
                                "--forge", str(args.export), "--output", str(folder),
                                "--width", str(w), "--height", str(h), "--seed", str(seed),
                                "--steps", str(steps), "--shift", "3", "--sampler", sampler,
                                "--scheduler", scheduler], check=True)
            params = json.loads((folder / "manifest.json").read_text("utf-8"))["args"]
            expected = dict(width=w, height=h, seed=seed, steps=steps, sampler=sampler,
                            scheduler=scheduler, shift=3., cfg=4., noise=None, rng="cpu")
            if any(params.get(k) != v for k, v in expected.items()) or params.get("lora"):
                raise ValueError(f"Unexpected reference settings at {folder}")
            yield name, params, folder


def run(args):
    rows = []
    failed = 0
    for name, params, ref in inputs(args):
        for device in args.devices:
            folder = args.out / name / f"{device}-{params['sampler']}"
            folder.mkdir(parents=True, exist_ok=True)
            opts = [str(args.exe.resolve()), "validate", "--backend", device,
                    "--dump", str(folder / "trace"), "--output", str(folder / "result.png"),
                    "--reference", str(ref)]
            if args.vulkan_precise and device == "vulkan":
                opts.append("--vulkan-precise")
            for key in ("model", "text_encoder", "vae", "prompt", "negative", "seed",
                        "steps", "cfg", "shift", "width", "height", "sampler", "scheduler"):
                opts += ["--" + key.replace("_", "-"), str(params[key])]
            with (folder / "progress.log").open("wb") as log:
                proc = subprocess.run(opts, stdout=subprocess.PIPE, stderr=log)
            (folder / "report.jsonl").write_bytes(proc.stdout)
            metrics = {x["stage"]: x["metrics"]
                       for x in map(json.loads, proc.stdout.splitlines()) if "stage" in x}
            steps = [f"step{i + 1}" for i in range(params["steps"])]
            wanted = set(steps + ["noise", "pred", "neg_pred", "rope", "cond", "neg_cond",
                                  "text", "neg_text", "attn", "vae", "rgb"])
            missing = wanted - metrics.keys()
            # Exact mode additionally catches sign-bit changes at floating zero.
            def identical(key):
                candidate = folder / "trace" / (key + ".bin")
                expected = ref / (key + ".bin")
                return (candidate.is_file() and expected.is_file()
                        and candidate.read_bytes() == expected.read_bytes())

            diff = [k for k in steps if metrics.get(k, {}).get("max_abs") != 0.
                    or (args.exact_steps and not identical(k))]
            bad = proc.returncode != 0 or bool(missing) or (args.exact_steps and bool(diff))
            failed += bad
            print(name, device, params["sampler"], "FAIL" if bad else "PASS",
                  "different steps", diff, "missing", sorted(missing), flush=True)
            for stage, values in sorted(metrics.items()):
                rows.append(dict(case=name, backend=device, sampler=params["sampler"],
                                 passed=not bad, stage=stage, **values))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "metrics.csv").open("w", encoding="utf-8", newline="") as file:
        cols = ["case", "backend", "sampler", "passed", "stage", "max_abs", "mean_abs",
                "rmse", "relative_rmse", "cosine", "psnr_db", "ssim"]
        writer = csv.DictWriter(file, fieldnames=cols, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return int(bool(failed))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--references", type=Path, required=True)
    p.add_argument("--original", type=Path, help="Use existing solver-*/ref for the first seed")
    p.add_argument("--export", type=Path, metavar="FORGE", help="Generate missing Python traces")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--devices", nargs="+", choices=["cuda", "vulkan"], default=["cuda", "vulkan"])
    p.add_argument("--exe", type=Path, required=True)
    p.add_argument("--vulkan-precise", action="store_true")
    p.add_argument("--exact-steps", action="store_true", help="Additionally require identical latents")
    sys.exit(run(p.parse_args()))
