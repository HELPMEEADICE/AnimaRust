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
LONG_PROMPT = (
    "masterpiece, best quality, scenery, a small (red cabin:1.2) beside a mountain lake, "
    + " ".join(
        f"{subject} in the {position}, bright autumn morning, blue sky, quiet water, "
        "soft reflected light, detailed landscape, delicate ink outlines, natural colors,"
        for position in ("foreground", "middle distance", "background")
        for subject in ("tall pine trees", "yellow maple leaves", "weathered wooden fences",
                        "smooth granite rocks", "small white wildflowers", "green hills",
                        "a winding trail")
    )
    + " distant snow capped peaks, (orange clouds:1.1)"
)


def stages(steps):
    names = {"noise", "rope", "attn", "vae", "rgb"}
    names.update(prefix + node for prefix in ("", "neg_")
                 for node in ("qwen_ids", "t5_ids", "text", "cond", "pred"))
    names.update(f"block{i}" for i in range(28))
    names.update(f"step{i + 1}" for i in range(steps))
    return names


def check_report(records, params, device, vulkan_fast):
    wanted = stages(params["steps"])
    metrics = {x["stage"]: x["metrics"] for x in records if "stage" in x}
    summary = records[-1] if records else {}
    plan = summary.get("precision", {})
    fast = device == "vulkan" and vulkan_fast
    valid = (len(records) == len(wanted) + 1 and set(metrics) == wanted
             and summary.get("backend") == device and summary.get("seed") == params["seed"]
             and summary.get("vulkan_precise") is (device == "vulkan" and not fast)
             and plan.get("mode") == ("legacy-vulkan-fast" if fast else "precise")
             and bool(plan.get("attention")) and bool(plan.get("gemm")))
    return metrics, wanted - metrics.keys(), valid


def inputs(args):
    for w, h, seed, steps in ([(512, 384, 9876, 12)] if args.long_prompt else CASES):
        for sampler, scheduler in PAIRS:
            name = ("long-" if args.long_prompt else "") + f"{w}-{h}-{seed}-{steps}"
            folder = args.references / name / sampler / "ref"
            if args.original and (w, h, seed, steps) == CASES[0]:
                folder = args.original / f"solver-{sampler}" / "ref"
            if args.export and not (folder / "manifest.json").exists():
                folder.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run([sys.executable, "-B", str(ROOT / "reference.py"),
                                "--forge", str(args.export), "--output", str(folder),
                                "--width", str(w), "--height", str(h), "--seed", str(seed),
                                "--steps", str(steps), "--shift", "3", "--sampler", sampler,
                                "--scheduler", scheduler,
                                *(["--prompt", LONG_PROMPT] if args.long_prompt else [])], check=True)
            manifest = json.loads((folder / "manifest.json").read_text("utf-8"))
            params = manifest["args"]
            expected = dict(width=w, height=h, seed=seed, steps=steps, sampler=sampler,
                            scheduler=scheduler, shift=3., cfg=4., noise=None, rng="cpu")
            if any(params.get(k) != v for k, v in expected.items()) or params.get("lora"):
                raise ValueError(f"Unexpected reference settings at {folder}")
            if set(manifest["shapes"]) != stages(steps) or manifest.get("step_inputs_sha256"):
                raise ValueError(f"Expected a complete, freely sampled standard model at {folder}")
            if args.long_prompt:
                sizes = manifest["shapes"]
                if (params["prompt"] != LONG_PROMPT or sizes["qwen_ids"][-1] <= 512
                        or sizes["t5_ids"][-1] <= 512 or sizes["cond"][1] != sizes["t5_ids"][-1]):
                    raise ValueError(f"Unexpected long prompt or truncated context at {folder}")
            yield name, params, folder


def run(args):
    rows = []
    failed = 0
    for name, params, ref in inputs(args):
        for device in args.devices:
            folder = args.out / name / f"{device}-{params['sampler']}"
            folder.mkdir(parents=True, exist_ok=False)
            opts = [str(args.exe.resolve()), "validate", "--backend", device,
                    "--dump", str(folder / "trace"), "--output", str(folder / "result.png"),
                    "--reference", str(ref)]
            if device == "cuda" or not (args.vulkan_precise or args.vulkan_fast):
                opts += ["--precision", "precise"]
            if args.vulkan_precise and device == "vulkan":
                opts.append("--vulkan-precise")
            if args.vulkan_fast and device == "vulkan":
                opts.append("--vulkan-fast")
            for key in ("model", "text_encoder", "vae", "prompt", "negative", "seed",
                        "steps", "cfg", "shift", "width", "height", "sampler", "scheduler"):
                opts += ["--" + key.replace("_", "-"), str(params[key])]
            with (folder / "progress.log").open("wb") as log:
                proc = subprocess.run(opts, stdout=subprocess.PIPE, stderr=log)
            (folder / "report.jsonl").write_bytes(proc.stdout)
            records = list(map(json.loads, proc.stdout.splitlines()))
            metrics, missing, valid = check_report(records, params, device, args.vulkan_fast)
            steps = [f"step{i + 1}" for i in range(params["steps"])]
            # Exact mode additionally catches sign-bit changes at floating zero.
            def identical(key):
                candidate = folder / "trace" / (key + ".bin")
                expected = ref / (key + ".bin")
                return (candidate.is_file() and expected.is_file()
                        and candidate.read_bytes() == expected.read_bytes())

            diff = [k for k in steps if metrics.get(k, {}).get("max_abs") != 0.
                    or (args.exact_steps and not identical(k))]
            bad = proc.returncode != 0 or not valid or (args.exact_steps and bool(diff))
            failed += bad
            print(name, device, params["sampler"], "FAIL" if bad else "PASS",
                  "different steps", diff, "missing", sorted(missing), "report valid", valid, flush=True)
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
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--vulkan-precise", action="store_true")
    mode.add_argument("--vulkan-fast", action="store_true")
    p.add_argument("--long-prompt", action="store_true", help="Test both encoders beyond 512 tokens")
    p.add_argument("--exact-steps", action="store_true", help="Additionally require identical latents")
    sys.exit(run(p.parse_args()))
