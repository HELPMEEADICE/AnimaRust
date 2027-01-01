"""Validate the standalone, mixed Q4_K/Q5_K model with a real 28-block LoRA.

Run reference.py first. Only use a trusted local manifest. No latent from an
intermediate denoising step may be fed back to either candidate.
"""
import argparse
import filecmp
import json
from pathlib import Path
import subprocess
import sys

import check_reports


def settings(manifest):
    args = manifest["args"]
    stages = {"text", "cond", "qwen_ids", "t5_ids", "pred"}
    stages |= {"neg_" + k for k in stages}
    stages |= {"noise", "attn", "rope", "vae", "rgb"}
    stages |= {f"block{i}" for i in range(28)}
    stages |= {f"step{i}" for i in range(1, 13)}
    if (set(manifest["shapes"]) != stages or manifest.get("step_inputs_sha256")
            or any(args.get(k) for k in ("step_inputs", "noise", "latent", "benchmark"))
            or args.get("rng") != "cpu" or manifest["lora_matches"] != [280]
            or len(args["lora"]) != 1):
        raise ValueError("Expected a full free-running reference with 280 LoRA targets")
    if (Path(args["model"]).suffix.lower() != ".gguf"
            or args["model"] in (args["text_encoder"], args["vae"])):
        raise ValueError("Expected separate GGUF, text and VAE files")
    return [item for key in ("model", "text_encoder", "vae", "prompt", "negative", "width",
                              "height", "steps", "cfg", "shift", "seed", "sampler", "scheduler")
            for item in ("--" + key.replace("_", "-"), str(args[key]))] + ["--lora", args["lora"][0]]


def run(cli, common, backend, injected):
    tag = f"{backend}-" + ("injected" if injected else "seed")
    folder = cli.output / tag
    folder.mkdir()
    png, dump = folder / "result.png", folder / "trace"
    command = [cli.exe, "validate" if injected else "generate", "--precision", "precise", "--backend", backend,
               *common, "--dump", dump, "--output", png]
    if injected:
        command.extend(["--noise", cli.reference / "noise.bin", "--reference", cli.reference])
    raw = folder / "native.jsonl"
    with raw.open("wb") as output, (folder / "progress.log").open("wb") as log:
        rc = subprocess.run(command, stdout=output, stderr=log).returncode
    if not png.is_file():
        raise RuntimeError(f"{tag} did not generate an image. See {folder / 'progress.log'}")
    report, csv = folder / "report.json", folder / "metrics.csv"
    tools = Path(__file__).parent
    with (folder / "compare.log").open("wb") as log:
        subprocess.run([sys.executable, "-B", tools / "compare.py", cli.reference, dump,
                        "--png", png, "--limits", tools / "fp16-flow.json",
                        "--report", report, "--csv", csv], stdout=log, check=True)
    if rc:
        raise RuntimeError(f"{tag} exited with {rc}. See {folder / 'progress.log'}")
    result = json.loads(report.read_text("utf-8"))
    if not result["full_trace"] or result["errors"]:
        raise ValueError(f"Failed {tag}: {result['errors']}")
    if injected:
        _, delta = check_reports.verify(csv, raw)
        if delta > 1e-9:
            raise ValueError(f"Native and Python metrics disagree by {delta}")
    rows = result["metrics"]
    print(tag, len(rows), "stages", "PSNR", rows["rgb"]["psnr_db"], "SSIM", rows["rgb"]["ssim"],
          "noise max error", rows["noise"]["max_abs"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("cuda", "vulkan"), nargs="+", default=["cuda", "vulkan"])
    cli = parser.parse_args()
    manifest = json.loads((cli.reference / "manifest.json").read_text("utf-8"))
    common = settings(manifest)
    if cli.output.resolve().is_relative_to(Path(manifest["args"]["forge"]).resolve().parent):
        parser.error("Choose a fresh output folder outside Forge")
    cli.output.mkdir(parents=True, exist_ok=False)
    failed = []
    for backend in cli.backend:
        passed = True
        for injected in (False, True):
            try:
                run(cli, common, backend, injected)
            except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
                passed = False
                failed.append(f"{backend} injected={injected}: {error}")
        if passed:
            seed, injected = (cli.output / f"{backend}-{mode}" / "trace"
                              for mode in ("seed", "injected"))
            different = [k for k in manifest["shapes"]
                         if not filecmp.cmp(seed / f"{k}.bin", injected / f"{k}.bin", shallow=False)]
            print(backend, "seed and injected byte differences at stages", different)
    if failed:
        raise SystemExit("\n".join(failed))


if __name__ == "__main__":
    main()
