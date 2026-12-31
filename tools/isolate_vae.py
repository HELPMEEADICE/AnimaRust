"""Quantify decoder drift separately from the accumulated pre-decoder drift."""
import argparse
import hashlib
import json
from pathlib import Path

from compare import compare


def isolate(reference, native, decoded, png):
    ref = json.loads((reference / "manifest.json").read_text("utf-8"))
    replay = json.loads((decoded / "manifest.json").read_text("utf-8"))
    final = f"step{ref['args']['steps']}"
    latent = native / f"{final}.bin"
    digest = hashlib.sha256(latent.read_bytes()).hexdigest()
    if digest != replay.get("latent_sha256"):
        raise ValueError(f"Decoder replay did not use {latent}")
    if any(ref["args"][key] != replay["args"][key] for key in ("height", "width", "vae")):
        raise ValueError("Resolution or VAE path differs")
    if replay["args"].get("math_sdpa", False) != ref["args"].get("math_sdpa", False):
        raise ValueError("Use the same SDPA mode in both Python runs")
    rows = {}
    for key, a, b, stages, output in [
        ("end_to_end", reference, native, [final, "vae", "rgb"], png),
        ("same_decoder", reference, decoded, ["vae", "rgb"], decoded / "result.png"),
        ("same_latent", decoded, native, ["vae", "rgb"], png),
    ]:
        checks = compare(a, b, stages, output)
        if checks["errors"]:
            raise ValueError(checks["errors"])
        rows[key] = checks["metrics"]
    return {"latent_sha256": digest, "step": final, "comparisons": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Python full pipeline trace")
    parser.add_argument("native", type=Path, help="Rust full pipeline trace")
    parser.add_argument("decoded", type=Path, help="Python --latent replay directory")
    parser.add_argument("--png", required=True, type=Path, help="Rust image path")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = isolate(args.reference, args.native, args.decoded, args.png)
    if args.report:
        args.report.write_text(json.dumps(result, allow_nan=False, indent=2), "utf-8")
    print(f"{'comparison':14} {'VAE RMSE':>11} {'VAE rel':>11} {'RGB PSNR':>11} {'RGB SSIM':>11}")
    for key, pair in result["comparisons"].items():
        print(f"{key:14} {pair['vae']['rmse']:11.7f} {pair['vae']['relative_rmse']:11.7f}"
              f" {float(pair['rgb']['psnr_db']):11.3f} {pair['rgb']['ssim']:11.7f}")


if __name__ == "__main__":
    main()
