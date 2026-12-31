"""Compare raw Rust dumps with tools/reference.py. No inference dependencies."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image


def ssim(a, b, peak):
    """11x11 Gaussian SSIM, valid centers, population moments, averaged channels."""
    from scipy.ndimage import gaussian_filter

    if a.ndim != 3 or a.shape[-1] != 3 or min(a.shape[:2]) < 11:
        raise ValueError("Expected HWC RGB with at least 11 pixels per side")
    c1, c2 = (0.01 * peak) ** 2, (0.03 * peak) ** 2

    def smooth(x):
        return gaussian_filter(x, sigma=(1.5, 1.5), radius=5, axes=(0, 1))

    u, v = smooth(a), smooth(b)
    var_a = smooth(a * a) - u * u
    var_b = smooth(b * b) - v * v
    cov = smooth(a * b) - u * v
    luminance = (2 * u * v + c1) / (u * u + v * v + c1)
    contrast = (2 * cov + c2) / (var_a + var_b + c2)
    return float((luminance * contrast)[5:-5, 5:-5].mean())


def metrics(a, b, image=False):
    if a.shape != b.shape or not a.size:
        raise ValueError(f"Shape mismatch or empty input: {a.shape} vs {b.shape}")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Non-finite tensor")
    a, b = a.astype(np.float64, copy=False), b.astype(np.float64, copy=False)
    error = np.abs(a - b)
    rmse = math.sqrt(np.mean(error * error))
    aa, bb = float(np.mean(a * a)), float(np.mean(b * b))
    if aa and bb:
        cosine = float(np.clip(np.mean(a * b) / math.sqrt(aa * bb), -1, 1))
    else:
        cosine = float(aa == bb)
    result = {
        "max_abs": float(error.max()), "mean_abs": float(error.mean()),
        "rmse": rmse, "cosine": cosine,
        "relative_rmse": rmse / math.sqrt(aa) if aa else (None if rmse else 0.0),
    }
    if image:
        if any(x.min() < 0 or x.max() > 255 or not np.equal(x, np.round(x)).all() for x in (a, b)):
            raise ValueError("Expected integer RGB samples in [0,255]")
        result["psnr_db"] = 20 * math.log10(255 / rmse) if rmse else "inf"
        result["ssim"] = ssim(a, b, 255.0)
    return result


def raw(folder, key, shape):
    if not re.fullmatch(r"[a-z0-9_]+", key):
        raise ValueError(f"Invalid tensor name {key}")
    file = folder / f"{key}.bin"
    size = file.stat().st_size
    expected = 4 * math.prod(shape)
    if size != expected:
        raise ValueError(f"{file}: expected {expected} bytes, found {size}")
    return np.fromfile(file, "<f4").reshape(shape)


def group(key):
    return re.sub(r"\d+$", "", key.removeprefix("neg_"))


def check(key, row, limits):
    errors = []
    if key.endswith("_ids") and row["max_abs"] != 0:
        errors.append(f"{key} differs")
    if limits is not None:
        criteria = limits.get(group(key))
        if not criteria:
            raise ValueError(f"No limits for {key}")
        for name, threshold in criteria.items():
            if not math.isfinite(threshold):
                raise ValueError(f"Non-finite threshold {name}")
            if name not in row:
                raise ValueError(f"Unknown metric {name} for {key}")
            minimum = name in ("cosine", "psnr_db", "ssim")
            if row[name] is None or (float(row[name]) < threshold if minimum else float(row[name]) > threshold):
                errors.append(f"{key} {name}={row[name]} outside limit {threshold}")
    return errors


def compare(ref, actual, stages=None, png=None, limits=None):
    manifest = json.loads((ref / "manifest.json").read_text("utf-8"))
    if manifest.get("step_inputs_sha256"):
        raise ValueError("Use isolate_steps.py for local diagnostics, not free-running acceptance")
    shapes = manifest["shapes"]
    if not shapes:
        raise ValueError("Empty reference. Rerun reference.py without --benchmark")
    keys = stages or list(shapes)
    rows, errors = {}, []
    for key in keys:
        if key not in shapes:
            raise ValueError(f"Missing reference {key}")
        shape = shapes[key]
        a = raw(ref, key, shape)
        if key == "rgb" and png:
            with Image.open(png) as image:
                if image.format != "PNG":
                    raise ValueError(f"{png} is not PNG")
                b = np.array(image.convert("RGB"))
            if (actual / "rgb.bin").is_file() and not np.array_equal(b, raw(actual, key, shape)):
                errors.append("PNG does not match the Rust RGB dump")
        else:
            b = raw(actual, key, shape)
        row = metrics(a, b, key == "rgb")
        rows[key] = row
        errors.extend(check(key, row, limits))
    return {
        "reference": str(ref), "candidate": str(actual),
        "model": manifest["args"]["model"], "lora": manifest["args"].get("lora", []),
        "profile": limits, "full_trace": set(rows) == set(shapes),
        "metrics": rows, "errors": errors,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--stages", nargs="+", help="Explicit diagnostic subset of stage names")
    p.add_argument("--png", type=Path, help="Check the saved PNG as the RGB stage")
    p.add_argument("--report", type=Path, help="Write a machine-readable report")
    p.add_argument("--csv", type=Path, help="Export per-stage metrics without local model paths")
    p.add_argument("--limits", type=Path, help="JSON thresholds by group, e.g. step, block, rgb")
    args = p.parse_args()
    limits = json.loads(args.limits.read_text("utf-8")) if args.limits else None
    report = compare(args.reference, args.candidate, args.stages, args.png, limits)
    if args.report:
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False), "utf-8")
    if args.csv:
        with args.csv.open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=[
                "stage", "max_abs", "mean_abs", "rmse", "relative_rmse", "cosine", "psnr_db", "ssim"
            ])
            writer.writeheader()
            for key, row in report["metrics"].items():
                writer.writerow({"stage": key, **row})
    print(f"{'stage':16} {'max_abs':>11} {'mean_abs':>11} {'rmse':>11} {'relative':>11} {'cosine':>11}")
    for key, r in report["metrics"].items():
        rel = r["relative_rmse"]
        rel = "undefined" if rel is None else f"{rel:.5g}"
        print(f"{key:16} {r['max_abs']:11.5g} {r['mean_abs']:11.5g} {r['rmse']:11.5g} "
              f"{rel:>11} {r['cosine']:11.8f}")
        if key == "rgb":
            print(f"PSNR {float(r['psnr_db']):.3f} dB, SSIM {r['ssim']:.6f}")
    if report["errors"]:
        raise SystemExit("\n".join(report["errors"]))
    if not limits or not report["full_trace"]:
        print("Diagnostic report only. Full acceptance requires all stages and explicit limits.")


if __name__ == "__main__":
    main()
