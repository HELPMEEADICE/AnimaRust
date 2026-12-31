"""Verify the recorded inputs, then compare native and Forge integration."""

import argparse
import csv
from decimal import Decimal, localcontext
import hashlib
import json
from pathlib import Path

import numpy as np

from compare import metrics, raw


def differences(a, b):
    return int(np.count_nonzero(a.view("<u4") != b.view("<u4")))


def ulps(a, b):
    # These diagnostics use nonnegative quantities only, with -0 possible at t=1.
    if not (np.isfinite([a, b]).all() and min(a, b) >= 0):
        raise ValueError(f"Invalid coefficient pair {a}, {b}")
    return abs(int(abs(a).view("<u4")) - int(abs(b).view("<u4")))


def verify_recurrence(folder, shape, grid, rows, name, sampler):
    """Cross-check the diagnostic scalars against actual integration outputs."""
    if len(rows) != len(grid) - 2:
        raise ValueError("Missing scalar row")
    x = raw(folder, "noise", shape)
    old = None
    one = np.float32(1.0)
    for step, sigma in enumerate(grid[:-1], 1):
        d = x - sigma * raw(folder, f"velocity{step}", shape)
        if step == len(grid) - 1:
            x = d
        elif sampler == "euler-a":
            coeff = rows[step - 1]
            ratio = coeff["ratio"]
            x = coeff["scale"] * (ratio * x + (one - ratio) * d)
            x += coeff["up"] * raw(folder, f"draw{step}", shape)
        else:
            coeff = rows[step - 1]
            k = coeff["k"]
            corrected = d if old is None else (one + k) * d - k * old
            x = coeff["a"] * x + coeff["b"] * corrected
            old = d
        if differences(x, raw(folder / name, f"step{step}", shape)):
            raise ValueError(f"Scalar diagnosis does not reproduce {name} step {step}")


def analyze(folder, sampler):
    manifest = json.loads((folder / "manifest.json").read_text("utf-8"))
    for path in folder.glob("*.bin"):
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"].get(path.name):
            raise ValueError(f"Capture changed at {path}")
    if {p.name for p in folder.glob("*.bin")} != set(manifest["sha256"]):
        raise ValueError("Incomplete capture")
    if manifest["args"]["sampler"] != sampler:
        raise ValueError("Capture directory and sampler disagree")
    shape = manifest["shape"]
    grid = raw(folder, "sigmas", [len(manifest["sigmas"])])
    if not np.array_equal(grid, manifest["sigmas"]):
        raise ValueError("Corrupt sigma grid")

    coeffs = manifest["coefficients"]
    with (folder / "rust/scalars.csv").open(encoding="utf-8") as f:
        coeffs["rust"] = list(csv.DictReader(f))
    for name, rows in coeffs.items():
        rows = [{k: np.float32(v) for k, v in row.items()} for row in rows]
        coeffs[name] = rows
        verify_recurrence(folder, shape, grid, rows, name, sampler)

    draws = len(grid) - 1 if sampler == "euler-a" else 1
    for i in range(draws):
        expected = raw(folder, "noise" if i == 0 else f"draw{i}", shape)
        generated = raw(folder / "rust", f"draw{i}", shape)
        print(f"{sampler} CPU RNG draw {i}, differing elements {differences(expected, generated)}")
    for i, (cuda, host) in enumerate(zip(coeffs["cuda"], coeffs["rust"]), 1):
        diffs = {k: ulps(v, host[k]) for k, v in cuda.items() if host[k] != v}
        if diffs:
            print(f"{sampler} step {i} CUDA vs Rust ULP differences {diffs}")
        if sampler == "dpmpp-2m":
            with localcontext() as ctx:
                ctx.prec = 50
                exact = 1 - Decimal(-float(host["h"])).exp()
                rounded = np.float32(float(exact))
            if host["b"] != rounded:
                print(f"step {i} Rust b differs by {ulps(host['b'], rounded)} ULP from 1-exp(-h)={exact}")
    for step in range(1, len(grid)):
        key = f"step{step}"
        expected = raw(folder, key, shape)
        if differences(expected, raw(folder / "cuda", key, shape)):
            raise ValueError(f"CUDA replay differs from original {key}")
        cpu = raw(folder / "cpu", key, shape)
        actual = raw(folder / "rust", key, shape)
        yield dict(
            sampler=sampler,
            step=step,
            sigma=grid[step - 1],
            diff_cuda=differences(expected, actual),
            diff_cpu=differences(cpu, actual),
            **metrics(expected, actual),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    rows = [row for case in ("euler-a", "dpmpp-2m") for row in analyze(args.root / case, case)]
    with args.csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["sampler"], row["step"], "max_abs", row["max_abs"], "relative_rmse", row["relative_rmse"])
