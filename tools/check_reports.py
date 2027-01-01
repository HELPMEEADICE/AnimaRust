"""Check a native validate sweep against the published per-stage reports.

This measures agreement of the two metric implementations for the same
fixture on the same device/build. It does not replace model parity thresholds.
"""
import argparse
import csv
import json
import math
from pathlib import Path


def verify(report, trace):
    with report.open(encoding="utf-8-sig", newline="") as stream:
        expected = list(csv.DictReader(stream))
    measured = {}
    for line in trace.read_text(encoding="utf-8-sig").splitlines():
        row = json.loads(line)
        if "stage" in row:
            key = row["stage"]
            if key in measured:
                raise ValueError(f"{trace}: duplicate {key}")
            measured[key] = row["metrics"]
    stages = {r["stage"] for r in expected}
    if not expected or len(stages) != len(expected) or stages != set(measured):
        raise ValueError(f"{trace}: stage list differs from {report}")
    worst = 0.0
    for row in expected:
        stage = row.pop("stage")
        for name, value in row.items():
            if not value:
                continue
            actual = measured[stage][name]
            # Both validators encode an exactly reproduced RGB image as "inf".
            if stage == "rgb" and name == "psnr_db" and value == actual == "inf":
                if float(row["rmse"]) != 0.0 or measured[stage]["rmse"] != 0.0:
                    raise ValueError(f"{trace}: infinite PSNR with non-zero RGB error")
                continue
            if isinstance(actual, str):
                raise ValueError(f"{trace}: incompatible metric at {stage}.{name}")
            delta = abs(float(value) - actual)
            if not math.isfinite(delta):
                raise ValueError(f"{trace}: non-finite error at {stage}.{name}")
            worst = max(worst, delta)
    return len(stages), worst


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path, help="matrix output containing CASE/report.jsonl")
    cli.add_argument("--reports", type=Path, default=Path("docs/final"))
    cli.add_argument("--tolerance", type=float, default=1e-9)
    args = cli.parse_args()
    if not math.isfinite(args.tolerance) or args.tolerance < 0:
        cli.error("expected a finite nonnegative tolerance")
    paths = sorted(args.reports.glob("*.csv"))
    if not paths:
        cli.error("no per-stage reports found")
    total, maximum = 0, 0.0
    for path in paths:
        count, error = verify(path, args.run / path.stem / "report.jsonl")
        total += count
        maximum = max(maximum, error)
        if error > args.tolerance:
            raise SystemExit(f"{path}: metric difference {error} exceeds {args.tolerance}")
    print(f"{len(paths)} runs, {total} stages, max metric difference {maximum:.7g}")


if __name__ == "__main__":
    main()
