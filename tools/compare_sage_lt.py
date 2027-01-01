"""Rank cuBLASLt JSONL trials by median CUDA event time at zero bit mismatches.

Run one log at a time. A repeated index for the same shape may be a different
run, so it is never silently combined with other samples.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from precision_bench import statistics_row, write

SAMPLES = 50
KEY = ("case", "dtype", "m", "n", "k")
CONFIG = ("index", "id", "tile", "split", "reduction", "workspace")
PROJECTIONS = ("self.q", "self.k", "self.v", "self.qkv")
LIMITS = [
    "These CUDA event samples measure isolated fixed-input matrix multiplications only.",
    "Zero bit mismatches apply only to the logged tensors and reference. Other shapes, models,"
    " devices, library versions and end-to-end trajectories require separate checks.",
    "Index 0 is the logged default. Selection minimizes the median among exact outputs,"
    " breaking ties by lower index. Workspace is in bytes and is not a selection constraint.",
    "The default and best QKV rows match dtype, M, K and equal projection widths N/3."
    " Adding separate medians is an estimate, not the measured latency of a combined sequence.",
    "Repacking weights, splitting outputs, alignment costs, launch gaps and memory pressure"
    " can change end-to-end results. A missing or inexact baseline has no valid speedup.",
]


def parse_trial(line):
    item = json.loads(line)
    if not isinstance(item, dict):
        raise ValueError("expected a JSON object")
    for field in ("case", "dtype"):
        if not isinstance(item.get(field), str) or not item[field].strip():
            raise ValueError(f"missing or invalid {field}")
    for field in ("m", "n", "k", *CONFIG, "mismatches", "elements"):
        if type(item.get(field)) is not int:
            raise ValueError(f"expected integer {field}")
    if min(item["m"], item["n"], item["k"]) < 1 or min(item["workspace"], item["index"]) < 0:
        raise ValueError("invalid dimensions, workspace or index")
    if item["elements"] != item["m"] * item["n"] or not 0 <= item["mismatches"] <= item["elements"]:
        raise ValueError("invalid output size or mismatch count")
    times = item.get("event_ms")
    if (not isinstance(times, list) or len(times) != SAMPLES or any(
            type(t) not in (int, float) or not math.isfinite(t) or t <= 0 for t in times)):
        raise ValueError(f"expected {SAMPLES} positive finite event_ms values")
    stats = statistics_row(times)
    row = {k: item[k] for k in (*KEY, *CONFIG, "mismatches", "elements")}
    row.update(exact=item["mismatches"] == 0, samples=stats.pop("n"),
               **{f"{k}_ms": v for k, v in stats.items()}, event_ms=times)
    return row


def describe(key, trials):
    default = trials.get(0)
    eligible = [t for t in trials.values() if t["exact"]]
    best = min(eligible, key=lambda t: (t["median_ms"], t["index"]), default=None)
    issues = []
    if not default:
        issues.append("missing_default")
    elif not default["exact"]:
        issues.append("inexact_default")
    if not best:
        issues.append("no_exact_algorithm")
    row = dict(zip(KEY, key))
    row.update(tested=len(trials), eligible=len(eligible), rejected=len(trials) - len(eligible),
               status=",".join(issues) or "ok")
    for label, trial in (("default", default), ("best", best)):
        for field in (*CONFIG, "mismatches", "median_ms"):
            row[f"{label}_{field}"] = trial[field] if trial else None
    row["speedup"] = None if issues else default["median_ms"] / best["median_ms"]
    row["saved_ms"] = None if issues else default["median_ms"] - best["median_ms"]
    return row


def projection_rows(summaries):
    families = {}
    for r in summaries:
        name = r["case"]
        if name in PROJECTIONS:
            width = r["n"] if name == "self.qkv" else r["n"] * 3
            families.setdefault((r["dtype"], r["m"], width, r["k"]), {})[name] = r
    for (dtype, m, width, k), family in sorted(families.items()):
        for choice in ("default", "best"):
            row = dict(dtype=dtype, m=m, qkv_n=width, k=k, choice=choice)
            issues = []
            for name in PROJECTIONS:
                r = family.get(name)
                prefix = name.split(".")[1]
                for field in ("index", "median_ms", "workspace", "mismatches"):
                    row[f"{prefix}_{field}"] = r[f"{choice}_{field}"] if r else None
                if not r:
                    issues.append(f"missing_{prefix}")
                elif row[f"{prefix}_index"] is None:
                    issues.append(f"no_{choice}_{prefix}")
                elif row[f"{prefix}_mismatches"]:
                    issues.append(f"inexact_{prefix}")
            split = [row[f"{key}_median_ms"] for key in "qkv"]
            total = None if None in split else math.fsum(split)
            row.update(status=",".join(issues) or "ok", sum_medians_ms=total,
                       speedup=None if issues else total / row["qkv_median_ms"],
                       saved_ms=None if issues else total - row["qkv_median_ms"])
            yield row


def summarize(source):
    raw = source.read_bytes()
    groups, trials = {}, []
    for number, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        try:
            trial = parse_trial(line)
            group = groups.setdefault(tuple(trial[k] for k in KEY), {})
            if trial["index"] in group:
                raise ValueError(f"duplicate index {trial['index']} for the same case, dtype and shape")
            group[trial["index"]] = trial
            trials.append(trial)
        except (ValueError, OverflowError) as error:
            raise ValueError(f"{source}:{number}: {error}") from error
    if not trials:
        raise ValueError("empty input")
    summaries = [describe(key, rows) for key, rows in sorted(groups.items())]
    return dict(source=str(source), sha256=hashlib.sha256(raw).hexdigest(), limits=LIMITS,
                algorithms=trials, summary=summaries, qkv=list(projection_rows(summaries)))


def save(report, out):
    out.mkdir(parents=True, exist_ok=False)
    write(out / "report.json", report)
    for name in ("algorithms", "summary", "qkv"):
        rows = report[name]
        if not rows:
            continue
        with (out / f"{name}.csv").open("x", encoding="utf-8", newline="") as file:
            keys = [k for k in rows[0] if k != "event_ms"]
            writer = csv.DictWriter(file, fieldnames=keys, lineterminator="\n")
            writer.writeheader()
            writer.writerows({k: row[k] for k in keys} for row in rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="one cuBLASLt JSONL run")
    p.add_argument("--out", type=Path, required=True, help="new output directory")
    args = p.parse_args(argv)
    try:
        report = summarize(args.source)
        save(report, args.out)
    except (ValueError, OSError) as error:
        p.error(str(error))
    for r in report["summary"]:
        print(*(r[k] for k in KEY), f"exact={r['eligible']}/{r['tested']}",
              f"default_ms={r['default_median_ms']} best_index={r['best_index']}",
              f"best_ms={r['best_median_ms']} speedup={r['speedup']}", r["status"])
    for r in report["qkv"]:
        print("QKV", r["dtype"], r["m"], r["qkv_n"], r["k"], r["choice"],
              f"sum_ms={r['sum_medians_ms']} fused_ms={r['qkv_median_ms']}",
              f"speedup={r['speedup']}", r["status"])
    print(*LIMITS, sep="\n")


if __name__ == "__main__":
    main()
