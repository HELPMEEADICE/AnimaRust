"""Validate ANIMA_PROFILE files and rank measured intervals by source and clock.

The GPU clock covers CUDA event pairs or Vulkan timestamp intervals. Stage
wall clocks include synchronization. Host timers can nest. Do not add clocks.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

CLOCKS = ("gpu", "host", "stage_wall")


def validate(profile):
    if not isinstance(profile, dict) or profile.get("version") != 1 or profile.get("backend") not in ("cuda", "vulkan"):
        raise ValueError("Unsupported profile version or backend")
    if profile.get("errors") != [] or not profile.get("gpu"):
        raise ValueError(f"Empty or failed capture: {profile.get('errors')}")
    if not isinstance(profile.get("device"), str):
        raise ValueError("Missing device name")
    for clock in CLOCKS:
        if not isinstance(profile.get(clock), list):
            raise ValueError(f"Missing {clock} measurements")
        for row in profile[clock]:
            if not (isinstance(row, dict)
                    and all(isinstance(row.get(col), str) for col in ("stage", "name", "op"))
                    and type(row.get("ms")) in (int, float)
                    and math.isfinite(row["ms"]) and row["ms"] >= 0
                    and type(row.get("image")) is int and row["image"] >= 0
                    and type(row.get("count")) is int and row["count"] > 0
                    and type(row.get("transfer_bytes")) is int and row["transfer_bytes"] >= 0):
                raise ValueError(f"Invalid {clock} measurement: {row}")

    counts = profile.get("counts")
    if not isinstance(counts, dict) or any(type(n) is not int or n < 0 for n in counts.values()):
        raise ValueError("Invalid command counts")
    rows = profile["gpu"]
    commands = sum(row["count"] for row in rows)
    copies = sum(row["count"] for row in rows if row["transfer_bytes"])
    expected = {"copies": copies}
    if profile["backend"] == "cuda":
        blas = sum(row["count"] for row in rows if row["name"].startswith(("cublas.", "cublaslt.")))
        expected.update(blas_calls=blas, kernel_launches=commands - copies - blas)
    else:
        # Each recorded command uses one memory barrier. Host transfers
        # additionally record a barrier at the end of the copy.
        host = sum(row["count"] for row in rows if row["name"] in ("upload", "download"))
        expected.update(dispatches=commands - copies, barriers=commands + host)
    for key, n in expected.items():
        if counts.get(key, 0) != n:
            raise ValueError(f"Inconsistent {key}: expected {n}, found {counts.get(key)}")


def aggregate(rows, selected, by, percent):
    totals = {}
    total_ms = 0.0
    for row in rows:
        if row["image"] not in selected:
            continue
        total_ms += row["ms"]
        key = tuple(row[field] for field in by)
        entry = totals.setdefault(key, dict(zip(by, key), count=0, ms=0., transfer_bytes=0))
        for column in ("count", "ms", "transfer_bytes"):
            entry[column] += row[column]
    ordered = sorted(totals.values(), key=lambda row: -row["ms"])
    for entry in ordered:
        entry["ms_per_image"] = entry["ms"] / len(selected)
        entry["us_per_call"] = 1000 * entry["ms"] / entry["count"]
        entry["percent"] = entry["ms"] * 100 / total_ms if percent and total_ms else None
    return ordered


def rank(source, profile, skip=0):
    if skip < 0:
        raise ValueError("skip must be nonnegative")
    validate(profile)
    available = sorted({r["image"] for r in profile["gpu"]})
    # Image 0 records initialization, or a standalone operator run if there
    # are no generation markers at all.
    selected = (available if available == [0] else [i for i in available if i])[skip:]
    if not selected:
        raise ValueError(f"{source} has no images after skipping {skip}")
    result = {"source": str(source), "backend": profile["backend"], "device": profile["device"],
              "selected_images": selected, "all_counts": profile["counts"]}
    images = set(selected)
    for clock in CLOCKS:
        result[clock] = aggregate(profile[clock], images, ("stage", "name", "op"), clock != "host")
    result["gpu_stages"] = aggregate(profile["gpu"], images, ("stage",), True)
    return result


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("profiles", type=Path, nargs="+")
    cli.add_argument("--skip", type=int, default=0, help="initial images excluded in each file")
    cli.add_argument("--out", type=Path, required=True, help="new directory")
    args = cli.parse_args(argv)
    if args.skip < 0:
        cli.error("--skip must be nonnegative")
    summaries = []
    for path in args.profiles:
        raw = path.read_bytes()
        try:
            report = rank(path, json.loads(raw), args.skip)
        except ValueError as exc:
            cli.error(f"{path}: {exc}")
        report["sha256"] = hashlib.sha256(raw).hexdigest()
        summaries.append(report)
        print(f"{path} images={report['selected_images']}")
        for item in report["gpu"][:8]:
            print(f"  {item['ms_per_image']:9.3f} ms/image  {item['stage']} {item['name']} {item['op']}")
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "rankings.json").open("x", encoding="utf-8") as file:
        json.dump(summaries, file, indent=2, allow_nan=False)
        file.write("\n")
    for name, groups in (("rankings.csv", CLOCKS), ("gpu_stages.csv", ("gpu_stages",))):
        rows = [dict(source=r["source"], backend=r["backend"], clock=group,
                     images=len(r["selected_images"]), **row)
                for r in summaries for group in groups for row in r[group]]
        with (args.out / name).open("x", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
