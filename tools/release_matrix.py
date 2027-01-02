"""Offline, byte-for-byte *additional* release check after the three numerical suites.

Run with -I -B tools/release_matrix.py <matrix parent> --build 69.
The digest covers every result.png and *.bin (including unscored dumps)
and the root metrics.csv for each group, relative to that group. It excludes
machine paths, timestamps and logs. It cannot attest to which executable ran.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import stat
import sys


LIMITS = Path(__file__).with_name("fp16-flow.json")
LIMITS_SHA = "cfad80791d24b260402db8b6abe5428d023c73b5aa5563dd8d1771cac3f329ee"
# Frozen from historical results only. Source: A62 extracted dual
# package, except the four larger Auto cases from A68s. Each tuple is
# (group template, trajectories, scored nodes, latent steps, files, digest).
GROUPS = (
    ("mp-matrix-a{}-zip", 20, 1148, 240, 1369,
     "270f0bef9c7c7b7609e852223e2afd98ddd218355cd6075ac9bd279ec6271576"),
    ("precise-a{}-long", 4, 220, 48, 265,
     "8290fd9d7a44305cc2524034e39cb2e2bf9f219a31840aec499ca7f94ac0d110"),
    ("precise-a{}-standard", 16, 864, 176, 1041,
     "45b3c4d660bf3d6de49d39b08fc76cb9aa531f06ba28582662d0778de02f3107"),
    ("sage-matrix-large-zip{}", 4, 220, 48, 225,
     "cdbb1a0100f62f6f6586a2f578b3581cf8090231f6d3cfc01d4925b4831b7331"),
    ("sage-matrix-zip{}-40", 6, 450, 120, 457,
     "4efa0ba067554a7c6ac4f4c98ee1c93de683c5ebc296cd629485a1aa3918a3f9"),
    ("sage-matrix-zip{}-lora-28", 2, 110, 24, 113,
     "cd5f224d87598b81a4979c4a4fdfeaa84429e93ae9313c540402b09cd4e7cc2c"),
    ("sage-matrix-zip{}-lora-40", 2, 134, 24, 137,
     "a61e7c60ebcb1413d3ec638ee7d9c1bd8562884c2d1903f3930049353d16f504"),
    ("sage-matrix-zip{}", 9, 567, 180, 577,
     "c513ba664896ba356a1cc6830372e6ffa7ff9379908820142146a301f69e631d"),
    ("textmix-zip{}-lock", 2, 110, 24, 133,
     "fdc8348f4174f2daa06ebc90c88231dead2c2797b99818cf12ad3acf705560b4"),
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def local_mode(path):
    # A group or tensor linked to a historical run can match every frozen hash.
    info = path.lstat()
    if (stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f"Link or reparse point in release group: {path}")
    return info.st_mode


def inventory(root, metrics):
    files = {"metrics.csv": [len(metrics), digest(metrics)]}
    # Walk explicitly: glob can suppress scan errors and trace/*.bin misses
    # stale tensors in nested directories. Keep the original relative keys.
    pending = [root]
    while pending:
        for p in pending.pop().iterdir():
            mode = local_mode(p)
            if stat.S_ISDIR(mode):
                pending.append(p)
                continue
            name = p.name.casefold()
            if not (name.endswith(".bin") or name == "result.png"):
                continue
            if not stat.S_ISREG(mode):
                raise ValueError(f"Not a regular file: {p}")
            with p.open("rb") as stream:
                h = hashlib.file_digest(stream, "sha256").hexdigest()
            files[p.relative_to(root).as_posix()] = [p.stat().st_size, h]
    return files


def fingerprint(files):
    return digest(json.dumps(files, sort_keys=True, separators=(",", ":")).encode("ascii"))


def verify_group(root, trajectories, nodes, steps, count, expected):
    metrics = root / "metrics.csv"
    if not stat.S_ISDIR(local_mode(root)) or not stat.S_ISREG(local_mode(metrics)):
        raise ValueError(f"Expected a directory with a regular metrics.csv: {root}")
    raw = metrics.read_bytes()
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
    cases = {(r["case"], r.get("backend"), r.get("sampler")) for r in rows}
    latent = [r for r in rows if r["stage"].startswith("step")]
    files = inventory(root, raw)
    current = fingerprint(files)
    traces = [f for f in files if f.casefold().endswith(".bin")]
    png = len(files) - len(traces) - 1
    checks = {
        "trajectories": len(cases) == png == trajectories,
        "metrics": len(rows) == nodes and all(r["passed"] == "True"
                                            and r.get("stage_passed", "True") == "True" for r in rows),
        "steps": len(latent) == steps and all(float(r["max_abs"]) == 0
                                              and r.get("exact", "True") == "True" for r in latent),
        "files": len(files) == count and current == expected,
    }
    return dict(group=root.name, trajectories=len(cases), nodes=len(rows), steps=len(latent),
                traces=len(traces), png=png, bytes=sum(a[0] for a in files.values()),
                metrics_sha256=digest(raw), inventory_sha256=current, expected=expected,
                failures=[k for k, passed in checks.items() if not passed])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--build", type=int, required=True)
    parser.add_argument("--out", type=Path, help="New JSON file, optional")
    args = parser.parse_args(argv)
    if args.build <= 0 or args.out and args.out.exists():
        parser.error("Expected a positive build number and a fresh output path")
    groups = []
    for template, *spec in GROUPS:
        name = template.format(args.build)
        try:
            group = verify_group(args.root / name, *spec)
        except (OSError, ValueError, KeyError, AttributeError, TypeError, csv.Error) as exc:
            group = dict(group=name, failures=[str(exc)])
        groups.append(group)
        print(name, group["failures"] or "PASS", flush=True)
    limits = digest(LIMITS.read_bytes())
    accepted = limits == LIMITS_SHA and not any(group["failures"] for group in groups)
    totals = {k: sum(group.get(k, 0) for group in groups)
              for k in ("trajectories", "nodes", "steps", "traces", "png", "bytes")}
    report = dict(build=args.build, groups=groups, limits_sha256=limits, accepted=accepted, totals=totals)
    print("PASS" if accepted else "FAIL", limits, totals)
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    return int(not accepted)


if __name__ == "__main__":
    sys.exit(main())
