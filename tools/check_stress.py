"""Verify distinct decoded PNGs, seed progression and memory samples."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
from PIL import Image


def summarize(path, count):
    jobs = [json.loads(line) for line in (path / "results.jsonl").read_text("utf-8-sig").splitlines()]
    images = sorted(path.glob("*.png"))
    if len(images) != count or [j["seed"] for j in jobs] != list(range(1234, 1234 + count)):
        raise ValueError("Wrong image count or seed sequence")
    checksums = set()
    for file in images:
        with Image.open(file) as img:
            if img.size != (256, 256) or img.mode != "RGB":
                raise ValueError(f"Unexpected output format at {file}")
            checksums.add(hashlib.sha256(img.tobytes()).digest())
    if len(checksums) != len(jobs):
        raise ValueError("Repeated image pixels")
    with (path / "memory.csv").open(encoding="utf-8-sig") as source:
        samples = list(csv.DictReader(source))
    print(path, len(checksums), "distinct RGB images")
    print("live min / max / peak", min(j["live_mib"] for j in jobs),
          max(j["live_mib"] for j in jobs), max(j["peak_mib"] for j in jobs))
    for key in ("rss", "private_bytes"):
        for start in (10, count - 10):
            bucket = [int(row[key]) / 2**20 for row in samples if start <= int(row["files"]) < start + 10]
            print(key, start, len(bucket), "samples", statistics.median(bucket), "MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="+")
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    for folder in args.path:
        summarize(folder, args.count)
