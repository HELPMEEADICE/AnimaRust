"""Offline comparison of 768/1024-square A69 and A71 ANIMA_PROFILE captures.

Pass one directory per size to --baseline and, optionally, --candidate.
Image 1 is a first request and image 2 a single cache-hit repeat. Neither
is a ten-sample hot benchmark. No captured command is ever executed.
"""

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PureWindowsPath
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import precision_bench as bench
import profile_report as profiler
from check_sage_shapes import exact, read, unique
from sage_lt_pair import image as read_image


ARCHIVE = HERE.parent / "docs/benchmark/sage-requests-a68s.csv"
ARCHIVE_SHA = "a11123f26d2a5535c6a9d257f3ebed9c73006ba2869a27ae4ddceafab3937f0a"
# Fingerprints cover all three A69 per-image command inventories, including
# shape, count and transfer size. No timing or rank enters the fingerprint.
INVENTORIES = {
    768: "aabe4362094689783b172eedc0889a5e56c23c3eac58792f4f143f984e49744f",
    1024: "8f809678782c149c85f5956102497af88bbcb654d249a66cccf1475f2c68cd87",
}
PHASES = ("initialization", "first", "repeat")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def references():
    # The first cold sample and the first warmup correspond to seeds 1234
    # and 1235. The two timed A68s workers agreed on the raw RGB bytes.
    data = ARCHIVE.read_bytes().replace(b"\r\n", b"\n")
    exact("A68s archive SHA-256", digest(data), ARCHIVE_SHA)
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
    result = {}
    for size in INVENTORIES:
        for image, phase in enumerate(("cold", "warmup"), 1):
            matches = [r for r in rows if r["width"] == r["height"] == str(size)
                       and r["metric"] == "rgb_sha256" and r["phase"] == phase]
            exact("A68s RGB pair", sorted(r["engine"] for r in matches), ["cuda", "forge"])
            exact("A68s RGB agreement", matches[0]["sample_01"], matches[1]["sample_01"])
            result[size, image] = matches[0]["sample_01"]
    return result


def config(root):
    argv, _ = read(root / "argv.json")
    if not isinstance(argv, list) or not argv or not all(isinstance(s, str) for s in argv):
        raise ValueError("Expected a native benchmark argument list")
    flags = dict(zip(argv[1::2], argv[2::2], strict=True))
    size = int(flags["--width"])
    if size not in INVENTORIES:
        raise ValueError("Expected 768 or 1024 pixels")
    files = [flags["--" + key] for key in ("model", "text-encoder", "vae")]
    models = PureWindowsPath(files[0]).parents[1]
    if models.name != "models" or any(PureWindowsPath(f) != models / rel
                                      for f, rel in zip(files, bench.FILES, strict=True)):
        raise ValueError("Expected the standard model, Qwen3 and Wan VAE in a shared models directory")
    c = dict(exe="", files=files, solver="dpmpp-2m", scheduler="normal", prompt=bench.PROMPT,
             negative=bench.NEGATIVE, seed=1234, cfg=4., shift=1., width=size, height=size, steps=12,
             precision="auto", memory="high", attention="auto", dit_precision=None, text_precision=None,
             vae_precision=None, rng="CPU", serial_cfg=False, noise=None, lora=[], paired_requests=True)
    # Accept the original mixture of path separators and a relocated archive.
    # The recorded PNG and raw directory must still belong to this capture.
    output = PureWindowsPath(flags["--output"])
    if (output.parent.name != root.name or output.name != "first.png"
            or PureWindowsPath(flags["--benchmark-rgb-dir"]) != output.parent / "rgb"):
        raise ValueError("Recorded output paths do not identify this capture")
    expected = bench.native_command(c, "cuda", 2, root)[1:]
    for key in ("--output", "--benchmark-rgb-dir"):
        expected[expected.index(key) + 1] = flags[key]
    exact("seeded two-image benchmark command", argv, expected)
    return c


def inventory(profile):
    signature = sorted((clock, row["image"], row["stage"], row["name"], row["op"],
                        row["count"], row["transfer_bytes"])
                       for clock in profiler.CLOCKS for row in profile[clock])
    return digest(json.dumps(signature, separators=(",", ":")).encode())


def check_events(profile, size):
    profiler.validate(profile)
    exact("CUDA profile", [profile["version"], profile["backend"]], [1, "cuda"])
    exact("CUDA counter names", sorted(profile["counts"]), ["blas_calls", "copies", "kernel_launches"])
    for clock in profiler.CLOCKS:
        rows = profile[clock]
        exact(f"{clock} image indices", sorted({r["image"] for r in rows}),
              [0, 1, 2] if clock == "stage_wall" else [1, 2])
        keys = {(r["image"], r["stage"], r["name"], r["op"]) for r in rows}
        if len(keys) != len(rows):
            raise ValueError(f"Duplicate {clock} measurement")
    enqueues = Counter()
    for row in profile["gpu"]:
        kind = ("copy" if row["transfer_bytes"] else
                "blas.enqueue" if row["name"].startswith("cublas") else "kernel.enqueue")
        enqueues[row["image"], row["stage"], kind] += row["count"]
    host = {(r["image"], r["stage"], r["name"]): r["count"] for r in profile["host"]
            if r["name"] in ("copy", "blas.enqueue", "kernel.enqueue")}
    if enqueues != host:
        raise ValueError("Host enqueues do not match the CUDA events by image and stage")
    exact("A69 call inventory for this resolution", inventory(profile), INVENTORIES[size])


def capture(root, anchors):
    c = config(root)
    size = c["width"]
    profile, _ = read(root / "events.json")
    check_events(profile, size)
    jobs = [json.loads(line, object_pairs_hook=unique)
            for line in (root / "stdout.jsonl").read_text("utf-8").splitlines()]
    exact("CLI image count", len(jobs), 2)
    plan = jobs[0]["precision"]
    prefix = profile["device"] + " precision: "
    lines = (root / "diagnostics.log").read_text("utf-8").splitlines()
    actual = [json.loads(line[len(prefix):], object_pairs_hook=unique) for line in lines if line.startswith(prefix)]
    exact("diagnostic precision plan", actual, [plan])
    png = bench.image_name("cuda", 0, 2)
    exact("PNG inventory", sorted(p.name for p in root.glob("*.png")), [png])
    exact("RGB inventory", sorted(p.name for p in (root / "rgb").iterdir()), ["0.rgb", "1.rgb"])
    rgb = []
    for i, job in enumerate(jobs):
        expected = dict(backend="cuda", device_name=profile["device"], memory="High", seed=c["seed"] + i,
                        cfg_batch=2, condition_cache_hits=2 if i else 0, loras=[], merge_lora=False,
                        merged_matrices=0, started_unix_ns=jobs[0]["started_unix_ns"], precision=plan)
        exact(f"request metadata index {i}", {k: job[k] for k in expected}, expected)
        if (job["png_s"] is None) != bool(i) or not 0 < job["request_rgb_s"] <= job["inference_s"]:
            raise ValueError("Unexpected request clock or PNG")
        for value in [job[k] for k in ("request_rgb_s", "inference_s", "denoise_s", "text_s", "vae_s")] + job["steps_s"]:
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError("Invalid CLI timing")
        pixels, sha = read_image(c, root, i, root / png)
        exact(f"A68s raw RGB SHA-256 index {i}", sha, anchors[size, i + 1])
        rgb.append(pixels.tobytes())
    # There is no UUID in argv.json or events.json. Validate the reported
    # SM89 route without treating the device name as proof of physical identity.
    from sage_matrix import check_cli

    for job in jobs:
        check_cli(job, dict(args=c, gpu=profile["device"]), 28, large=True)
    files = ("events.json", "argv.json", "stdout.jsonl", "diagnostics.log", png, "rgb/0.rgb", "rgb/1.rgb")
    return dict(config=c, profile=profile, jobs=jobs, rgb=rgb,
                hashes={file: bench.sha256(root / file) for file in files})


def compare_pair(base, other):
    exact("input files and sampler configuration", other["config"], base["config"])
    exact("device", other["profile"]["device"], base["profile"]["device"])
    exact("precision and kernel plan", other["jobs"][0]["precision"], base["jobs"][0]["precision"])
    if other["jobs"][0]["started_unix_ns"] == base["jobs"][0]["started_unix_ns"]:
        raise ValueError("Expected independent CLI processes")
    for index, (x, y) in enumerate(zip(base["rgb"], other["rgb"], strict=True)):
        if x != y:
            raise ValueError(f"Different A/B RGB bytes at index {index}")


def measurements(source, image, clock, by):
    rows = profiler.aggregate(source["profile"][clock], {image}, by, clock != "host")
    return {tuple(r[k] for k in by): dict(r, rank=i) for i, r in enumerate(rows, 1)}


def delta(a, b):
    return dict(baseline_ms=a, candidate_ms=b, candidate_minus_baseline_ms=None if b is None else b - a,
                candidate_over_baseline=b / a if a and b is not None else None)


def rows(base, other, image, clock, by):
    x = measurements(base, image, clock, by)
    y = measurements(other, image, clock, by) if other else {}
    size = base["config"]["width"]
    for key, a in x.items():
        b = y[key] if other else {}
        yield dict(width=size, height=size, image=image, phase=PHASES[image], seed=1233 + image if image else None,
                   clock=clock, **dict(zip(by, key)), count=a["count"], transfer_bytes=a["transfer_bytes"],
                   baseline_rank=a["rank"], candidate_rank=b.get("rank"), **delta(a["ms"], b.get("ms")),
                   baseline_percent=a["percent"], candidate_percent=b.get("percent"),
                   baseline_us_per_call=a["us_per_call"], candidate_us_per_call=b.get("us_per_call"))


def image_metrics(source, image):
    job = source["jobs"][image - 1]
    # Host scopes may nest. Deliberately omit any host total.
    result = {k: math.fsum(row["ms"] for row in source["profile"][k] if row["image"] == image)
              for k in ("gpu", "stage_wall")}
    result.update({k: job[k + "_s"] * 1e3 for k in ("request_rgb", "inference", "denoise", "text", "vae")})
    result.update({f"step_{i:02}": t * 1e3 for i, t in enumerate(job["steps_s"], 1)})
    return result


def aggregate(base, other, tables):
    if other:
        compare_pair(base, other)
    size = base["config"]["width"]
    for role, src in (("baseline", base), ("candidate", other)):
        if src:
            c = src["config"]
            plan = src["jobs"][0]["precision"]
            hashes = {Path(name).stem.replace("-", "_") + "_sha256": sha
                      for name, sha in src["hashes"].items() if not name.startswith("rgb/")}
            tables["sources"].append(dict(width=size, height=size, role=role, dit_blocks=plan["dit_blocks"],
                                          dit=plan["dit"], attention=c["attention"], sage=plan["sage"],
                                          solver=c["solver"], scheduler=c["scheduler"], steps=c["steps"],
                                          cfg=c["cfg"], shift=c["shift"], rng=c["rng"], seed=c["seed"],
                                          **src["profile"]["counts"], inventory_sha256=INVENTORIES[size],
                                          first_rgb_sha256=src["hashes"]["rgb/0.rgb"],
                                          repeat_rgb_sha256=src["hashes"]["rgb/1.rgb"], **hashes))
    for image in range(3):
        for clock in profiler.CLOCKS:
            tables["events"].extend(rows(base, other, image, clock, ("stage", "name", "op")))
        tables["gpu_stages"].extend(rows(base, other, image, "gpu", ("stage",)))
        if image:
            y = image_metrics(other, image) if other else {}
            for key, value in image_metrics(base, image).items():
                tables["images"].append(dict(width=size, height=size, image=image, phase=PHASES[image],
                                             seed=1233 + image, metric=key, **delta(value, y.get(key))))


def load_group(paths, anchors):
    entries = {}
    for root in paths:
        item = capture(root, anchors)
        size = item["config"]["width"]
        if size in entries:
            raise ValueError(f"Duplicate capture for {size}")
        entries[size] = item
    return entries


def run(baseline, candidate, out):
    roots = [p.resolve(strict=True) for p in (*baseline, *candidate)]
    out = out.resolve()
    if not baseline or len(roots) != len(set(roots)):
        raise ValueError("Expected distinct captures including a baseline")
    if out.exists() or any(out.is_relative_to(p) for p in roots):
        raise ValueError("Use a fresh output directory outside the captures")
    anchors = references()
    before = load_group(roots[:len(baseline)], anchors)
    after = load_group(roots[len(baseline):], anchors)
    if candidate and before.keys() != after.keys():
        raise ValueError("Baseline and candidate resolutions do not match")
    tables = dict(events=[], gpu_stages=[], images=[], sources=[])
    for size, item in sorted(before.items()):
        model = Path(item["config"]["files"][0])
        if model.is_absolute() and out.is_relative_to(model.resolve().parents[3]):
            raise ValueError("Keep outputs outside Forge")
        aggregate(item, after.get(size), tables)
    # Never publish a ranking for an incomplete or mismatched pair.
    out.mkdir(parents=True, exist_ok=False)
    for name, data in tables.items():
        with (out / (name + ".csv")).open("x", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    report = dict(sizes=sorted(before), comparison=bool(candidate), strict_comparison=False,
                  checked_against_a68s=True, a68s_csv_sha256=ARCHIVE_SHA,
                  rgb_exact=True if candidate else None, rows={name: len(data) for name, data in tables.items()},
                  caveats=[
                      "One first request (1234), then one repeat (1235). No hot-run distribution.",
                      "Events are per-image sums, not individual samples. Ranks and shares are local to each clock.",
                      "Host scopes may nest. Never add event, stage wall, host or request times together.",
                      "CUDA events include stream gaps. The profiler itself adds collection and submission overhead.",
                      "Arguments record model paths, not model hashes. No executable hash, driver or GPU UUID available.",
                      "RGB and kernel plans are checked. The profile contains no intermediate tensors or RNG dump."])
    bench.write(out / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate", type=Path, nargs="+", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = run(args.baseline, args.candidate, args.out)
    except (ValueError, KeyError, IndexError, TypeError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
