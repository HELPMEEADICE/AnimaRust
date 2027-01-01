"""Read-only RGB audit of a precision_bench directory. Never execute the recorded programs."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare import check, metrics
import precision_bench as bench

LIMITS = HERE / "fp16-flow.json"
METRICS = ("max_abs", "mean_abs", "rmse", "relative_rmse", "cosine", "psnr_db", "ssim")


def load(path):
    return json.loads(path.read_bytes())


def one(rows, **keys):
    matches = [row for row in rows if all(row[k] == v for k, v in keys.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one record for {keys}, found {len(matches)}")
    return matches[0]


def records(root, report, engine, launch, count):
    cfg = report["config"]
    reuse = engine == "forge" and cfg["forge_results"]
    directory = Path(reuse) if reuse else root
    folder = directory / f"{engine}-{launch}"
    worker = load(folder / "results.json")
    cmd = load(folder / "launch.json")["argv"]
    proc = one(report["processes"], engine=engine, launch=launch)
    if proc["returncode"]:
        raise ValueError(f"Worker exit {proc['returncode']}")
    if engine == "forge":
        if reuse:
            previous = load(directory / "config.json")
            for key in ("files", "lora", "prompt", "negative", "rng", "noise", "seed", "width",
                        "height", "cfg", "shift", "solver", "steps", "scheduler", "serial_cfg",
                        "batch_size", "forge_precision", "cold", "warmup", "hot", "save_images"):
                if previous.get(key, False) != cfg.get(key, False):
                    raise ValueError(f"Reused Forge input differs: {key}")
            for path in [*cfg["files"], *(pair[0] for pair in cfg["lora"]), cfg["noise"]]:
                if path and previous["sha256"][path] != cfg["sha256"][path]:
                    raise ValueError(f"Reused file digest differs: {path}")
        if (worker["models"] != cfg["files"] or worker["rng"] != cfg["rng"]
                or worker["profile"] != cfg["forge_precision"]
                or cmd[cmd.index("--solver") + 1] != cfg["solver"]
                or int(cmd[cmd.index("--count") + 1]) != count):
            raise ValueError("Forge settings disagree with the report")
        grid = struct.pack(f"<{cfg['steps'] + 1}f", *worker["sigmas"])
        if report.get("inputs") and hashlib.sha256(grid).hexdigest() != report["inputs"]["sigmas_sha256"]:
            raise ValueError("Forge time grid differs from the native replay")
        jobs = worker["images"]
    else:
        # Match all flags including prompts, seed, model paths, strengths and RNG mode.
        original = Path(cfg["out"]) / folder.name
        if cmd != bench.native_command(cfg, engine, count, original):
            raise ValueError("Native launch arguments disagree with the report")
        jobs = worker
    if len(jobs) != count:
        raise ValueError(f"Expected {count} worker records, found {len(jobs)}")
    return folder, proc, jobs


def inspect_image(data, report, cfg, job, index, count):
    engine, launch, seed = data["engine"], data["launch"], data["seed"]
    errors = data["errors"]
    folder, proc, jobs = job
    raw = jobs[index]
    row = one(report["images"], engine=engine, launch=launch, index=index)
    if (raw["seed"] != seed or row["seed"] != seed or raw["backend"] != engine
            or row["phase"] != data["phase"] or len(raw["steps_s"]) != cfg["steps"]):
        errors.append("Seed, phase, backend or step count mismatch")
    bench.check_cfg(cfg, raw)
    if engine == "forge":
        if report.get("inputs") and raw["noise_sha256"] != report["inputs"]["noise_sha256"][str(seed)]:
            errors.append("Forge draws differ from the native replay")
        if cfg["prompt"] and not raw["infotext"].startswith(cfg["prompt"] + "\n"):
            errors.append("Forge prompt mismatch")
        if cfg["negative"] and f"Negative prompt: {cfg['negative']}\n" not in raw["infotext"]:
            errors.append("Forge negative prompt mismatch")
    elif raw["precision"] != proc["precision"] or raw["precision"]["mode"] != cfg["precision"]:
        errors.append("Native precision changed")
    data["recorded_rgb_sha256"] = raw.get("rgb_sha256", row.get("rgb_sha256"))
    data["recorded_png_sha256"] = row.get("png_sha256")
    if index == 0:
        data["recorded_rgb_sha256"] = proc["first_rgb_sha256"]
    if index and not cfg.get("save_images"):
        # Never fill historical gaps with later files even if their names match.
        data["unavailable"] = "Only first PNG was saved in this run"
        return None
    if cfg.get("save_images") and (not row.get("rgb_sha256") or not row.get("png_sha256")):
        errors.append("Missing original image digest")
    png = folder / bench.image_name(engine, index, count)
    data["png"] = str(png)
    data["png_sha256"] = bench.sha256(png)
    if row.get("png_sha256") and data["png_sha256"] != row["png_sha256"]:
        errors.append("PNG file hash changed")
    with Image.open(png) as image:
        if image.format != "PNG" or image.size != (cfg["width"], cfg["height"]):
            raise ValueError("Not a PNG of the expected size")
        rgb = np.asarray(image.convert("RGB"))
    digest = hashlib.sha256(rgb.tobytes()).hexdigest()
    data["rgb_sha256"] = digest
    if (digest != data["recorded_rgb_sha256"] or digest != row.get("rgb_sha256", digest)
            or (engine == "forge" and raw["rgb_sha256"] != digest)):
        errors.append("RGB sample hash changed")
    return rgb


def audit(root, out):
    report = load(root / "report.json")
    cfg = report["config"]
    engines = cfg["engines"]
    if ("forge" not in engines or len(set(engines)) != len(engines) or len(engines) < 2
            or not set(engines).issubset(bench.ENGINES)):
        raise ValueError("Need Forge and at least one native engine")
    if (out.is_relative_to(root) or out.is_relative_to(Path(cfg["forge"]).resolve().parent)
            or (cfg["forge_results"] and out.is_relative_to(Path(cfg["forge_results"]).resolve()))):
        raise ValueError("Write outside the input and Forge directories")
    out.mkdir(parents=True)
    limits = load(LIMITS)
    issues = []
    if cfg != load(root / "config.json"):
        issues.append("Benchmark config differs from report")
    if cfg["scheduler"] != bench.SOLVERS[cfg["solver"]]:
        issues.append("Unexpected scheduler")
    if not report.get("inputs"):
        issues.append("Native RNG and time grid replay not available")
    else:
        issues.extend(report["inputs"]["errors"])
    expected = len(engines) * (cfg["cold"] + cfg["warmup"] + cfg["hot"])
    if len(report["images"]) != expected or len(report["processes"]) != cfg["cold"] * len(engines):
        issues.append("Unexpected number of images or processes")
    rows, files = [], []
    for launch in range(1, cfg["cold"] + 1):
        count = 1 if launch < cfg["cold"] else 1 + cfg["warmup"] + cfg["hot"]
        jobs = {}
        for engine in engines:
            try:
                jobs[engine] = records(root, report, engine, launch, count)
            except (OSError, ValueError, TypeError, KeyError, IndexError, struct.error) as error:
                jobs[engine] = str(error)
        for i in range(count):
            key = dict(launch=launch, index=i, seed=cfg["seed"] + i,
                       phase="cold" if i == 0 else "warmup" if i <= cfg["warmup"] else "hot")
            images, metadata = {}, {}
            for engine in engines:
                data = dict(key, engine=engine, errors=[], unavailable=None)
                files.append(data)
                metadata[engine] = data
                try:
                    if isinstance(jobs[engine], str):
                        raise ValueError(jobs[engine])
                    images[engine] = inspect_image(data, report, cfg, jobs[engine], i, count)
                except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
                    data["errors"].append(str(error))
                    images[engine] = None
            for engine in engines:
                if engine == "forge":
                    continue
                errors = [*issues, *metadata["forge"]["errors"], *metadata[engine]["errors"]]
                result = {}
                if images["forge"] is not None and images[engine] is not None:
                    result = metrics(images["forge"], images[engine], image=True)
                    errors.extend(check("rgb", result, limits))
                status = "failed" if errors else "passed" if result else "unavailable"
                rows.append(dict(key, engine=engine, status=status, compared=bool(result),
                                 **{k: result.get(k) for k in METRICS}, errors=" | ".join(errors)))
    counts = dict(Counter(row["status"] for row in rows))
    summary = dict(source=str(root), limits_sha256=bench.sha256(LIMITS), limits=limits["rgb"],
                   capture_only=cfg.get("save_images", False), strict_comparison=False,
                   expected_pairs=len(rows), compared=sum(row["compared"] for row in rows),
                   counts=counts, issues=issues, files=files, pairs=rows)
    bench.write(out / "report.json", summary)
    bench.table(out / "metrics.csv", rows)
    print(f"Compared {summary['compared']}/{len(rows)} pairs", counts)
    return 1 if counts.get("failed") else 2 if counts.get("unavailable") else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.exit(audit(args.benchmark.resolve(), args.out.resolve()))
