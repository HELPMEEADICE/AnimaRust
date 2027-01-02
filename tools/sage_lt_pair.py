"""Serial CUDA comparison for SM89, with tile 19 or unchanged cuBLASLt plans.

Run with the Forge interpreter -I -B. The Forge capture is authenticated on
CPU. Only the native CLIs generate images, each from its own seeded RNG.
--audit-existing OLD --out NEW is strictly offline. It never launches a
worker or management tool and writes only under the fresh NEW directory.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import precision_bench as bench
import sage_matrix as sage
from check_sage_shapes import exact, read, unique
from trace_sage_vae import verify_source


ROLES = ("baseline", "candidate")
COMPACT = "retain aligned BF16 source matrices, widen on GPU before FP32 text GEMM"
BASE = "TN, first heuristic, 32 MiB shared on the same stream, beta=0 full overwrite"
PLANS = dict(baseline=BASE, candidate=BASE + ", 8192x2048x8192 uses ID 21 tile 19 split 1")
TIMES = ("request_rgb_s", "inference_s", "text_s", "denoise_s", "vae_s", "it_s", "image_s",
         "live_mib", "peak_mib")
COLD = ("gpu_init_s", "model_open_s", "precision_init_s", "load_s", "png_s")


def configure(args, *, archived=None):
    ref, out = args.reference, args.out
    forge = Path(read(ref / "manifest.json")[0]["args"]["forge"]).resolve(strict=True)
    if ((archived is None and out.exists()) or out.is_relative_to(ref)
            or out.is_relative_to(forge.parent)):
        raise ValueError("Use a fresh output outside the source capture and Forge")
    executables = {role: str(getattr(args, role)) for role in ROLES}
    hashes = {k: bench.sha256(Path(v)) for k, v in executables.items()}
    if hashes["baseline"] == hashes["candidate"]:
        raise ValueError("Expected two distinct executables")
    meta, source = verify_source(ref, forge, large=True)
    size = tuple(getattr(args, "resolution", None) or (1024, 1024))
    if size not in sage.LARGE_RESOLUTIONS or (size != (1024, 1024) and not args.same_plan):
        raise ValueError("Additional large Sage sizes require identical Lt plans")
    exact(f"{size[0]}x{size[1]} source", source["resolution"], list(size))
    a = meta["args"]
    exact("Forge request geometry", [a["width"], a["height"]], list(size))
    gpu = bench.gpu_sample(capability=True) if archived is None else archived["gpu"]
    exact("SM89 device", [gpu["name"], gpu["compute_cap"]], [meta["gpu"], "8.9"])
    c = dict(reference=str(ref), source=source, forge=str(forge), out=str(out),
             gpu=gpu, exe=executables, exe_sha256=hashes,
             engines=list(reversed(ROLES)) if args.candidate_first else list(ROLES),
             cold=3, warmup=3, hot=10, files=meta["models"], attention="sage", memory="high",
             precision="auto", dit_precision=None, text_precision=None, vae_precision=None,
             rng="CPU", noise=None, lora=[], serial_cfg=False, solver=a["sampler"], paired_requests=True,
             gemm_plans=dict.fromkeys(ROLES, BASE) if args.same_plan else PLANS,
             **{k: a[k] for k in ("scheduler", "prompt", "negative", "seed",
                                                   "width", "height", "steps", "cfg", "shift")})
    if getattr(args, "compact_text", False):
        if not args.same_plan:
            raise ValueError("Compact storage requires identical cuBLASLt plans")
        c["text_weight_cache"] = dict(baseline=None, candidate=COMPACT)
    if archived is None:
        c.update(driver_argv=list(sys.orig_argv), python=sys.version, system=platform.platform())
    else:
        c.update({k: archived[k] for k in ("driver_argv", "python", "system")})
        exact("archived run settings, independent Forge inputs and executable hashes", archived, c)
    return c, meta


def command(c, role, count, folder):
    return bench.native_command(dict(c, exe=c["exe"][role]), "cuda", count, folder)


def read_process(c, folder, role, launch, count, previous_end, cwd):
    proc, _ = read(folder / "process.json")
    cmd, _ = read(folder / "launch.json")
    exact("worker command", cmd["argv"], command(c, role, count, folder))
    exact("working directory", cmd["cwd"], str(cwd))
    exact("process-local CUDA cache", cmd["env"]["CUDA_CACHE_PATH"], str(folder / "cuda-cache"))
    exact("visible GPU", cmd["env"]["CUDA_VISIBLE_DEVICES"], c["gpu"]["uuid"])
    if (proc["warnings"] or proc["returncode"] or proc["started_ns"] < previous_end
            or not math.isfinite(proc["process_s"]) or proc["process_s"] <= 0):
        raise ValueError("Worker failed, overlapped or reported unreliable telemetry")
    with (folder / "gpu.csv").open(encoding="utf-8") as f:
        samples = list(csv.DictReader(f))
    if not samples or any(row[k] != c["gpu"][k] for row in samples for k in ("driver_version", "uuid", "name")):
        raise ValueError("Missing GPU samples or a change of GPU/driver")
    with (folder / "host.csv").open(encoding="utf-8") as f:
        host = list(csv.DictReader(f))
    if not host or not proc["peak_process_rss_mib"]:
        raise ValueError("Missing host RSS samples")
    rss = max(int(row["peak_rss"]) for row in host) / bench.MIB
    system = max(int(row["system_used"]) for row in host) / bench.MIB
    device = max((float(row["memory.used"]) for row in samples if row["memory.used"].isdecimal()), default=None)
    exact("recorded peaks", [proc["peak_process_rss_mib"], proc["peak_system_used_mib"],
                             proc["peak_gpu_device_mib"]], [rss, system, device])
    elapsed = [float(row["elapsed_s"]) for row in host]
    if not (0 <= elapsed[0] <= elapsed[-1] <= proc["process_s"]) or any(
            not a < b for a, b in zip(elapsed, elapsed[1:])):
        raise ValueError("Host samples out of process order")
    for key in ("temperature.gpu", "clocks.sm", "utilization.gpu", "power.draw"):
        values = [float(s[key]) for s in samples if s[key] not in ("N/A", "[N/A]", "[Not Supported]")]
        if values:
            proc[key + "_min"], proc[key + "_max"] = min(values), max(values)
    proc.update(engine=role, launch=launch, count=count, gpu_samples=len(samples), host_samples=len(host),
                phase="single_process" if count == 1 else "series_process", command=cmd)
    return proc


def validate_job(job, meta, expected_plan, seed, index, text_policy=None):
    sage.check_cli(job, meta, 28, large=True)
    exact("seed", job["seed"], seed)
    exact("condition cache hits", job["condition_cache_hits"], 2 if index else 0)
    exact("cuBLASLt plan", job["precision"]["gemm_plan"], expected_plan)
    policy = job["precision"].get("text_weight_cache")
    exact("text weight cache", policy, text_policy)
    if policy is None and "text_weight_cache" in job["precision"]:
        raise ValueError("Unexpected null text weight cache")
    exact("no adapters", [job["loras"], job["merge_lora"], job["merged_matrices"]], [[], False, 0])
    if (job["png_s"] is None) != bool(index) or not 0 < job["request_rgb_s"] <= job["inference_s"]:
        raise ValueError("Unexpected PNG or prepared request timing")
    for k in TIMES + (() if index else COLD):
        if type(job[k]) not in (int, float) or not math.isfinite(job[k]) or job[k] < 0:
            raise ValueError(f"Invalid {k}")
    # Check every remaining non-measurement field across both binaries and
    # every process. Permitted plan differences were verified above.
    info = {k: v for k, v in job.items() if not k.endswith(("_s", "_mib"))
            and k not in ("seed", "started_unix_ns", "condition_cache_hits")}
    info["precision"] = {k: v for k, v in job["precision"].items()
                         if k not in ("gemm_plan", "text_weight_cache")}
    return info


def image(c, folder, index, png):
    raw = (folder / "rgb" / f"{index}.rgb").read_bytes()
    x = np.frombuffer(raw, "u1").reshape(c["height"], c["width"], 3)
    if x.min() == x.max():
        raise ValueError("Constant RGB output")
    digest = hashlib.sha256(raw).hexdigest()
    if index == 0:
        with Image.open(png) as saved:
            if (saved.format != "PNG" or saved.size != (c["width"], c["height"])
                    or saved.convert("RGB").tobytes() != raw):
                raise ValueError("First PNG differs from raw RGB")
    return x, digest


def audit(c, meta, out, errors, *, archived_cwd=None):
    samples, steps, processes, pairs = [], [], [], {}
    previous_end, identity = 0, None
    for role, launch, count in bench.runs(c):
        folder = out / f"{role}-{launch}"
        png = folder / bench.image_name("cuda", 0, count)
        proc, jobs = None, []
        try:
            proc = read_process(c, folder, role, launch, count, previous_end, archived_cwd or Path.cwd())
            processes.append(proc)
            previous_end = proc["started_ns"] + round(proc["process_s"] * 1e9)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            errors.append(f"{folder.name}: {exc}")
        try:
            lines = (folder / "stdout.log").read_text("utf-8").splitlines()
            jobs = [json.loads(line, object_pairs_hook=unique) for line in lines]
            if archived_cwd is None:
                bench.write(folder / "results.json", jobs)
            elif (folder / "results.json").exists():
                exact("archived results vs stdout", read(folder / "results.json")[0], jobs)
            exact("worker image count", len(jobs), count)
            exact("PNG inventory", sorted(p.name for p in folder.glob("*.png")), [png.name])
            if archived_cwd is not None:
                stderr = (folder / "stderr.log").read_text("utf-8").splitlines()
                prefix = meta["gpu"] + " precision: "
                reports = [json.loads(line[len(prefix):], object_pairs_hook=unique)
                           for line in stderr if line.startswith(prefix)]
                exact("archived stderr precision", reports, [jobs[0]["precision"]])
            exact("RGB inventory", sorted(p.name for p in (folder / "rgb").iterdir()),
                  sorted(f"{i}.rgb" for i in range(count)))
        except (ValueError, OSError, KeyError, TypeError) as exc:
            errors.append(f"{folder.name}: {exc}")
        for i in range(count):
            key = dict(launch=launch, index=i, seed=c["seed"] + i,
                       phase="cold" if not i else "warmup" if i <= c["warmup"] else "hot")
            pair = pairs.setdefault((launch, i), dict(key, errors=[]))
            try:
                job = jobs[i]
                info = validate_job(job, meta, c["gemm_plans"][role], key["seed"], i,
                                    c.get("text_weight_cache", {}).get(role))
                if identity is None:
                    identity = info
                exact("non-timing CLI metadata", info, identity)
                row = dict(key, engine=role, condition_cache_hits=job["condition_cache_hits"],
                           **{k: job[k] for k in TIMES}, **{k: None if i else job[k] for k in COLD})
                row["startup_s"] = ((job["started_unix_ns"] - proc["started_ns"]) * 1e-9
                                    if not i and proc else None)
                row["first_png_wall_s"] = ((png.stat().st_mtime_ns - proc["started_ns"]) * 1e-9
                                           if not i and proc else None)
                samples.append(row)
                steps.extend(dict(key, engine=role, step=n, seconds=s) for n, s in enumerate(job["steps_s"], 1))
                for k in ("request_rgb_s", "inference_s", "denoise_s", "vae_s"):
                    pair[role + "_" + k] = row[k]
            except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
                pair["errors"].append(f"{role} record: {exc}")
            try:
                _, digest = image(c, folder, i, png)
                pair[role + "_rgb_sha256"] = digest
                if i == 0 and digest != c["source"]["rgb_sha256"]:
                    pair["errors"].append(f"{role} first RGB differs from Forge")
            except (ValueError, OSError) as exc:
                pair["errors"].append(f"{role} RGB: {exc}")
    for (launch, i), pair in pairs.items():
        try:
            a, b = [np.fromfile(out / f"{r}-{launch}/rgb/{i}.rgb", dtype="u1")
                    .reshape(c["height"], c["width"], 3) for r in ROLES]
            diff = np.abs(a.astype("i2") - b)
            pair.update(different_bytes=int(np.count_nonzero(diff)), max_abs=int(diff.max()),
                        mean_abs=float(diff.mean()), rgb_exact=not diff.any())
            if not pair["rgb_exact"]:
                pair["errors"].append("RGB bytes differ")
        except (OSError, ValueError) as exc:
            pair.update(rgb_exact=False)
            pair["errors"].append(f"RGB pair unavailable: {exc}")
        if pair["errors"]:
            errors.append(f"Launch {launch}, index {i}: " + " | ".join(pair["errors"]))
    return processes, samples, steps, list(pairs.values()), identity


def deltas(summary, pairs):
    stats = {(r["engine"], r["phase"], r["metric"]): r for r in summary}
    for phase in ("cold", "warmup", "hot"):
        for metric in ("request_rgb_s", "inference_s", "denoise_s", "vae_s"):
            x, y = (stats[role, phase, metric]["median"] for role in ROLES)
            differences = [p["candidate_" + metric] - p["baseline_" + metric]
                           for p in pairs if p["phase"] == phase]
            yield dict(phase=phase, metric=metric, n=len(differences), baseline_median=x, candidate_median=y,
                       candidate_over_baseline=y / x if x else None, median_delta_s=y - x,
                       paired_median_delta_s=statistics.median(differences),
                       candidate_faster=sum(v < 0 for v in differences))


def run(args):
    if getattr(args, "audit_existing", None) is not None:
        return audit_existing(args.audit_existing, args.out)
    c, meta = configure(args)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    bench.write(out / "config.json", c)
    errors = []
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=c["gpu"]["uuid"], CUDA_CACHE_DISABLE="0")
    for role, launch, count in bench.runs(c):
        folder = out / f"{role}-{launch}"
        folder.mkdir()
        print(folder.name, count, "images", flush=True)
        if bench.sha256(Path(c["exe"][role])) != c["exe_sha256"][role]:
            errors.append(f"{folder.name}: binary changed before launch")
            continue
        try:
            bench.monitor(folder, command(c, role, count, folder), env=env, check=False)
        except (ValueError, RuntimeError, OSError) as exc:
            errors.append(f"{folder.name}: {exc}")
    processes, samples, steps, pairs, identity = audit(c, meta, out, errors)
    try:
        exact("driver configuration", read(out / "config.json")[0], c)
        for role in ROLES:
            exact(f"{role} binary hash", bench.sha256(Path(c["exe"][role])), c["exe_sha256"][role])
        _, source = verify_source(args.reference, Path(c["forge"]), large=True)
        exact("independent Forge capture and models", source, c["source"])
    except (ValueError, OSError, KeyError, TypeError) as exc:
        errors.append(str(exc))
    return save_report(out, c, errors, processes, samples, steps, pairs, identity)


def source_hashes(root):
    # CUDA's internal cache isn't a benchmark input or a measurement.
    return {p.relative_to(root).as_posix(): bench.sha256(p) for p in root.rglob("*")
            if "cuda-cache" not in p.parts and p.is_file()}


def audit_existing(root, out):
    """Reconstruct commands from the original invocation, never execute them."""
    if out.exists() or out.is_relative_to(root):
        raise ValueError("Use a fresh output outside the original run")
    hashes = source_hashes(root)
    c, _ = read(root / "config.json")
    cwd = Path(read(root / "baseline-1/launch.json")[0]["cwd"])
    argv = c["driver_argv"]
    scripts = [i for i, arg in enumerate(argv) if Path(arg).name == "sage_lt_pair.py"]
    if not cwd.is_absolute() or len(scripts) != 1:
        raise ValueError("Expected original working directory and sage_lt_pair.py invocation")
    recorded = parse_args(argv[scripts[0] + 1:], cwd=cwd)
    if recorded.audit_existing is not None or recorded.out != root:
        raise ValueError("Expected the unmodified original run in its recorded location")
    if out.is_relative_to(recorded.reference) or out.is_relative_to(Path(c["forge"]).parent):
        raise ValueError("Use a fresh output outside the source capture and Forge")
    _, meta = configure(recorded, archived=c)
    exact("process directories", sorted(p.name for p in root.iterdir() if p.is_dir()),
          sorted(f"{role}-{launch}" for role, launch, _ in bench.runs(c)))
    info = dict(root=str(root), argv=list(sys.orig_argv), source_sha256=hashes)
    errors = []
    data = audit(c, meta, root, errors, archived_cwd=cwd)
    if "report.json" in hashes:
        old, _ = read(root / "report.json")
        info.update(previous_eligible=old["eligible"], previous_errors=old["errors"])
        try:
            exact("previous report configuration", old["config"], c)
            exact("previous process records", old["processes"], data[0])
        except ValueError as exc:
            errors.append(str(exc))
    exact("stable archived files", source_hashes(root), hashes)
    out.mkdir(parents=True, exist_ok=False)
    bench.write(out / "config.json", c)
    return save_report(out, c, errors, *data, audit_info=info)


def save_report(out, c, errors, processes, samples, steps, pairs, identity, *, audit_info=None):
    for name, rows in (("images", samples), ("steps", steps), ("pairs", pairs)):
        if rows:
            keys = dict.fromkeys(k for row in rows for k in row)
            bench.table(out / (name + ".csv"), [dict(keys, **row) for row in rows])
    report = dict(config=c, processes=processes, images=samples, pairs=pairs, metadata=identity,
                  eligible=not errors, errors=errors, strict_comparison=False,
                  scope="Two native CUDA CLIs. Primary metric is prepared request through host RGB return.",
                  caveats=["PNG, RGB writes and post-run checks are outside request_rgb_s. Step clocks are wall time.",
                           "Forge authenticates seed 1234 only. Other seeds compare native outputs to each other.",
                           "GEMM plans are CLI reports, not counter measurements. Full layer validation is separate.",
                           "One hot series per binary. Sequential runs can differ in clocks, temperature and OS cache."])
    if audit_info is not None:
        report["audit_existing"] = audit_info
    if not errors:
        stats = bench.summary(samples) + bench.summary(processes)
        report.update(stats=stats, deltas=list(deltas(stats, pairs)))
        bench.table(out / "summary.csv", stats)
        bench.table(out / "deltas.csv", report["deltas"])
    bench.write(out / "report.json", report)
    print(json.dumps(errors or [r for r in report["deltas"] if r["phase"] == "hot"], indent=2))
    return int(bool(errors))


def parse_args(argv=None, *, cwd=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in (*ROLES, "reference"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit-existing", type=Path, help="Read-only CPU re-audit of a previous run in place")
    parser.add_argument("--candidate-first", action="store_true", help="Reverse the initial order for a second run")
    parser.add_argument("--same-plan", action="store_true",
                        help="Require the baseline cuBLASLt plan in both binaries for non-GEMM experiments")
    parser.add_argument("--resolution", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"),
                        help="Exact large reference geometry. Defaults to 1024 1024.")
    parser.add_argument("--compact-text", action="store_true",
                        help="Require only the candidate to retain BF16 text matrices")
    args = parser.parse_args(argv)
    if args.compact_text and not args.same_plan:
        parser.error("--compact-text requires --same-plan")
    live = (args.baseline, args.candidate, args.reference)
    if args.audit_existing is None and not all(live):
        parser.error("A live run requires --baseline, --candidate and --reference")
    if args.audit_existing is not None and (any(live) or args.candidate_first or args.same_plan or args.resolution):
        parser.error("--audit-existing accepts only --out and reads the original settings")
    cwd = cwd or Path.cwd()
    for key in (*ROLES, "reference", "out", "audit_existing"):
        if getattr(args, key) is not None:
            setattr(args, key, (cwd / getattr(args, key)).resolve(strict=key != "out"))
    return args


if __name__ == "__main__":
    sys.exit(run(parse_args()))
