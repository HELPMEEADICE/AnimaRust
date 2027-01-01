"""Run precision_bench.py serially across the Anima resolution/steps/solver matrix."""
import argparse
import csv
from datetime import datetime, timezone
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from precision_bench import ENGINES, SOLVERS, sha256, write

BENCH = HERE / "precision_bench.py"
SUFFIX = ".exe" if os.name == "nt" else ""
SIZES = ("512x512", "768x768", "1024x1024", "832x1216", "1216x832")
STEPS = (12, 20, 28)
SAMPLERS = ("dpmpp-2m", "euler", "euler-a")
CORE = (
    *(("512x512", 12, solver) for solver in SAMPLERS),
    ("768x768", 20, "dpmpp-2m"),
    ("832x1216", 20, "euler-a"),
    ("1216x832", 20, "euler-a"),
    ("1024x1024", 28, "dpmpp-2m"),
)
STAT_FIELDS = ("engine", "phase", "metric", "n", "mean", "median", "p90", "p95", "stddev", "min", "max")
CASE_FIELDS = ("rank", "case", "width", "height", "steps", "solver", "scheduler")
FORWARD = {"--" + name for name in (
    "model", "text-encoder", "vae", "lora", "prompt", "negative", "memory", "serial-cfg",
    "dit-precision", "text-precision", "vae-precision", "attention", "rng", "noise",
    "seed", "cfg", "shift", "cold", "warmup", "hot",
)}


def matrix():
    # Exercise every sampler at the historical baseline, then the other sizes
    # and step counts. Keep the remaining cases in increasing pixel-step order.
    def work(item):
        size, steps, _ = item
        w, h = map(int, size.split("x"))
        return w * h * steps

    rest = (key for key in itertools.product(SIZES, STEPS, SAMPLERS) if key not in CORE)
    for rank, (size, steps, solver) in enumerate((*CORE, *sorted(rest, key=work)), 1):
        w, h = map(int, size.split("x"))
        yield dict(rank=rank, case=f"{size}-{steps}-{solver}", width=w, height=h,
                   steps=steps, solver=solver, scheduler=SOLVERS[solver])


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                epilog="Pass additional precision_bench.py options after --")
    p.add_argument("--forge", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--exe", type=Path, default=Path("target/release/anima-cli" + SUFFIX))
    p.add_argument("--inputs", type=Path, default=Path("target/release/examples/benchmark_inputs" + SUFFIX))
    p.add_argument("--engines", choices=ENGINES, nargs="+")
    p.add_argument("--forge-results", type=Path, help="Reuse Forge sweep root, or one matching run for a single case")
    p.add_argument("--forge-precision", choices=("fp16", "default"), default="fp16")
    p.add_argument("--precision", choices=("auto", "precise", "fast"), default="auto")
    p.add_argument("--sizes", nargs="+", choices=SIZES, default=SIZES)
    p.add_argument("--steps", nargs="+", type=int, choices=STEPS, default=STEPS)
    p.add_argument("--solvers", nargs="+", choices=SAMPLERS, default=SAMPLERS)
    p.add_argument("--core", action="store_true", help="Restrict selection to the first seven cases")
    p.add_argument("--ranks", nargs="+", type=int, choices=[job["rank"] for job in matrix()], metavar="N",
                   help="Select stable 1-based positions from the complete matrix")
    p.add_argument("--smoke", action="store_true", help="Diagnostic only, one cold and one subsequent image")
    p.add_argument("--plan-only", action="store_true", help="Write the selected commands without touching a GPU")
    split = argv.index("--") if "--" in argv else len(argv)
    args = p.parse_args(argv[:split])
    args.extra = argv[split + 1:]
    for token in args.extra:
        if token.startswith("--") and token.partition("=")[0] not in FORWARD:
            p.error(f"Unsupported benchmark override {token!r}")
    args.out, args.forge = args.out.resolve(), args.forge.resolve()
    if args.out.exists() or args.out.is_relative_to(args.forge.parent):
        p.error("Use a fresh result directory outside the Forge installation")
    if args.engines and len(set(args.engines)) != len(args.engines):
        p.error("Duplicate engine")
    if args.forge_results:
        args.forge_results = args.forge_results.resolve()
        if args.out.is_relative_to(args.forge_results) or "forge" in (args.engines or []):
            p.error("Use a separate output directory and only native engines with --forge-results")
    cases = [job for job in matrix()
             if (not args.core or job["rank"] <= len(CORE))
             and (not args.ranks or job["rank"] in args.ranks)
             and f"{job['width']}x{job['height']}" in args.sizes
             and job["steps"] in args.steps and job["solver"] in args.solvers]
    if not cases:
        p.error("No cases match these filters")
    if args.forge_results and (args.forge_results / "report.json").is_file() and len(cases) != 1:
        p.error("A single Forge benchmark can only supply one case")
    if len({(c["width"], c["height"]) for c in cases}) > 1 and any(
            token.partition("=")[0] == "--noise" for token in args.extra):
        p.error("Fixed initial noise requires one width and height")
    return args, cases


def command(args, job):
    cmd = [sys.executable, "-I", "-B", str(BENCH), "--forge", str(args.forge),
           "--out", str(args.out / job["case"]), "--exe", str(args.exe.resolve()),
           "--inputs", str(args.inputs.resolve()), "--precision", args.precision,
           "--forge-precision", args.forge_precision]
    for field in ("width", "height", "steps", "solver"):
        cmd.extend(("--" + field, str(job[field])))
    if args.engines:
        cmd.extend(("--engines", *args.engines))
    if args.forge_results:
        root = args.forge_results
        cmd.extend(("--forge-results", str(root if (root / "report.json").is_file() else root / job["case"])))
    if args.smoke:
        cmd.append("--smoke")
    return cmd + args.extra


def read_report(path, job):
    """Keep statistics even when the underlying benchmark reports a comparison failure."""
    report = json.loads(path.read_bytes())
    cfg = report["config"]
    for field in ("width", "height", "steps", "solver", "scheduler"):
        if cfg[field] != job[field]:
            raise ValueError(f"Unexpected {field} in {path}")
    stats = [{key: row[key] for key in STAT_FIELDS} for row in report["stats"]]
    if not stats:
        raise ValueError("Empty benchmark statistics")
    inputs = report.get("inputs")
    if "forge" in cfg["engines"] and not inputs:
        errors = ["Missing native RNG and sigma comparison"]
    else:
        errors = list(inputs["errors"]) if inputs else []
    for image in report["first_rgb"]:
        errors.extend(f"{image['engine']}-{image['launch']}: {error}" for error in image["errors"])
    return stats, dict(forge_precision=cfg["forge_precision"], precision=cfg["precision"],
                       strict_comparison=report["strict_comparison"], errors=errors)


def event(log, job, status, **extra):
    record = dict(case=job["case"], rank=job["rank"], status=status,
                  utc=datetime.now(timezone.utc).isoformat(), **extra)
    print(json.dumps(record, allow_nan=False), file=log, flush=True)


def run(args, cases):
    plan = [dict(job, argv=command(args, job)) for job in cases]
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "plan.json", dict(cwd=str(Path.cwd()), python=sys.version, smoke=args.smoke,
          plan_only=args.plan_only, benchmark_sha256=sha256(BENCH), cases=plan))
    failures = 0
    with ((args.out / "status.jsonl").open("x", encoding="utf-8") as log,
          (args.out / "summary.csv").open("x", encoding="utf-8", newline="") as csv_file):
        writer = csv.DictWriter(csv_file, fieldnames=(*CASE_FIELDS, "status", "smoke",
            "forge_precision", "precision", "strict_comparison", *STAT_FIELDS), lineterminator="\n")
        writer.writeheader()
        for job in plan:
            event(log, job, "planned")
        if args.plan_only:
            print(f"Planned {len(plan)} cases in {args.out}")
            return 0
        for job in plan:
            key = job["case"]
            print(f"[{job['rank']}] {key}", flush=True)
            start = time.monotonic()
            event(log, job, "running")
            code, stats, info, errors = None, [], {}, []
            try:
                with (args.out / f"{key}.log").open("xb") as output:
                    code = subprocess.run(job["argv"], stdout=output, stderr=subprocess.STDOUT).returncode
                stats, info = read_report(args.out / key / "report.json", job)
                errors = info.pop("errors")
            except KeyboardInterrupt:
                event(log, job, "interrupted", elapsed_s=time.monotonic() - start)
                return 130
            except (OSError, ValueError, TypeError, KeyError) as error:
                errors.append(str(error))
            if code != 0:
                errors.append(f"Benchmark exit {code}, see {key}.log")
            status = "failed" if errors else "smoke" if args.smoke else "measured"
            failures += bool(errors)
            for row in stats or [{}]:
                writer.writerow({**{k: job[k] for k in CASE_FIELDS}, "status": status,
                                 "smoke": args.smoke, **info, **row})
            csv_file.flush()
            event(log, job, status, returncode=code, errors=errors, elapsed_s=time.monotonic() - start)
            print(status, *errors, flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(run(*parse(sys.argv[1:])))
