"""Validate one CUDA CLI against seeded Forge default SM89 BF16 captures.

Use the Forge interpreter with -I -B. --verify-only reads captures on CPU
without starting either executable. --benchmark-config optionally pins the
three model hashes to a precision_bench config from the same installation.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_sage
import check_block_inputs
import check_dit_trace
from check_sage_shapes import exact, read
import forge_bench
import mixed_matrix as matrix
from precision_bench import SOLVERS, check_sage_forge, check_sage_native, sha256, write


def command(exe, folder, meta, attention="sage"):
    if attention not in ("auto", "sage"):
        raise ValueError("Sage validation requires --attention auto or sage")
    check_sage_forge(meta)
    a = meta["args"]
    if ((a["width"], a["height"]) != (512, 512) or a["serial"] is not False or a["lora"]
            or not math.isfinite(a["cfg"]) or a["cfg"] <= 1
            or type(a["steps"]) is not int or not 1 <= a["steps"] <= 1000
            or type(a["seed"]) is not int or not 0 <= a["seed"] < 2**32):
        raise ValueError("Expected 512x512, CPU seed, batched CFG > 1 and no LoRA")
    solver = a["sampler"]
    if solver not in SOLVERS or a["scheduler"] != SOLVERS[solver]:
        raise ValueError("Unsupported sampler/scheduler pair")
    name, scheduler, function = forge_bench.SOLVERS[solver]
    exact("sampler function", meta["sampler_function"], function or "sample_euler")
    expected = (f"Steps: {a['steps']}, Sampler: {name}, Schedule type: {scheduler}, "
                f"CFG scale: {a['cfg']}, Seed: {a['seed']}, Size: 512x512,")
    if expected not in meta["infotext"].splitlines()[-1] or f"RNG: CPU, Shift: {a['shift']}," not in meta["infotext"]:
        raise ValueError("Sampling parameters disagree with Forge infotext")
    argv, batch = matrix.launch(exe, "cuda", folder, meta)
    if batch != 2:
        raise ValueError("Sage requires two CFG branches")
    return [*argv, "--attention", attention, "--device", "0"]


def source_checks(ref, meta):
    results, _ = read(ref / "results.json")
    elapsed = results.pop("process_seconds")
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("Invalid Forge process duration")
    exact("Forge worker results", results, meta)
    env, _ = read(ref / "environment.json")
    check_sage_forge(env)
    exact("Forge environment", {k: meta[k] for k in env}, env)
    exact("default Forge flags", meta["flags"],
          [f for f in forge_bench.FLAGS if not f.startswith(("--fp16-", "--use-"))])
    forge = Path(meta["args"]["forge"]).resolve(strict=True)
    sources = meta["sources"]
    required = {"backend/attention.py", "backend/nn/anima.py", "backend/nn/llm/llama.py",
                "backend/nn/wan_vae.py", "modules_forge/packages/k_diffusion/sampling.py"}
    if not required.issubset(sources):
        raise ValueError("Missing Forge source hashes")
    for key, digest in sources.items():
        path = (forge / key).resolve(strict=True)
        if not path.is_relative_to(forge) or sha256(path) != digest:
            raise ValueError(f"Different Forge source: {key}")
    layers, layer_sha = read(ref / "diag/layers.json")
    latent = ["bfloat16", 2, 16, 1, 64, 64]
    exact("DiT input", layers["dit"]["inputs"], [latent, ["float32", 2]])
    exact("DiT output", layers["dit"]["outputs"], latent)
    exact("context", layers["dit"]["kwargs"]["context"], ["bfloat16", 2, 1, 512, 1024])
    exact("VAE input", layers["vae.decoder"]["inputs"], [["bfloat16", 1, 16, 1, 64, 64]])
    exact("VAE output", layers["vae.decoder"]["outputs"], [["bfloat16", 1, 3, 1, 512, 512]])
    return layer_sha


def model_checks(meta, benchmark, cache):
    paths = meta["models"]
    if benchmark is not None:
        exact("benchmark model paths", paths, benchmark["files"])
    hashes = {}
    for name in paths:
        path = Path(name)
        stat = path.stat()
        key = stat.st_size, stat.st_mtime_ns
        if name not in cache:
            cache[name] = key, sha256(path)
        saved, hashes[name] = cache[name]
        if saved != key or (benchmark is not None and benchmark["sha256"][name] != hashes[name]):
            raise ValueError(f"Changed model file: {name}")
    return hashes


def fingerprints(ref, meta):
    return {name: sha256(ref / name) for name in
            ("manifest.json", "results.json", "environment.json", "diag/layers.json", "result.png",
             *(k + ".bin" for k in meta["shapes"]))}


def preflight(ref, meta, benchmark, cache):
    layers = source_checks(ref, meta)
    models = model_checks(meta, benchmark, cache)
    if "block_inputs" in meta:
        checks = check_block_inputs.verify(ref)
    else:
        checks = matrix.verify(ref)
    if "trace_dit" in meta:
        checks["dit"] = check_dit_trace.verify(ref)
    if "sage" in meta:
        _, checks["sage"] = bench_sage.preflight(ref, meta)
    if checks["nodes"] != 43 + meta["args"]["steps"] or "block27" not in meta["shapes"]:
        raise ValueError("Expected all 28 blocks and every denoising step")
    exact("root stage files", sorted(p.stem for p in ref.glob("*.bin")), sorted(meta["shapes"]))
    hashes = fingerprints(ref, meta)
    exact("layer digest", hashes["diag/layers.json"], layers)
    return dict(checks, model_sha256=models, files_sha256=hashes)


def check_cli(stats, meta):
    exact("Sage backend", stats["backend"], "cuda")
    exact("active Sage route", stats["precision"].get("sage"), True)
    check_sage_native(stats["precision"], [stats])
    exact("CUDA device name", stats["device_name"], meta["gpu"])
    exact("Sage condition length", stats["precision"]["condition_rows"], 512)
    exact("CFG batch", stats["cfg_batch"], 2)
    if any(not math.isfinite(t) or t < 0 for t in stats["steps_s"]):
        raise ValueError("Invalid CLI step timings")


def run_case(args, ref, folder, config, benchmark, cache):
    rows, errors = [], []
    job = dict(case=ref.name, reference=str(ref), backend="cuda", attention=config["attention"], errors=errors,
               strict_precision_match=False)
    try:
        meta, digest = read(ref / "manifest.json")
        job["manifest_sha256"] = digest
        json.dumps(meta, allow_nan=False)
        argv = command(args.exe, folder, meta, config["attention"])
        job.update(args=meta["args"], forge_precision=meta["precision"],
                   forge_attention=meta["attention"], sm=meta["sm"])
        checks = preflight(ref, meta, benchmark, cache)
        exact("reference manifest digest", checks["files_sha256"]["manifest.json"], digest)
        job["checks"] = checks
        if not args.verify_only:
            exact("benchmark_inputs SHA-256", sha256(args.inputs), config["inputs_sha256"])
            checks["native"] = matrix.check_draws(args.inputs, ref, meta)
            exact("CLI SHA-256", sha256(args.exe), config["exe_sha256"])
            write(folder / "launch.json", dict(argv=argv, manifest_sha256=digest))
            try:
                stats, problems = matrix.execute(argv, folder, meta, "cuda", 2)
                json.dumps(stats, allow_nan=False)
                job["stats"] = stats
                errors.extend(problems)
                check_cli(stats, meta)
            except Exception as exc:
                errors.append(f"CLI: {exc}")
            # Preserve every failed or missing stage, even for a partial CLI trace.
            rows.extend(matrix.stages(ref, folder, meta["shapes"], config["limits"]))
            if len(rows) != checks["nodes"]:
                errors.append("Incomplete comparison")
            exact("CLI changed during sampling", sha256(args.exe), config["exe_sha256"])
            exact("reference changed during sampling", fingerprints(ref, meta), checks["files_sha256"])
            model_checks(meta, benchmark, cache)
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    failed = [r["stage"] for r in rows if r["errors"]]
    job.update(passed=not (failed or errors), nodes=len(rows), exact=sum(r["exact"] for r in rows),
               failed=failed, first_failure=next(iter(failed), None))
    return job, rows


def run(args):
    refs = args.references
    if len(set(refs)) != len(refs):
        raise ValueError("Duplicate reference path")
    limits, limits_sha = read(matrix.LIMITS)
    benchmark, config_sha = read(args.benchmark_config) if args.benchmark_config else (None, None)
    config = dict(backend="cuda", precision="auto", attention=args.attention, memory="high",
                  verify_only=args.verify_only, references=list(map(str, refs)),
                  limits=limits, limits_sha256=limits_sha, benchmark_config_sha256=config_sha,
                  benchmark_config=str(args.benchmark_config) if benchmark else None,
                  model_digest_source="benchmark config" if benchmark else "current files only")
    if not args.verify_only:
        config.update(exe=str(args.exe), exe_sha256=sha256(args.exe),
                      inputs=str(args.inputs), inputs_sha256=sha256(args.inputs))
    for ref in refs:
        if args.out.is_relative_to(ref):
            raise ValueError("Write outside the reference directories")
        try:
            meta, _ = read(ref / "manifest.json")
            install = Path(meta["args"]["forge"]).resolve().parent
        except (OSError, ValueError, KeyError, TypeError):
            continue  # Record the unreadable case in the output and continue.
        if args.out.is_relative_to(install):
            raise ValueError("Write outside the Forge installation")
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "config.json", config)
    jobs, cache = [], {}
    with ((args.out / "summary.jsonl").open("x", encoding="utf-8") as log,
          (args.out / "metrics.csv").open("x", encoding="utf-8", newline="") as out):
        table = csv.DictWriter(out, fieldnames=["index", "case", "seed", "sampler", "passed", "stage",
                               "stage_passed", "exact", *matrix.METRICS, "errors", "case_errors"], lineterminator="\n")
        table.writeheader()
        for index, ref in enumerate(refs, 1):
            folder = args.out / f"{index:03}-{ref.name}"
            folder.mkdir()
            job, rows = run_case(args, ref, folder, config, benchmark, cache)
            job.update(index=index, directory=folder.name)
            jobs.append(job)
            write(folder / "report.json", dict(job, stages=rows))
            print(json.dumps(job, allow_nan=False), file=log, flush=True)
            a = job.get("args", {})
            for row in rows or [{}]:
                table.writerow(dict(index=index, case=ref.name, seed=a.get("seed"), sampler=a.get("sampler"),
                                    passed=job["passed"], stage=row.get("stage"),
                                    stage_passed=not row["errors"] if row else None, exact=row.get("exact"),
                                    **row.get("metrics", {}), errors=" | ".join(row.get("errors", [])),
                                    case_errors=" | ".join(job["errors"])))
            out.flush()
            scope = (f"reference only: {job.get('checks', {}).get('nodes', 0)} nodes" if args.verify_only
                     else f"{job['exact']}/{job['nodes']} exact")
            print(folder.name, "PASS" if job["passed"] else "FAIL", scope,
                  "failed", job["failed"], *job["errors"], flush=True)
    passed = all(j["passed"] for j in jobs)
    write(args.out / "report.json", dict(config=config, jobs=jobs, passed=passed,
                                         strict_precision_match=False, free_sampling=not args.verify_only))
    return int(not passed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--references", nargs="+", type=Path, required=True)
    p.add_argument("--exe", type=Path, default=Path("target/release/anima-cli" + matrix.SUFFIX))
    p.add_argument("--inputs", type=Path, default=Path("target/release/examples/benchmark_inputs" + matrix.SUFFIX))
    p.add_argument("--benchmark-config", type=Path)
    p.add_argument("--attention", choices=("auto", "sage"), default="sage",
                   help="Both modes require the actual CUDA SM89 Sage pipeline, including auto")
    p.add_argument("--verify-only", action="store_true", help="Check references only, CPU, no Rust commands")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out = args.out.resolve()
    args.references = [ref.resolve() for ref in args.references]
    args.exe, args.inputs = args.exe.resolve(), args.inputs.resolve()
    if args.benchmark_config:
        args.benchmark_config = args.benchmark_config.resolve()
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
