"""Verify all 62 fixed-input SageAttention cases, then run check_sage serially.

Use the Forge interpreter with -I -B. --verify-only reads the capture on CPU
without importing Torch or running the Rust probe. This is not image validation.
"""

import argparse
from collections import Counter
import hashlib
import json
from math import prod
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_sage as bench
from precision_bench import table
import probe_sage as probe
import sage_shapes as shapes


NODES = ("k_mean", "k_smooth", "q_scale", "k_scale", "v_scale",
         "q_int8", "k_int8", "v_fp8", "out")


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


def read(path):
    data = path.read_bytes()
    return json.loads(data, object_pairs_hook=unique), hashlib.sha256(data).hexdigest()


def exact(label, actual, expected):
    # JSON booleans, integers and floating point counts must remain distinct.
    if json.dumps(actual, sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True):
        raise ValueError(f"Unexpected {label}")


def dimensions(row):
    return row["batch"], row["queries"], row["keys"]


def matrix(rows, directories):
    names = {"x".join(map(str, dims)) for dims in shapes.DEFAULT}
    actual = Counter(row["case"] for row in rows)
    if len(names) != 62 or actual != Counter(names) or set(directories) != names:
        raise ValueError("Expected exactly 62 distinct report cases and matching case directories")


def stride(key, shape):
    if key in ("q", "k", "v", "k_smooth"):
        # Captured HND view of physically contiguous NHD projections.
        _, heads, rows, width = shape
        return [rows * heads * width, width, heads * width, 1]
    return [prod(shape[i + 1:]) for i in range(len(shape))]


def verify_case(root, row, reference, source_sha, originals):
    sel = shapes.plan(reference, dimensions(row))
    name, kind, source = sel["case"], sel["kind"], sel["source"]
    path = root / name
    manifest, digest = read(path / "manifest.json")
    b, m, k = dimensions(sel)
    specs = probe.specs(b, m, k)
    orig = originals[source]
    checks = {"direct_vs_tapped": dict(elements=b * 2048 * m, differing=0),
              "tapped_vs_fused": dict(elements=b * 2048 * m, differing=0)}
    if (m, k) == (orig["q"].shape[2], orig["k"].shape[2]):
        checks["direct_vs_original"] = dict(elements=b * 2048 * m, differing=0)
    exact("report case, SHA-256 or reference checks", row,
          dict(sel, result=dict(manifest_sha256=digest, checks=checks, passed=True)))
    trace = manifest["traces"][kind]
    tensors = trace.pop("tensors")
    route = dict(path=f"dit.blocks.0.{kind}_attn", cfg=sel["cfg"], layout="HND", causal=False,
                 masked=False, ops={probe.V_PACK: [1], probe.V_QUANT: [k, 2.25, 1],
                                    probe.KERNEL: [1, 0, 3, 128**-.5, 0]})
    expected = {key: reference[key] for key in ("version", "sources", "storage", "kernel",
                                                "kernel_args", "v_quant_args")}
    expected.update(fixed_input=True, source_path=reference["traces"][source]["path"],
                    source_manifest_sha256=source_sha, selection=sel, traces={kind: route},
                    checks=checks, passed=True)
    exact("case manifest", manifest, expected)
    if set(tensors) != set(specs) or {p.stem for p in (path / kind).glob("*.bin")} != set(specs):
        raise ValueError("Expected all 13 tensor descriptions and files")
    for key, spec in specs.items():
        dtype, shape = spec
        meta = tensors[key]
        exact(f"{key} metadata", meta,
              dict(dtype=dtype, shape=shape, source_stride=stride(key, shape),
                   bytes=prod(shape) * np.dtype(probe.DTYPES[dtype]).itemsize, sha256=meta["sha256"]))
        # Also verifies the byte length, hash and finiteness of every element,
        # including the complete padded FP8 layout and scale tails.
        probe.load_tensor(path / kind, key, meta, spec)
        if key in ("q", "k", "v") or (key == "out" and "direct_vs_original" in checks):
            begin = sel["first_batch"]
            prefix = orig[key][begin:begin + b, :, :shape[2], :]
            exact(f"{key} source slice", meta["sha256"], hashlib.sha256(prefix.tobytes()).hexdigest())
    return dict(sel, manifest_sha256=digest)


def verify(root):
    report, digest = read(root / "report.json")
    capture = Path(report["capture"]).resolve(strict=True)
    meta, _ = read(capture / "manifest.json")
    reference, status = bench.preflight(capture, meta)
    exact("source capture, SageAttention version or binaries", report["reference"], status)
    for key in ("torch", "cuda", "sm", "gpu"):
        exact(key, report[key], meta[key])
    if (report["passed"] is not True or "error" in report or not report["triton"]
            or report["scope"] != "Fixed BF16 HND prefix slices in Forge NHD strides, no full model or image"):
        raise ValueError("Invalid fixed-input capture report")
    directories = [p.name for p in root.iterdir() if p.is_dir() and re.fullmatch(r"\d+x\d+x\d+", p.name)]
    matrix(report["cases"], directories)
    originals = {}
    for source, trace in reference["traces"].items():
        originals[source] = {}
        for key in ("q", "k", "v", "out"):
            path = capture / "diag/sage" / source / (key + ".bin")
            originals[source][key] = np.fromfile(path, "<u2").reshape(trace["tensors"][key]["shape"])
    cases = []
    for row in report["cases"]:
        try:
            cases.append(verify_case(root, row, reference, status["manifest_sha256"], originals))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{row['case']}: {exc}") from exc
    exact("total raw bytes", report["raw_bytes"], sum(case["bytes"] for case in cases))
    return dict(root=str(root), report_sha256=digest, source_sha256=status["manifest_sha256"],
                gpu=report["gpu"], raw_bytes=report["raw_bytes"], cases=cases)


def parse_log(text, case, gpu):
    b, m, k = dimensions(case)
    specs = probe.specs(b, m, k)
    lines = text.splitlines()
    if lines[:2] != [f"device={gpu}", f"{case['kind']} Q={m} K={k} batch={b}"]:
        raise ValueError("Unexpected device, attention kind or dimensions")
    checks = {}
    for line in lines[2:]:
        match = re.fullmatch(r"([a-z0-9_]+) mismatches=([0-9]+)/([0-9]+)", line)
        if not match or match[1] not in NODES or match[1] in checks:
            raise ValueError(f"Unexpected or duplicate result line {line!r}")
        name = match[1]
        count = prod(specs[name][1])
        if int(match[3]) != count or int(match[2]) != 0:
            raise ValueError(f"{name}: expected 0/{count}, got {match[2]}/{match[3]}")
        checks[name] = dict(elements=count, mismatches=0)
    if set(checks) != set(NODES):
        raise ValueError(f"Missing probe results {sorted(set(NODES) - set(checks))}")
    return checks


def run_case(root, out, executable, case, gpu):
    name = case["case"]
    log = out / (name + ".log")
    result = dict(case=name, log=log.name, passed=False)
    with log.open("xb") as stream:
        try:
            completed = subprocess.run([str(executable), str(root / name)], stdout=stream,
                                       stderr=subprocess.STDOUT, timeout=120, check=False)
            result["exit_code"] = completed.returncode
        except (OSError, subprocess.TimeoutExpired) as exc:
            result["error"] = str(exc)
    result["sha256"] = bench.sha256(log)
    if "error" not in result:
        try:
            result["checks"] = parse_log(log.read_text(encoding="utf8"), case, gpu)
            if result["exit_code"] != 0:
                raise ValueError(f"Probe exit code {result['exit_code']}")
            result["passed"] = True
        except ValueError as exc:
            result["error"] = str(exc)
    return result


def run(root, out, executable, verified):
    out.mkdir(parents=True, exist_ok=False)
    report = dict(scope="Fixed-input SM89 operator checks only", reference=verified,
                  probe=str(executable), probe_sha256=bench.sha256(executable), cases=[], passed=False)
    rows = []
    try:
        for case in verified["cases"]:
            result = run_case(root, out, executable, case, verified["gpu"])
            report["cases"].append(result)
            print(case["case"], "PASS" if result["passed"] else result["error"], flush=True)
            for node in NODES:
                count = prod(probe.specs(*dimensions(case))[node][1])
                check = result.get("checks", {}).get(node, {})
                rows.append(dict(case=case["case"], kind=case["kind"], source=case["source"],
                                 node=node, expected_elements=count, elements=check.get("elements"),
                                 mismatches=check.get("mismatches"), passed=result["passed"],
                                 error=result.get("error", ""), log=result["log"]))
        exact("probe changed during run", bench.sha256(executable), report["probe_sha256"])
        exact("capture report changed during run", bench.sha256(root / "report.json"), verified["report_sha256"])
        report["passed"] = len(rows) == 62 * len(NODES) and all(row["passed"] for row in rows)
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        if rows:
            table(out / "checks.csv", rows)
        bench.write(out / "report.json", report)
    return report["passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shapes", type=Path, help="Complete output directory from sage_shapes.py")
    parser.add_argument("--probe", type=Path, help="Path to Rust check_sage executable")
    parser.add_argument("--out", type=Path, help="New directory for 62 logs, checks.csv and report.json")
    parser.add_argument("--verify-only", action="store_true", help="Read-only CPU reference checks")
    args = parser.parse_args()
    if not sys.dont_write_bytecode:
        parser.error("Use python -B")
    root = args.shapes.resolve(strict=True)
    if args.verify_only:
        if args.probe or args.out:
            parser.error("--verify-only accepts neither --probe nor --out")
    else:
        if not args.probe or not args.out:
            parser.error("Supply --probe and --out, or use --verify-only")
        args.probe = args.probe.resolve(strict=True)
        args.out = args.out.resolve()
        if not args.probe.is_file() or args.out.exists() or args.out.is_relative_to(root):
            parser.error("Expected a probe file and a fresh output directory outside the capture")
    verified = verify(root)
    print(f"Verified {len(verified['cases'])} reference cases, {verified['raw_bytes']} raw bytes")
    if args.verify_only:
        return 0
    capture = Path(read(root / "report.json")[0]["capture"]).resolve()
    forge = Path(read(capture / "manifest.json")[0]["args"]["forge"]).resolve()
    if args.out.is_relative_to(capture) or args.out.is_relative_to(forge.parent):
        parser.error("Keep results outside Forge and the original capture")
    return 0 if run(root, args.out, args.probe, verified) else 1


if __name__ == "__main__":
    sys.exit(main())
