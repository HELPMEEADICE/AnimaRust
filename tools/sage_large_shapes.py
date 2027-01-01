"""Six SM89 fixed-input attention cases made from the Forge 512-square capture.

Use the Forge interpreter with -I -B. The longer sequences are deterministic
rearrangements of captured BF16 vectors. They do not represent a model run at
the larger resolution. Only the installed SageAttention computes references.
"""

import argparse
import hashlib
from math import prod
from pathlib import Path
import re
from shutil import disk_usage
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_sage as bench
import check_sage_shapes as check
import probe_sage as probe
import sage_shapes as shapes
from precision_bench import table


SIZES = {2304: ["768x768"], 3952: ["832x1216", "1216x832"], 4096: ["1024x1024"]}
CASES = [(m, k) for m in SIZES for k in (m, 512)]
SCOPE = "Synthetic long sequences from real Forge BF16 vectors, fixed operators only, no image or model"
MAPPING = ("Within each batch, flatten the original 16 heads x 1024 rows. For h=batch*16+head, "
           "take (977*h + (3035+2*h)*row) mod 16384 for self QKV and cross Q. "
           "Cross K and V keep all 512 original rows in order.")


def indices(m):
    # Each stride is odd, hence coprime with 16384. Every destination head
    # sees distinct source rows, including across the original 1024-row boundary.
    h = np.arange(32, dtype=np.int64).reshape(2, 16, 1)
    return (977 * h + (3035 + 2 * h) * np.arange(m)) % 16384


def inputs(original, m, k):
    if (m, k) not in CASES:
        raise ValueError("Unexpected large shape")
    source = original["self" if m == k else "cross"]
    at = indices(m)
    rows = {}
    for key, x in source.items():
        if m != k and key != "q":
            rows[key] = x
        else:
            # Index whole BF16 vectors as uint16 without any arithmetic on values.
            rows[key] = x.reshape(2, 16384, 128)[np.arange(2)[:, None, None], at]
    return rows


def source_data(capture):
    meta, _ = check.read(capture / "manifest.json")
    info, status = bench.preflight(capture, meta)
    original = {}
    for kind, n in (("self", 1024), ("cross", 512)):
        trace = info["traces"][kind]
        check.exact("CFG order", trace["cfg"], [1, 0])
        original[kind] = {}
        for key in "qkv":
            t = trace["tensors"][key]
            shape = [2, 16, 1024 if key == "q" else n, 128]
            check.exact("source geometry", [t["dtype"], t["shape"], t["source_stride"]],
                        ["bfloat16", shape, check.stride(key, shape)])
            data = (capture / "diag/sage" / kind / (key + ".bin")).read_bytes()
            check.exact("source bytes", hashlib.sha256(data).hexdigest(), t["sha256"])
            original[kind][key] = np.frombuffer(data, "<u2").reshape(shape)
    return meta, info, status, original


def selection(info, original, m, k):
    kind = "self" if m == k else "cross"
    tensors = info["traces"][kind]["tensors"]
    size = sum(prod(shape) * np.dtype(probe.DTYPES[dtype]).itemsize
               for dtype, shape in probe.specs(2, m, k).values())
    data = inputs(original, m, k)
    row = dict(case=f"2x{m}x{k}", batch=2, queries=m, keys=k, kind=kind, source=kind,
               cfg=[1, 0], first_batch=0, bytes=size, resolutions=SIZES[m], mapping=MAPPING,
               original_sha256={key: tensors[key]["sha256"] for key in "qkv"},
               input_sha256={key: hashlib.sha256(data[key]).hexdigest() for key in "qkv"})
    return row, data


def capture_cases(report, out, meta, info, original):
    # Load GPU dependencies only after redirecting every JIT/cache directory.
    import torch
    import triton
    import sageattention

    report.update(torch=str(torch.__version__), cuda=torch.version.cuda, triton=triton.__version__,
                  gpu=torch.cuda.get_device_name(), sm=list(torch.cuda.get_device_capability()))
    for key in ("torch", "cuda", "sm", "gpu"):
        check.exact(key, report[key], meta[key])
    if not sageattention.core.SM89_ENABLED:
        raise ValueError("Expected Forge SM89 SageAttention")
    with torch.inference_mode():
        for row in report["cases"]:
            try:
                arrays = inputs(original, row["queries"], row["keys"])
                source = {key: torch.from_numpy(x.copy().view("<i2")).view(torch.bfloat16).cuda()
                          for key, x in arrays.items()}
                # capture_case remakes the HND view with physical NHD strides,
                # then checks the direct, observed and fused Sage results.
                result = shapes.capture_case(torch, sageattention, meta, info, source, row, out)
            except Exception as exc:
                result = dict(passed=False, error=f"{type(exc).__name__}: {exc}")
            row["result"] = result
            print(row["case"], result, flush=True)
    return all(row["result"]["passed"] for row in report["cases"])


def capture(capture_root, out):
    meta, info, status, original = source_data(capture_root)
    cases = [selection(info, original, m, k)[0] for m, k in CASES]
    total = sum(row["bytes"] for row in cases)
    print(SCOPE, MAPPING, sep="\n")
    print(f"{len(cases)} cases, {total:,} raw bytes")
    if out is None:
        for row in cases:
            print(row["case"], row["input_sha256"])
        return True
    if total >= disk_usage(next(p for p in out.parents if p.is_dir())).free:
        raise ValueError("Insufficient space for raw tensors")
    cache = bench.isolate(out, Path(meta["args"]["forge"]).resolve(), capture_root)
    report = dict(scope=SCOPE, capture=str(capture_root), reference=status, cache=cache,
                  cases=cases, raw_bytes=total, passed=False)
    try:
        report["passed"] = capture_cases(report, out, meta, info, original)
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        bench.write(out / "report.json", report)
    if report["passed"]:
        verify(out)
    return report["passed"]


def verify_case(root, actual, sel, info, source_sha):
    kind, m, k = sel["kind"], sel["queries"], sel["keys"]
    path = root / sel["case"]
    manifest, digest = check.read(path / "manifest.json")
    comparisons = {key: dict(elements=2 * 2048 * m, differing=0)
                   for key in ("direct_vs_tapped", "tapped_vs_fused")}
    check.exact("selection or reference checks", actual,
                dict(sel, result=dict(manifest_sha256=digest, checks=comparisons, passed=True)))
    tensors = manifest["traces"][kind].pop("tensors")
    source_path = info["traces"][kind]["path"]
    route = dict(path=source_path, cfg=sel["cfg"], layout="HND", causal=False, masked=False,
                 ops={probe.V_PACK: [1], probe.V_QUANT: [k, 2.25, 1],
                      probe.KERNEL: [1, 0, 3, 128**-.5, 0]})
    expected = {key: info[key] for key in ("version", "sources", "storage", "kernel",
                                           "kernel_args", "v_quant_args")}
    expected.update(fixed_input=True, source_path=source_path, source_manifest_sha256=source_sha,
                    selection=sel, traces={kind: route}, checks=comparisons, passed=True)
    check.exact("case manifest", manifest, expected)
    specs = probe.specs(2, m, k)
    folder = path / kind
    if set(tensors) != set(specs) or {p.stem for p in folder.glob("*.bin")} != set(specs):
        raise ValueError("Expected all 13 original tensors")
    for key, spec in specs.items():
        t = tensors[key]
        check.exact(key + " stride", t["source_stride"], check.stride(key, spec[1]))
        if key in ("q", "k", "v"):
            check.exact(key + " rearrangement", t["sha256"], sel["input_sha256"][key])
        probe.load_tensor(folder, key, t, spec)
    return dict(sel, manifest_sha256=digest)


def verify(root):
    report, digest = check.read(root / "report.json")
    capture_root = Path(report["capture"]).resolve(strict=True)
    meta, info, status, original = source_data(capture_root)
    check.exact("capture and installed Sage", report["reference"], status)
    for key in ("torch", "cuda", "sm", "gpu"):
        check.exact(key, report[key], meta[key])
    if report["scope"] != SCOPE or report["passed"] is not True or "error" in report or not report["triton"]:
        raise ValueError("Invalid fixed-input reference")
    names = {p.name for p in root.iterdir() if p.is_dir() and re.fullmatch(r"\d+x\d+x\d+", p.name)}
    if names != {f"2x{m}x{k}" for m, k in CASES} or len(report["cases"]) != len(CASES):
        raise ValueError("Expected exactly six large cases")
    cases = []
    for (m, k), actual in zip(CASES, report["cases"]):
        sel = selection(info, original, m, k)[0]
        cases.append(verify_case(root, actual, sel, info, status["manifest_sha256"]))
    check.exact("total raw bytes", report["raw_bytes"], sum(row["bytes"] for row in cases))
    print(f"Verified {len(cases)} large fixed-input references")
    return dict(root=str(root), report_sha256=digest, source_sha256=status["manifest_sha256"],
                gpu=report["gpu"], cases=cases), (capture_root, Path(meta["args"]["forge"]).resolve().parent)


def run(root, out, executable, verified):
    out.mkdir(parents=True, exist_ok=False)
    report = dict(scope=SCOPE, reference=verified, probe=str(executable),
                  probe_sha256=bench.sha256(executable), cases=[], passed=False)
    rows = []
    try:
        for case in verified["cases"]:
            result = check.run_case(root, out, executable, case, verified["gpu"])
            report["cases"].append(result)
            print(case["case"], "PASS" if result["passed"] else result["error"], flush=True)
            # Keep all counts even on failure. Only run_case's strict parser and
            # the executable's exit status determine a case's acceptance.
            log = (out / result["log"]).read_text(encoding="utf8", errors="replace")
            specs = probe.specs(*check.dimensions(case))
            for node in check.NODES:
                counts = re.findall(rf"^{node} mismatches=(\d+)/(\d+)$", log, re.M)
                bad, count = map(int, counts[0]) if len(counts) == 1 else (None, None)
                rows.append(dict(case=case["case"], node=node, expected_elements=prod(specs[node][1]),
                                 elements=count, mismatches=bad, case_passed=result["passed"],
                                 error=result.get("error", ""), log=result["log"]))
        check.exact("probe changed during run", bench.sha256(executable), report["probe_sha256"])
        check.exact("reference changed during run", bench.sha256(root / "report.json"), verified["report_sha256"])
        report["passed"] = len(rows) == len(CASES) * len(check.NODES) and all(r["case_passed"] for r in rows)
    finally:
        if rows:
            table(out / "checks.csv", rows)
        bench.write(out / "report.json", report)
    return report["passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    generate = sub.add_parser("capture", help="Run the installed Forge Sage on rearranged BF16 inputs")
    generate.add_argument("root", type=Path, help="Source from forge_precision.py --profile default --sage")
    dest = generate.add_mutually_exclusive_group(required=True)
    dest.add_argument("--dry-run", action="store_true", help="CPU verification and input hashes only")
    dest.add_argument("--out", type=Path)
    sub.add_parser("verify", help="Validate a reference on CPU").add_argument("root", type=Path)
    compare = sub.add_parser("check", help="Verify references then run the Rust probe serially")
    compare.add_argument("root", type=Path)
    compare.add_argument("--probe", type=Path, required=True)
    compare.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not sys.flags.isolated or not sys.dont_write_bytecode or sys.byteorder != "little":
        parser.error("Run with the little-endian Forge interpreter -I -B")
    root = args.root.resolve(strict=True)
    if args.action == "capture":
        return 0 if capture(root, None if args.dry_run else args.out.resolve()) else 1
    verified, protected = verify(root)
    if args.action == "verify":
        return 0
    exe, out = args.probe.resolve(strict=True), args.out.resolve()
    if not exe.is_file() or out.exists() or any(out.is_relative_to(d) for d in (*protected, root)):
        parser.error("Expected a probe file and a fresh output directory outside Forge and the captures")
    return 0 if run(root, out, exe, verified) else 1


if __name__ == "__main__":
    sys.exit(main())
