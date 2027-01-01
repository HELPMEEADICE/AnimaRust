"""Generate fixed-input SM89 SageAttention references from the verified BF16 capture.

Run with the Forge interpreter -I -B. No model load, sampling or image comparison.
Each BxMxK subdirectory has a manifest and one self/ or cross/ raw tensor set.
Shapes are exact prefix slices, never padded, wrapped, rescaled or interpolated.
"""

import argparse
from itertools import product
import json
from math import prod
from pathlib import Path
import re
from shutil import disk_usage
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "tools"))
import bench_sage as bench
import probe_sage as probe


DEFAULT = [*product((1, 2), (16, 64, 128, 768, 1024), (64, 128, 512, 687, 781, 1024)),
           (1, 1008, 1008), (2, 1008, 1008)]


def parse_case(string):
    if re.fullmatch(r"[12]x[1-9][0-9]{0,3}x[1-9][0-9]{0,3}", string):
        dims = tuple(map(int, string.split("x")))
        if max(dims) <= 1024:
            return dims
    raise argparse.ArgumentTypeError("Expected BxMxK, B in {1,2} and M,K in 1..1024")


def plan(info, dims):
    b, m, k = dims
    kind = "self" if m == k else "cross"
    # The measured cross trace contains only 512 keys. Rectangular tests
    # above that limit use *all three* operands from the 1024-token self trace.
    source = kind if k <= 512 else "self"
    trace = info["traces"][source]
    if trace["cfg"] != [1, 0]:
        raise ValueError("Unexpected capture order")
    start = trace["cfg"].index(0) if b == 1 else 0
    for key, rows in (("q", m), ("k", k), ("v", k)):
        t = trace["tensors"][key]
        if t["dtype"] != "bfloat16" or t["shape"][2] < rows:
            raise ValueError("Insufficient captured BF16 rows")
    size = sum(prod(shape) * np.dtype(probe.DTYPES[dtype]).itemsize
               for dtype, shape in probe.specs(b, m, k).values())
    return dict(case=f"{b}x{m}x{k}", batch=b, queries=m, keys=k, kind=kind, source=source,
                cfg=trace["cfg"][start:start + b], first_batch=start, bytes=size,
                original_sha256={key: trace["tensors"][key]["sha256"] for key in "qkv"})


def slice_inputs(tensors, row):
    start = row["first_batch"]
    result = {}
    for key in "qkv":
        rows = row["queries"] if key == "q" else row["keys"]
        x = tensors[key][start:start + row["batch"], :, :rows, :]
        # Remake Forge's logical HND view of physically contiguous NHD projections.
        result[key] = x.transpose(1, 2).contiguous().transpose(1, 2)
    return result


def capture_case(torch, sage, meta, info, source, row, out):
    from torch.utils._python_dispatch import TorchDispatchMode

    b, m, k = row["batch"], row["queries"], row["keys"]
    path = out / row["case"]
    kind = row["kind"]
    trace = info["traces"][row["source"]]
    qkv = slice_inputs(source, row)
    options = dict(tensor_layout="HND", is_causal=False, attn_mask=None)
    # No monkeypatch of Forge, Sage or torch. The dispatch hook only retains
    # the actual arguments consumed by the SM89 CUDA custom operators.
    path.mkdir()
    observer = probe.SageCapture(path, meta)
    entry = SimpleNamespace(sageattn=sage.sageattn)

    class Capture(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            value = func(*args, **(kwargs or {}))
            observer.dispatch(str(func), args, value)
            return value

    def scope():
        return f"dit.blocks.0.{kind}_attn", row["cfg"]

    # Exercise the direct public entry first, including initial JIT warmup.
    direct = sage.sageattn(*qkv.values(), **options)
    with observer.hook(entry, scope), Capture():
        tapped = entry.sageattn(*qkv.values(), **options)
    record = observer.records[kind]
    values = record.pop("values")
    record.pop("returned")
    specs = probe.specs(b, m, k)
    expected = {probe.V_PACK: [1], probe.V_QUANT: [k, 2.25, 1],
                probe.KERNEL: [1, 0, 3, 128**-.5, 0]}
    if record["ops"] != expected or set(values) != set(specs):
        raise ValueError(f"Unexpected kernel or tensors: {record['ops']}, {set(values) ^ set(specs)}")
    checks = {"direct_vs_tapped": bench.compare(torch, direct, tapped),
              "tapped_vs_fused": bench.compare(torch, tapped, values["out"])}
    if (m, k) == (trace["tensors"]["q"]["shape"][2], trace["tensors"]["k"]["shape"][2]):
        start = row["first_batch"]
        checks["direct_vs_original"] = bench.compare(torch, direct, source["out"][start:start + b])
    folder = path / kind
    observer.root.rename(folder)
    record["tensors"] = {key: probe.save_tensor(folder, key, values[key], spec)
                         for key, spec in specs.items()}
    passed = not any(check["differing"] for check in checks.values())
    manifest = {key: info[key] for key in ("version", "sources", "storage", "kernel",
                                           "kernel_args", "v_quant_args")}
    manifest.update(fixed_input=True, source_path=trace["path"], source_manifest_sha256=meta["sage"]["sha256"],
                    selection=row, traces={kind: record}, checks=checks, passed=passed)
    bench.write(path / "manifest.json", manifest)
    for key, spec in specs.items():
        probe.load_tensor(folder, key, record["tensors"][key], spec)
    return dict(manifest_sha256=bench.sha256(path / "manifest.json"), checks=checks, passed=passed)


def run(meta, info, report, out):
    import torch
    import triton
    import sageattention

    if (str(torch.__version__) != meta["torch"] or torch.version.cuda != meta["cuda"]
            or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9)
            or not sageattention.core.SM89_ENABLED):
        raise ValueError("Expected the captured Forge Torch/CUDA build and SM89 SageAttention")
    report.update(torch=str(torch.__version__), cuda=torch.version.cuda, triton=triton.__version__,
                  gpu=torch.cuda.get_device_name(), sm=torch.cuda.get_device_capability())
    with torch.inference_mode():
        data = {}
        for name in {row["source"] for row in report["cases"]}:
            folder = Path(report["capture"]) / "diag/sage" / name
            tensors = info["traces"][name]["tensors"]
            data[name] = {key: bench.raw_tensor(folder, key, tensors[key], torch).cuda()
                          for key in ("q", "k", "v", "out")}
        for row in report["cases"]:
            try:
                result = capture_case(torch, sageattention, meta, info, data[row["source"]], row, out)
            except Exception as exc:
                result = dict(passed=False, error=f"{type(exc).__name__}: {exc}")
            row["result"] = result
            print(row["case"], row["kind"], "from", row["source"], result, flush=True)
    return all(row["result"]["passed"] for row in report["cases"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="Forge --profile default --sage output")
    parser.add_argument("--case", type=parse_case, action="append", help="Repeat BxMxK or omit for all 62")
    parser.add_argument("--out", type=Path, help="Fresh result directory outside Forge")
    parser.add_argument("--dry-run", action="store_true", help="CPU source and plan checks only, no writes")
    args = parser.parse_args()
    if not sys.flags.isolated or not sys.dont_write_bytecode or sys.byteorder != "little":
        parser.error("Run with the little-endian Forge interpreter -I -B")
    if args.case and len(set(args.case)) != len(args.case):
        parser.error("Duplicate case")
    if not args.dry_run and not args.out:
        parser.error("--out is required unless using --dry-run")
    if args.out:
        args.out = args.out.resolve()
        if args.out.exists():
            parser.error("Expected a fresh output directory")
    capture = args.capture.resolve()
    meta = json.loads((capture / "manifest.json").read_bytes())
    info, reference = bench.preflight(capture, meta)
    cases = [plan(info, dims) for dims in args.case or DEFAULT]
    total = sum(row["bytes"] for row in cases)
    volume = next(p for p in args.out.parents if p.is_dir()) if args.out else HERE
    free = disk_usage(volume).free
    print(f"{len(cases)} fixed-input cases, {total:,} raw bytes, {free:,} free")
    if args.dry_run:
        for row in cases:
            print(row["case"], row["kind"], "from", row["source"], row["cfg"], row["bytes"])
        return 0
    if total >= free:
        raise ValueError("Insufficient free space for raw tensors")
    cache = bench.isolate(args.out, Path(meta["args"]["forge"]).resolve(), capture)
    report = dict(capture=str(capture), reference=reference, cache=cache, cases=cases,
                  scope="Fixed BF16 HND prefix slices in Forge NHD strides, no full model or image",
                  passed=False, raw_bytes=total)
    try:
        report["passed"] = run(meta, info, report, args.out)
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        bench.write(args.out / "report.json", report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
