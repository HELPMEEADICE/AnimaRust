"""Replay both SM89 SageAttention calls from an actual --inspect-dit block.

The --sage reference identifies the installed kernel and its parameters.
Only the selected DiT trace supplies Q, K, V and the expected output.
Use the Forge interpreter -I -B. No model is loaded and no image is sampled.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_sage as bench
import check_dit_trace as dit
from check_sage_shapes import exact, read
import probe_sage as probe


def locate(folder):
    match = re.fullmatch(r"block(0|[1-9][0-9]*)", folder.name)
    step = re.fullmatch(r"step([1-9][0-9]*)", folder.parent.name)
    if not match or not step or folder.parent.parent.parts[-2:] != ("diag", "dit"):
        raise ValueError("Expected a DiT capture ending in diag/dit/stepN/blockM")
    return folder.parents[3], int(step[1]), int(match[1])


def selected(folder, meta):
    root, step, index = locate(folder)
    trace = dit.linked(root, root / "diag/dit", meta["trace_dit"])
    if [step, index] not in trace["inspect"] or not 1 <= step <= len(trace["steps"]):
        raise ValueError("Selected block is not in the DiT trace")
    step_link = trace["steps"][step - 1]
    state = dit.linked(root, folder.parent, step_link)
    link = state["details"][folder.name]
    detail = dit.linked(root, folder, link)
    exact("step", state["step"], step)
    exact("block step", detail["step"], step)
    exact("block index", detail["index"], index)
    exact("CFG order", detail["cfg"], state["cfg"])
    if (detail["profile"] != "default" or detail["attention"] != "attention_sage"
            or detail["cfg"] not in ([1, 0], [0, 1])):
        raise ValueError("Expected a merged default SageAttention block")
    source = dict(root=str(root), step=step, index=index, trace=meta["trace_dit"],
                  step_manifest=step_link, block_manifest=link)
    return detail, source


def plan(detail, kind):
    stage = f"{kind}_attn"
    names = {k: f"{stage}.{k}" for k in "qkv"}
    names["out"] = stage + ".output_proj.in"
    raw = {key: detail["tensors"][name] for key, name in names.items()}
    m = raw["q"]["shape"][1]
    n = m if kind == "self" else raw["k"]["shape"][2]
    if not (1 <= m <= 32768 and 1 <= n <= 32768) or (kind == "cross" and m == n):
        raise ValueError("Shape cannot be addressed unambiguously by the Rust check_sage probe")
    kv = [2, m, 16, 128] if kind == "self" else [2, 1, n, 16, 128]
    for key, shape in (("q", [2, m, 16, 128]), ("k", kv), ("v", kv), ("out", [2, m, 2048])):
        exact(names[key], [raw[key]["dtype"], raw[key]["shape"]], ["bfloat16", shape])
    return dict(case=f"2x{m}x{n}", batch=2, queries=m, keys=n, kind=kind,
                source=f"dit.blocks.{detail['index']}.{stage}", step=detail["step"],
                index=detail["index"], cfg=detail["cfg"], names=names,
                original_sha256={key: tensor["sha256"] for key, tensor in raw.items()})


def preflight(reference, folder):
    root, _, _ = locate(folder)
    meta, source_hash = read(root / "manifest.json")
    env, reference_hash = read(reference / "manifest.json")
    for key in ("sm", "torch", "cuda", "gpu", "profile", "attention", "sources"):
        exact("Forge " + key, meta[key], env[key])
    detail, source = selected(folder, meta)
    source["manifest_sha256"] = source_hash
    info, installed = bench.preflight(reference, env)
    installed["capture_sha256"] = reference_hash
    # Confirm all native bytes and every ancestor digest before reading a
    # tensor for replay. Different prompts or image sizes need not use the
    # same baseline as the kernel reference.
    same_run = meta["args"] == env["args"] and root != reference
    validation = dit.verify(root, baseline=reference if same_run else None)
    rows = [plan(detail, kind) for kind in ("self", "cross")]
    report = dict(scope="Fixed-input SM89 SageAttention replay", source=source,
                  verification=validation, kernel_reference=installed, cases=rows, passed=False)
    return meta, info, detail, report


def verify_raw(path, tensors, row):
    """Recheck all 13 files. Undo HND storage on disk to compare native BF16 bits."""
    specs = probe.specs(2, row["queries"], row["keys"])
    if set(tensors) != set(specs) or {p.stem for p in path.glob("*.bin")} != set(specs):
        raise ValueError("Missing or unexpected replay tensors")
    recovered = {}
    for key, spec in specs.items():
        probe.load_tensor(path, key, tensors[key], spec)
        if key in row["names"]:
            bits = np.fromfile(path / (key + ".bin"), "<u2").reshape(spec[1])
            recovered[key] = hashlib.sha256(bits.transpose(0, 2, 1, 3).tobytes()).hexdigest()
    exact("original Forge Q/K/V or output bits", recovered, row["original_sha256"])
    return recovered


def capture(torch, sage, folder, out, meta, info, detail, provenance, row):
    from torch.utils._python_dispatch import TorchDispatchMode

    kind, m, n = row["kind"], row["queries"], row["keys"]
    path = out / row["case"]
    path.mkdir()
    values = {}
    for key, name in row["names"].items():
        cpu = bench.raw_tensor(folder, name, detail["tensors"][name], torch)
        values[key] = cpu.cuda().reshape(2, -1, 16, 128).transpose(1, 2)
    original = values.pop("out")
    options = dict(tensor_layout="HND", is_causal=False, attn_mask=None)
    # Record the actual selected block, bypassing the first-block-only
    # module filter used by the full Forge instrumentation.
    observer = probe.SageCapture(path, meta)
    record = dict(path=row["source"], cfg=row["cfg"], layout="HND", causal=False,
                  masked=False, ops={})

    class Capture(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            observer.dispatch(str(func), args, result)
            return result

    inputs = tuple(values[key] for key in "qkv")
    direct = sage.sageattn(*inputs, **options)
    observer.active = dict(values=values, ops=record["ops"])
    with Capture():
        tapped = sage.sageattn(*inputs, **options)
    observer.active = None
    specs = probe.specs(2, m, n)
    if set(values) != set(specs):
        raise ValueError(f"Unexpected SM89 tensors: {set(values) ^ set(specs)}")
    expected = dict(info["traces"][kind]["ops"])
    expected[probe.V_QUANT] = [n, *expected[probe.V_QUANT][1:]]
    exact("SageAttention arguments", record["ops"], expected)
    checks = {"direct_vs_original": bench.compare(torch, direct, original),
              "direct_vs_tapped": bench.compare(torch, direct, tapped),
              "tapped_vs_fused": bench.compare(torch, tapped, values["out"])}
    target = path / kind
    observer.root.rename(target)
    record["tensors"] = {key: probe.save_tensor(target, key, values[key], spec)
                         for key, spec in specs.items()}
    manifest = {key: info[key] for key in ("version", "sources", "storage", "kernel",
                                           "kernel_args", "v_quant_args")}
    manifest.update(fixed_input=True, source_path=row["source"], source=provenance,
                    source_manifest_sha256=provenance["block_manifest"]["sha256"],
                    selection=row, traces={kind: record}, checks=checks, passed=False)
    try:
        manifest["recovered_sha256"] = verify_raw(target, record["tensors"], row)
        manifest["passed"] = all(item == dict(elements=2*m*2048, differing=0) for item in checks.values())
    finally:
        bench.write(path / "manifest.json", manifest)
    return dict(manifest_sha256=bench.sha256(path / "manifest.json"), checks=checks, passed=manifest["passed"])


def run(folder, out, meta, info, detail, report):
    import torch
    import triton
    import sageattention

    if (str(torch.__version__) != meta["torch"] or torch.version.cuda != meta["cuda"]
            or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9)
            or not sageattention.core.SM89_ENABLED or torch.cuda.get_device_name() != meta["gpu"]):
        raise ValueError("Expected the captured Forge Torch/CUDA build and SM89 device")
    report.update(torch=str(torch.__version__), cuda=torch.version.cuda, triton=triton.__version__,
                  gpu=torch.cuda.get_device_name(), sm=torch.cuda.get_device_capability())
    with torch.inference_mode():
        for row in report["cases"]:
            try:
                row["result"] = capture(torch, sageattention, folder, out, meta, info, detail,
                                        report["source"], row)
            except Exception as exc:
                row["result"] = dict(passed=False, error=f"{type(exc).__name__}: {exc}")
            print(row["case"], row["source"], row["result"], flush=True)
    return all(row["result"]["passed"] for row in report["cases"])


def validate_output(out, root, reference, forge):
    if out.exists() or any(out.is_relative_to(p) for p in (root, reference, forge.parent)):
        raise ValueError("Use a new directory outside Forge and both source captures")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Forge --sage capture for kernel provenance")
    parser.add_argument("block", type=Path, help="Selected diag/dit/stepN/blockM directory")
    parser.add_argument("--out", type=Path, help="Fresh output directory for Rust probe cases and caches")
    parser.add_argument("--verify-only", action="store_true", help="Read-only CPU checks on both sources")
    args = parser.parse_args()
    if not sys.flags.isolated or not sys.dont_write_bytecode or sys.byteorder != "little":
        parser.error("Run with the little-endian Forge interpreter -I -B")
    if bool(args.out) == args.verify_only:
        parser.error("Provide either --out or --verify-only")
    reference = args.reference.resolve(strict=True)
    folder = args.block.resolve(strict=True)
    root, _, _ = locate(folder)
    forge = Path(read(root / "manifest.json")[0]["args"]["forge"]).resolve()
    if args.verify_only:
        bench.guard(forge)
        _, _, _, report = preflight(reference, folder)
        print(json.dumps(dict(verified=report["verification"], cases=report["cases"]), indent=2))
        return 0
    out = args.out.resolve()
    validate_output(out, root, reference, forge)
    cache = bench.isolate(out, forge, reference)
    report = dict(passed=False)
    try:
        meta, info, detail, report = preflight(reference, folder)
        report["passed"] = run(folder, out, meta, info, detail, report)
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        bench.write(out / "report.json", dict(report, cache=cache))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
