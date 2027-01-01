"""Time Forge's installed SM89 SageAttention on fixed, verified BF16 inputs.

Run with the Forge interpreter -I -B. This development tool does not load
models or generate images. A fresh output directory owns every JIT cache.
"""

import argparse
import hashlib
from importlib.metadata import version
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from forge_bench import guard
from precision_bench import sha256, statistics_row, write
import probe_sage


def isolate(out, forge, capture):
    if out.is_relative_to(forge.parent) or out.is_relative_to(capture):
        raise ValueError("Keep the benchmark outside Forge and the immutable capture")
    guard(forge)
    out.mkdir(parents=True, exist_ok=False)
    dirs = {
        "TRITON_HOME": "triton", "TRITON_CACHE_DIR": "triton/cache",
        "TRITON_DUMP_DIR": "triton/dump", "TRITON_OVERRIDE_DIR": "triton/override",
        "TORCH_HOME": "torch", "TORCHINDUCTOR_CACHE_DIR": "inductor",
        "TORCH_EXTENSIONS_DIR": "extensions", "CUDA_CACHE_PATH": "cuda",
        "XDG_CACHE_HOME": "xdg", "TMP": "tmp", "TEMP": "tmp", "TMPDIR": "tmp",
    }
    for key in ("TRITON_CACHE_MANAGER", "TRITON_OVERRIDE_ARCH", "TRITON_ALWAYS_COMPILE"):
        os.environ.pop(key, None)
    for key, relative in dirs.items():
        path = out / relative
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    tempfile.tempdir = os.environ["TMPDIR"]
    os.chdir(out)
    return {name: os.environ[name] for name in dirs}


def preflight(capture, meta):
    checks = probe_sage.verify(capture)
    sage = json.loads((capture / "diag/sage/manifest.json").read_bytes())
    if tuple(meta["sm"]) != (8, 9) or meta["profile"] != "default":
        raise ValueError("Expected a Forge default SM89 capture")
    if version("sageattention") != sage["version"]:
        raise ValueError("Installed SageAttention differs from the captured version")
    package = Path(find_spec("sageattention").origin).parent
    files = ("core.py", "quant.py", "triton/quant_per_thread.py", "sm89_compile.py")
    if {key: sha256(package / key) for key in files} != sage["sources"]:
        raise ValueError("SageAttention source files differ from the capture")
    binaries = {p.name: sha256(p) for p in package.iterdir()
                if p.name.startswith(("_fused.", "_qattn_sm89.")) and p.suffix in (".so", ".pyd")}
    return sage, dict(verification=checks, version=sage["version"], sources=sage["sources"],
                      installed_binaries=binaries, manifest_sha256=meta["sage"]["sha256"])


def raw_tensor(folder, key, info, torch):
    """Use the original bits even for BF16 values outside the half range."""
    data = (folder / (key + ".bin")).read_bytes()
    if hashlib.sha256(data).hexdigest() != info["sha256"]:
        raise ValueError(f"{key}: input changed after preflight")
    return torch.frombuffer(bytearray(data), dtype=getattr(torch, info["dtype"])).reshape(info["shape"])


def with_layout(x, info, layout):
    if layout == "hnd_contiguous":
        return x.contiguous()
    # Forge reshapes [B,N,H,D] projections, then transposes to logical HND.
    view = x.transpose(1, 2).contiguous().transpose(1, 2)
    if list(view.stride()) != info["source_stride"]:
        raise ValueError(f"Unexpected Forge input stride {info['source_stride']}")
    return view


def compare(torch, value, reference):
    if value.dtype != reference.dtype or value.shape != reference.shape:
        raise ValueError("Unexpected output shape or dtype")
    integer = {1: torch.int8, 2: torch.int16, 4: torch.int32}[value.element_size()]
    bad = value.contiguous().view(integer) != reference.contiguous().view(integer)
    return dict(elements=value.numel(), differing=bad.sum().item())


def measure(torch, fn, warmup, hot):
    """CUDA event intervals include launch gaps. Exclude JIT, input copies and validation."""
    stream = torch.cuda.current_stream()
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
             for _ in range(warmup + hot)]
    # Create all event handles before measurements to avoid lazy initialization.
    for start, end in pairs:
        start.record(stream)
        end.record(stream)
    stream.synchronize()
    for start, end in pairs:
        start.record(stream)
        result = fn()
        end.record(stream)
    stream.synchronize()
    values = [start.elapsed_time(end) for start, end in pairs]
    return dict(warmup_ms=values[:warmup], hot_ms=values[warmup:],
                stats_ms=statistics_row(values[warmup:])), result


def benchmark(torch, sage, folder, trace, layout, args):
    info = trace["tensors"]
    quant_names = ("k_mean", "q_int8", "k_int8", "v_fp8", "q_scale", "k_scale", "v_scale")
    tensors = {key: raw_tensor(folder, key, info[key], torch).cuda()
               for key in ("q", "k", "v", "out", *quant_names)}
    q, k, v = (with_layout(tensors[key], info[key], layout) for key in "qkv")
    params = trace["ops"][probe_sage.KERNEL]
    limit = trace["ops"][probe_sage.V_QUANT][1]
    _, namespace, _ = probe_sage.KERNEL.split(".")
    kernel = getattr(torch.ops.sageattention_qattn_sm89, namespace).default

    def total():
        return sage.sageattn(q, k, v, tensor_layout="HND", is_causal=False, attn_mask=None)

    def quantize():
        km = k.mean(dim=2, keepdim=True)
        qi, qs, ki, ks = sage.core.per_thread_int8_triton(
            q, k, km, tensor_layout="HND", BLKQ=128, WARPQ=32, BLKK=64, WARPK=64,
        )
        vf, vs, _ = sage.core.per_channel_fp8(v, tensor_layout="HND", scale_max=limit, smooth_v=False)
        return km, qi, ki, vf, qs, ks, vs

    # Validate an untimed first run and the last measured invocation. Feed
    # only freshly computed quantization to the isolated fused kernel.
    checks = {"total_before": compare(torch, total(), tensors["out"])}
    quant = quantize()
    _, qi, ki, vf, qs, ks, vs = quant
    output = torch.full_like(tensors["out"], float("nan"))

    def fused():
        kernel(qi, ki, vf, output, qs, ks, vs, *params)
        return output

    def check_quant(tag, data):
        for name, value in zip(quant_names, data, strict=True):
            checks[f"{name}_{tag}"] = compare(torch, value, tensors[name])

    check_quant("before", quant)
    checks["fused_before"] = compare(torch, fused(), tensors["out"])
    phases = {}
    for name, fn in (("total", total), ("quantize", quantize), ("fused", fused)):
        phases[name], last = measure(torch, fn, args.warmup, args.hot)
        if name == "quantize":
            check_quant("after", last)
        else:
            checks[name + "_after"] = compare(torch, last, tensors["out"])
    return dict(layout=layout, cfg=trace["cfg"], kernel_args=params, scale_max=limit,
                strides={key: list(t.stride()) for key, t in zip("qkv", (q, k, v))},
                shapes={key: list(t.shape) for key, t in zip("qkv", (q, k, v))},
                checks=checks, passed=all(not item["differing"] for item in checks.values()),
                phases=phases)


def run(args, meta, info, report):
    import torch
    import triton
    import sageattention

    if (str(torch.__version__) != meta["torch"] or torch.version.cuda != meta["cuda"]
            or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9)
            or not sageattention.core.SM89_ENABLED):
        raise ValueError("Expected the captured Torch/CUDA build and an enabled SM89 kernel")
    report.update(torch=str(torch.__version__), cuda=torch.version.cuda, triton=triton.__version__,
                  gpu=torch.cuda.get_device_name(), sm=torch.cuda.get_device_capability())
    report["cases"] = {}
    with torch.inference_mode():
        for kind in ("self", "cross"):
            path = args.capture / "diag/sage" / kind
            cases = report["cases"][kind] = {}
            for layout in ("forge_nhd_strides", "hnd_contiguous"):
                row = benchmark(torch, sageattention, path, info["traces"][kind], layout, args)
                cases[layout] = row
                median = {k: v["stats_ms"]["median"] for k, v in row["phases"].items()}
                print(kind, layout, "exact", row["passed"], "median_ms", median, flush=True)
            cases["hnd_minus_forge_median_ms"] = {
                phase: (cases["hnd_contiguous"]["phases"][phase]["stats_ms"]["median"]
                        - cases["forge_nhd_strides"]["phases"][phase]["stats_ms"]["median"])
                for phase in ("total", "quantize", "fused")
            }
    return all(c[layout]["passed"] for c in report["cases"].values()
               for layout in ("forge_nhd_strides", "hnd_contiguous"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="Complete Forge --sage capture")
    parser.add_argument("--out", required=True, type=Path, help="New directory for caches and report.json")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--hot", type=int, default=20)
    args = parser.parse_args()
    if not sys.flags.isolated or not sys.dont_write_bytecode or sys.byteorder != "little":
        parser.error("Run with the little-endian Forge interpreter -I -B")
    if not (1 <= args.warmup <= 10000 and 1 <= args.hot <= 10000):
        parser.error("Expected positive sample counts up to 10000")
    args.capture, args.out = args.capture.resolve(strict=True), args.out.resolve()
    meta = json.loads((args.capture / "manifest.json").read_bytes())
    cache = isolate(args.out, Path(meta["args"]["forge"]).resolve(), args.capture)
    report = dict(capture=str(args.capture), warmup=args.warmup, hot=args.hot, cache=cache,
                  timing="CUDA events on fixed resident HND inputs, including stream launch gaps",
                  kernel=probe_sage.KERNEL, passed=False)
    try:
        info, report["reference"] = preflight(args.capture, meta)
        report["passed"] = run(args, meta, info, report)
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        write(args.out / "report.json", report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
