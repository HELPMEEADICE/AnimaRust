"""Check first-layer Qwen causal GQA from a forge_precision.py capture.

By default only the first query is checked on CPU. With --gpu, compare the
entire CUDA output bitwise with Forge and PyTorch efficient attention. The
optional prefix sweep uses fixed Q/K/V, without running the model or sampler.
"""

import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "kernels/cuda/sdpa.cu"
REFERENCE = HERE.parent / "artifacts/mp-forge/long-fp16-3-dpmpp-2m"
HEADS, KV, DIM = 16, 8, 128
# Forge backend/operations.py changes its masked GQA dispatch at 128K Q elements.
MIN_ROWS = 131_072 // (HEADS * DIM)
PREFIXES = (64, 65, 79, 127, 128, 129, 193, 255, 256, 257, 384, 511, 512, 513)


def load_capture(root, manifest):
    shape = manifest["shapes"]["qwen_ids"]
    if (not isinstance(shape, list) or len(shape) != 2 or shape[0] != 1
            or type(shape[1]) is not int or not 0 < shape[1] * HEADS * DIM < 2**31):
        raise ValueError("Expected one Qwen sequence within the kernel's signed index range")
    if manifest["attention"]["qwen"] != "attention_pytorch":
        raise ValueError("Expected a Forge PyTorch attention capture")
    n = shape[1]
    diag = root / "diag"
    info = json.loads((diag / "tensors.json").read_bytes())

    def read(name, heads):
        key = "qwen." + name
        shape = [1, n, heads * DIM] if name == "sdpa" else [1, n, heads, DIM]
        if info["dtypes"][key] != "torch.float32" or info["shapes"][key] != shape:
            raise ValueError(f"{key}: expected FP32 with shape {shape}")
        path = diag / (key + ".bin")
        if path.stat().st_size != n * heads * DIM * 4:
            raise ValueError(f"{key}: incorrect file length")
        tensor = np.fromfile(path, "<f4").reshape(1, n, heads, DIM)
        if not np.isfinite(tensor).all():
            raise ValueError(f"{key}: non-finite input")
        return tensor

    return read("q", HEADS), read("k", KV), read("v", KV), read("sdpa", HEADS)


def first_row(v, captured):
    """With one visible key, softmax is exactly one. Test both V reductions."""
    raw = v[0, 0].repeat(HEADS // KV, axis=0)
    mask = np.uint32(0xffffe000)
    high = (raw.view("<u4") & mask).view("<f4")
    low = (((raw - high).view("<u4") + 4096) & mask).view("<f4")
    target = captured[0, 0].view("<u4")
    expected = "compensated" if v.shape[1] >= MIN_ROWS else "raw"
    counts = {
        "raw": int(np.count_nonzero(raw.view("<u4") != target)),
        "compensated": int(np.count_nonzero((high + low).view("<u4") != target)),
    }
    return dict(expected=expected, differing=counts, elements=raw.size, passed=counts[expected] == 0)


def launch(driver, kernel, q, k, v):
    import torch
    from check_sdpa import check

    n = q.shape[1]
    if (not MIN_ROWS <= n or n * HEADS * DIM >= 2**31
            or q.shape != (1, n, HEADS, DIM) or k.shape != (1, n, KV, DIM) or v.shape != k.shape):
        raise ValueError("Invalid causal GQA kernel dimensions")
    if any(t.dtype != torch.float32 or not t.is_contiguous() or not t.is_cuda
           or t.get_device() != torch.cuda.current_device() for t in (q, k, v)):
        raise ValueError("Expected contiguous FP32 inputs on the current CUDA device")

    # Match sdpa_causal128's compact [sequence,heads,128] layout. Keep the
    # tensors and seven argument pointers alive until this stream completes.
    out = torch.full_like(q, float("nan"))
    args = [ct.c_void_p(x.data_ptr()) for x in (q, k, v, out)]
    args.extend(ct.c_int(x) for x in (n, HEADS, KV))
    params = (ct.c_void_p * len(args))(*(ct.addressof(x) for x in args))
    blocks = (((n + 15) // 16) * HEADS + 3) // 4
    stream = torch.cuda.current_stream()
    check(
        driver.cuLaunchKernel(
            kernel, blocks, 1, 1, 128, 1, 1, 0, ct.c_void_p(stream.cuda_stream), params, None
        ),
        "cuLaunchKernel",
    )
    stream.synchronize()
    return out


def efficient(q, k, v):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    # Reproduce Forge's additive causal mask and explicit K/V expansion.
    n = q.shape[1]
    mask = torch.full((1, 1, n, n), torch.finfo(q.dtype).min / 4, dtype=q.dtype, device=q.device)
    q, k, v = (t.transpose(1, 2).contiguous() for t in (q, k, v))
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k.repeat_interleave(HEADS // KV, 1), v.repeat_interleave(HEADS // KV, 1),
            attn_mask=mask.triu_(1),
        )
    return out.transpose(1, 2).contiguous()


def compare(label, actual, expected):
    import torch

    if actual.shape != expected.shape or not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise ValueError(f"{label}: mismatched shapes, non-finite data or incomplete kernel output")
    bad = actual.view(torch.int32) != expected.view(torch.int32)
    rows = bad.any(dim=(-1, -2)).flatten().nonzero().flatten()
    return dict(comparison=label, length=actual.shape[1], elements=actual.numel(),
                differing=bad.sum().item(), first_rows=rows[:6].tolist(),
                max_abs=(actual.double() - expected.double()).abs().max().item())


def gpu_checks(tensors, source, sweep):
    # -I excludes the script directory. Keep CPU checks independent of torch.
    sys.path.insert(0, str(HERE))
    import torch
    from check_sdpa import check, compile_kernel

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        raise ValueError("The compensated kernel requires CUDA SM80+")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    code = source.read_bytes()
    cases = []
    with torch.inference_mode():
        q, k, v, captured = (torch.from_numpy(t).cuda() for t in tensors)
        n = q.shape[1]
        lengths = [n] + ([m for m in PREFIXES if m < n] if sweep else [])
        driver, module = compile_kernel(code)
        try:
            kernel = ct.c_void_p()
            check(driver.cuModuleGetFunction(ct.byref(kernel), module, b"sdpa_causal128"), "cuModuleGetFunction")
            for m in lengths:
                inputs = [t[:, :m].contiguous() for t in (q, k, v)]
                actual = launch(driver, kernel, *inputs)
                reference = efficient(*inputs)
                if m == n:
                    cases.append(compare("CUDA vs Forge", actual, captured))
                    cases.append(compare("efficient vs Forge", reference, captured))
                cases.append(compare("CUDA vs efficient", actual, reference))
        finally:
            check(driver.cuModuleUnload(module), "cuModuleUnload")
    return dict(device=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                source=str(source), source_sha256=hashlib.sha256(code).hexdigest(), cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", type=Path, default=REFERENCE, help="Forge capture directory")
    parser.add_argument("--gpu", action="store_true", help="Also check full-length compensated CUDA GQA")
    parser.add_argument("--sweep", action="store_true", help="Also check CUDA prefixes around tile boundaries")
    parser.add_argument("--source", type=Path, default=SOURCE, help="CUDA sdpa.cu to compile")
    args = parser.parse_args()
    if not sys.dont_write_bytecode:
        parser.error("Run with python -I -B")
    if args.sweep and not args.gpu:
        parser.error("--sweep requires --gpu")
    root = args.ref.resolve()
    manifest = (root / "manifest.json").read_bytes()
    tensors = load_capture(root, json.loads(manifest))
    n = tensors[0].shape[1]
    report = dict(reference=str(root), manifest_sha256=hashlib.sha256(manifest).hexdigest(),
                  length=n, first_row=first_row(tensors[2], tensors[3]))
    passed = report["first_row"]["passed"]
    if args.gpu:
        if n < MIN_ROWS:
            parser.error(f"--gpu requires at least {MIN_ROWS} Qwen tokens")
        report["gpu"] = gpu_checks(tensors, args.source.resolve(), args.sweep)
        passed &= all(case["differing"] == 0 for case in report["gpu"]["cases"])
    report["passed"] = passed
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
