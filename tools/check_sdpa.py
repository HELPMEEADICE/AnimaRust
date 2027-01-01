"""Compare the repository's CUDA SDPA kernel against PyTorch efficient attention."""

import argparse
import ctypes as ct
import ctypes.util
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch


SOURCE = Path(__file__).resolve().parents[1] / "kernels/cuda/sdpa.cu"


def check(status, operation):
    if status:
        raise RuntimeError(f"{operation} failed with status {status}")


def compile_kernel(source=None, *, compile_only=False):
    """Compile a diagnostic kernel, optionally stopping at PTX without a device."""
    if os.name == "nt":
        lib = Path(torch.__file__).parent / "lib"
        files = lib.glob("nvrtc64_*.dll")
        runtime = next((path for path in files if ".alt." not in path.name), None)
        if not runtime:
            raise RuntimeError("Expected NVRTC in the PyTorch CUDA distribution")
        # NVRTC loads this DLL by name. Preload the matching local builtins
        # without mutating PATH or the reference Python installation.
        builtins = lib / (runtime.stem.rsplit("_", 1)[0].replace("nvrtc64", "nvrtc-builtins64") + ".dll")
        if builtins.exists():
            _builtins = ct.WinDLL(str(builtins))
        rtc = ct.WinDLL(str(runtime))
    else:
        rtc = ct.CDLL(ctypes.util.find_library("nvrtc") or "libnvrtc.so")
    if source is None:
        source = SOURCE.read_bytes()
    program = ct.c_void_p()
    check(
        rtc.nvrtcCreateProgram(ct.byref(program), source, b"sdpa.cu", 0, None, None),
        "nvrtcCreateProgram",
    )
    try:
        args = (ct.c_char_p * 1)(b"--gpu-architecture=compute_80")
        size = ct.c_size_t()
        if rtc.nvrtcCompileProgram(program, len(args), args):
            check(rtc.nvrtcGetProgramLogSize(program, ct.byref(size)), "nvrtcGetProgramLogSize")
            log = ct.create_string_buffer(size.value)
            check(rtc.nvrtcGetProgramLog(program, log), "nvrtcGetProgramLog")
            raise RuntimeError(log.value.decode(errors="replace"))
        check(rtc.nvrtcGetPTXSize(program, ct.byref(size)), "nvrtcGetPTXSize")
        ptx = ct.create_string_buffer(size.value)
        check(rtc.nvrtcGetPTX(program, ptx), "nvrtcGetPTX")
    finally:
        check(rtc.nvrtcDestroyProgram(ct.byref(program)), "nvrtcDestroyProgram")

    if compile_only:
        return ptx.value
    # PyTorch owns the active context. Only this module is created/unloaded here.
    driver = ct.WinDLL("nvcuda.dll") if os.name == "nt" else ct.CDLL("libcuda.so.1")
    module = ct.c_void_p()
    check(driver.cuModuleLoadData(ct.byref(module), ptx), "cuModuleLoadData")
    return driver, module


def run_kernel(driver, module, q, k, v):
    if q.ndim != 4 or k.ndim != 4 or k.shape != v.shape:
        raise ValueError("Expected Q,K,V in [batch,heads,sequence,width] layout")
    batch, heads, m, d = q.shape
    n = k.size(2)
    if (
        batch != 1
        or k.shape != (1, heads, n, d)
        or d not in (64, 128)
        or min(heads, m, n) <= 0
        or max(m, n) * heads * d >= 2**31
    ):
        raise ValueError("Expected a single image with equal head counts and width 64 or 128")
    if any(
        x.dtype != torch.float32 or not x.is_cuda or x.get_device() != torch.cuda.current_device()
        for x in (q, k, v)
    ):
        raise ValueError("All three tensors must be FP32 on the active CUDA device")
    # Rust uses row-major [sequence,heads,width]. Bind all seven arguments by
    # address, keep the backing tensors and ctypes values alive until completion.
    inputs = [x.transpose(1, 2).contiguous() for x in (q, k, v)]
    output = torch.full_like(inputs[0], float("nan"))
    args = [ct.c_void_p(x.data_ptr()) for x in [*inputs, output]]
    args.extend(ct.c_int(i) for i in (m, n, heads))
    params = (ct.c_void_p * len(args))(*(ct.addressof(x) for x in args))
    kernel = ct.c_void_p()
    check(driver.cuModuleGetFunction(ct.byref(kernel), module, f"sdpa{d}".encode()), "cuModuleGetFunction")
    blocks = (((m + 15) // 16) * heads + 3) // 4
    stream = torch.cuda.current_stream()
    check(
        driver.cuLaunchKernel(
            kernel, blocks, 1, 1, 128, 1, 1, 0, ct.c_void_p(stream.cuda_stream), params, None
        ),
        "cuLaunchKernel",
    )
    stream.synchronize()
    return output.transpose(1, 2)


def compare(report, driver, module, label, q, k, v, captured=None):
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION):
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    if captured is not None and not torch.equal(expected.view(torch.int32), captured.view(torch.int32)):
        raise ValueError(f"{label}: capture does not match efficient attention on this device")
    actual = run_kernel(driver, module, q, k, v)
    if not torch.isfinite(expected).all() or not torch.isfinite(actual).all():
        raise ValueError(f"{label}: non-finite input or incomplete kernel output")
    diff = (expected.double() - actual.double()).abs()
    row = dict(
        case=label,
        q=list(q.shape),
        k=list(k.shape),
        elements=actual.numel(),
        differing=(actual.view(torch.int32) != expected.view(torch.int32)).sum().item(),
        max_abs=diff.max().item(),
        mean_abs=diff.mean().item(),
        rmse=diff.square().mean().sqrt().item(),
    )
    report["cases"].append(row)
    print(f"{label}: {row['differing']}/{row['elements']} differing, max {row['max_abs']:.6g}")


def real_inputs(forge, verify):
    """Observe self/cross attention in the adapter and DiT, leaving model outputs untouched."""
    import reference as ref

    original = ref.scaled_dot_product_attention
    hits = {64: 0, 128: 0}

    def observe(q, k, v, *args, **kwargs):
        result = original(q, k, v, *args, **kwargs)
        width = q.size(-1)
        if (
            width in hits
            and hits[width] < 2
            and not args
            and kwargs.get("attn_mask") is None
            and not kwargs.get("enable_gqa")
            and not kwargs.get("is_causal")
            and q.size(1) == k.size(1)
        ):
            hits[width] += 1
            name = "adapter" if width == 64 else "dit"
            verify(f"{name}-{hits[width]}", q, k, v, result)
        return result

    models = forge / "models"
    config = SimpleNamespace(
        forge=forge,
        model=models / "Stable-diffusion/anima-base-v1.0.safetensors",
        text_encoder=models / "text_encoder/qwen_3_06b_base.safetensors",
        vae=models / "VAE/qwen_image_vae.safetensors",
        shift=1.0,
        latent=None,
    )
    ref.scaled_dot_product_attention = observe
    try:
        model = ref.load_models(config)
        cond = ref.encode(model, ref.DEFAULT_PROMPT, ref.Trace(None, False))
        x = torch.randn((1, 16, 1, 64, 64), generator=torch.Generator().manual_seed(1234)).cuda()
        model.dit(x, torch.ones(1, device="cuda"), cond)
    finally:
        ref.scaled_dot_product_attention = original
    if hits != {64: 2, 128: 2}:
        raise ValueError(f"Missing model probes: {hits}")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forge", type=Path, help="also verify four live Anima attention calls")
    parser.add_argument("--report", type=Path)
    opts = parser.parse_args()
    if opts.forge and opts.report and opts.report.resolve().is_relative_to(opts.forge.resolve().parent):
        parser.error("Keep reports outside the reference installation")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        parser.error("Requires SM80+ hardware with a CUDA PyTorch installation")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    report = dict(
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        cases=[],
    )
    # Initialize the CUDA context before using the driver API.
    torch.cuda.synchronize()
    driver, module = compile_kernel()

    def verify(*args):
        compare(report, driver, module, *args)

    try:
        for d in (64, 128):
            for n in (1, 5, 7, 8, 12, 19, 29, 31, 32, 33, 53, 63, 64, 65, 97, 128, 129, 256, 512, 1024):
                rng = torch.Generator(device="cuda").manual_seed(999 + n)
                inputs = [torch.randn(1, 2, size, d, device="cuda", generator=rng) for size in (31, n, n)]
                verify(f"d{d}-k{n}", *inputs)
        if opts.forge:
            real_inputs(opts.forge, verify)
    finally:
        check(driver.cuModuleUnload(module), "cuModuleUnload")
    if opts.report:
        opts.report.parent.mkdir(parents=True, exist_ok=True)
        opts.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if any(row["differing"] for row in report["cases"]):
        raise SystemExit("Bitwise mismatch")


if __name__ == "__main__":
    main()
