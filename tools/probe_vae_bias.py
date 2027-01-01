"""Observe two Forge Wan convolutions and compare FP16 bias rounding orders.

Use the isolated Forge interpreter with -I -B and the standard FP16 trace.
No candidate tensor is returned to the model. Replay the live input and last
causal kernel slice through both cuDNN and a separate FP32-output GEMM.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from forge_bench import isolate
from precision_bench import sha256, write

# Locked 512x512 DPM++ 2M / Normal, 12 steps, CPU seed 1234. Widened
# FP16 values are byte-checked as NCTHW input and HWC output respectively.
DIGESTS = {
    "step12.bin": "036ef78f21445369ad0720ca33f62eaac5d05e6719d60c589d767b51c6f48f17",
    "diag/vae.input.bin": "338b059358daf5ee6ae78939b6a1238d8be67b5941c73d3e16e1e65932109765",
    "vae.bin": "8a3a5ac947ac25e3ff1fe7494472663bf97105885c67e98c1935b052c24e45c7",
    "weights": "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f",
}


def verify(reference, forge):
    manifest = json.loads((reference / "manifest.json").read_bytes())
    args = manifest["args"]
    if (manifest["profile"] != "fp16" or Path(args["forge"]).resolve() != forge
            or (args["height"], args["width"], args["steps"]) != (512, 512, 12)
            or manifest.get("step_inputs_sha256")):
        raise ValueError("Expected the original independent Forge FP16 trace")
    for name, expected in DIGESTS.items():
        path = Path(args["vae"]) if name == "weights" else reference / name
        if sha256(path) != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")
    return args


def compare(expected, observed):
    if (expected.shape != observed.shape or expected.dtype != np.float16
            or observed.dtype != np.float16 or expected.size == 0
            or not np.isfinite(expected).all() or not np.isfinite(observed).all()):
        raise ValueError("Expected finite FP16 tensors of identical shape")
    delta = observed.astype("f8") - expected.astype("f8")
    return dict(elements=expected.size, differing=int(np.count_nonzero(
        expected.view("u2") != observed.view("u2"))), max_abs=float(np.max(np.abs(delta))),
        rmse=float(np.sqrt(np.mean(delta ** 2))))


def analyze(live, replay, no_bias, direct, acc, bias, early, late):
    """Check all GPU rounding candidates against independent host casts."""
    if (live.ndim != 2 or acc.shape != live.shape or acc.dtype != np.float32
            or bias.shape != (live.shape[1],) or bias.dtype != np.float16):
        raise ValueError("Expected FP32 [pixels,channels] and FP16 channel bias")
    rounded = acc.astype("f2")
    for name, result, check in (
            ("cuDNN + bias", direct, (no_bias.astype("f4") + bias).astype("f2")),
            ("early", early, (rounded.astype("f4") + bias).astype("f2")),
            ("late", late, (acc + bias.astype("f4")).astype("f2"))):
        if compare(check, result)["differing"]:
            raise ValueError(f"GPU/host rounding mismatch for {name}")
    return dict(
        conv2d_replay=compare(live, replay),
        conv2d_no_bias_then_half_add=compare(live, direct),
        gemm_no_bias_vs_conv2d_no_bias=compare(no_bias, rounded),
        gemm_round_then_bias=compare(live, early),
        gemm_bias_then_round=compare(live, late),
        between_orders=compare(early, late),
    )


def measure(x, w, b, y):
    import torch
    from torch.nn import functional as F

    if any(not t.is_cuda or t.dtype != torch.float16 for t in (x, w, b, y)):
        raise ValueError("Expected FP16 CUDA input, weight, bias and live output")
    n, c, _, k, _ = w.shape
    if (tuple(x.shape) != (1, 16, 1, 64, 64) or c != 16 or k not in (1, 3)
            or tuple(y.shape) != (1, n, 1, 64, 64) or b.shape != (n,)):
        raise ValueError("Unexpected single-frame convolution shape")
    # Forge backend/operations.py Conv3d._conv_forward(autopad="causal_zero").
    x, w = x.squeeze(2), w[:, :, -1]
    replay = F.conv2d(x, w, b, padding=k // 2)
    unbiased = F.conv2d(x, w, None, padding=k // 2)
    direct = unbiased + b[None, :, None, None]
    # Match the decoder's row-major (spatial offset, input channel) packing.
    col = F.unfold(x, k, padding=k // 2).reshape(c, k * k, -1)
    col = col.permute(2, 1, 0).reshape(-1, c * k * k).contiguous()
    weight = w.permute(0, 2, 3, 1).reshape(n, -1).contiguous()
    acc = torch.mm(col, weight.T, out_dtype=torch.float32)
    early = acc.half() + b
    late = (acc + b.float()).half()

    def host(t):
        return t.contiguous().cpu().numpy()

    def flat(t):
        return host(t.squeeze(0).permute(1, 2, 0).reshape(-1, n))

    return dict(weight=list(w.shape), input=list(x.shape), output=list(y.shape),
                **analyze(flat(y.squeeze(2)), flat(replay), flat(unbiased), flat(direct),
                          host(acc), host(b), host(early), host(late)))


def worker(args, config):
    from forge_precision import load

    files = [config[k] for k in ("model", "text_encoder", "vae")]
    model, parts, report = load(args.forge, args.out, "fp16", files)
    from modules import devices, processing
    import torch

    vae = parts["vae"]
    layers = {"conv2": vae.conv2, "decoder.conv1": vae.decoder.conv1}
    captures = {}
    decoded = []

    def observe(name):
        def capture(module, inputs, output):
            if name in captures:
                raise ValueError(f"Unexpected repeated layer {name}")
            # Save immediately. Downstream Wan residuals can mutate the
            # convolution output in place. Do not replace any module output.
            tensors = (inputs[0], module.weight, module.bias, output)
            if any(t.dtype != torch.float16 for t in tensors):
                raise ValueError(f"Unexpected Forge parameter or activation dtype at {name}")
            captures[name] = tuple(t.detach().to(device=output.device, copy=True) for t in tensors)
        return capture

    def observe_decode(module, inputs, output):
        decoded.append(output[0].detach().clone())

    handles = [layer.register_forward_hook(observe(name)) for name, layer in layers.items()]
    handles.append(vae.decoder.register_forward_hook(observe_decode))
    with torch.inference_mode():
        try:
            z = torch.from_numpy(np.fromfile(args.reference / "step12.bin", "<f4").reshape(1, 16, 1, 64, 64))
            processing.decode_latent_batch(model, z.to(devices.device), target_device=devices.cpu, check_for_nans=True)
        finally:
            for handle in handles:
                handle.remove()
        if len(decoded) != 1 or captures.keys() != layers.keys():
            raise ValueError("Incomplete Forge decoder capture")
        for name, value in (("diag/vae.input.bin", captures["conv2"][0]),
                            ("vae.bin", decoded[0][0, :, 0].permute(1, 2, 0))):
            raw = value.float().contiguous().cpu().numpy()
            if hashlib.sha256(raw).hexdigest() != DIGESTS[name]:
                raise ValueError(f"Live Forge trace differs from {name}")
        report["layers"] = {name: measure(*data) for name, data in captures.items()}
        report["sha256"] = DIGESTS
        report["cudnn"] = torch.backends.cudnn.version()
        write(Path("results.json"), report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="original artifacts/mp-forge/fp16 directory")
    parser.add_argument("--forge", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="fresh directory outside the reference and Forge")
    for name in ("count", "solver"):
        parser.add_argument("--" + name, help=argparse.SUPPRESS)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.reference = args.reference.resolve()
    args.forge = args.forge.resolve()
    args.out = args.out.resolve()
    if (args.out.is_relative_to(args.forge.parent) or args.out.is_relative_to(args.reference)
            or (not args.worker and args.out.exists())):
        parser.error("Use a new directory outside the reference and Forge")
    config = verify(args.reference, args.forge)
    if args.worker:
        return worker(args, config)
    args.out.mkdir(parents=True, exist_ok=False)
    isolate(args.forge, args.out, 1, False, config["sampler"],
            worker_script=__file__, extra_args=[str(args.reference)])
    result = json.loads((args.out / "results.json").read_bytes())
    if any(row["conv2d_replay"]["differing"] for row in result["layers"].values()):
        raise SystemExit("Direct cuDNN replay differs from live Forge, inspect results.json")


if __name__ == "__main__":
    main()
