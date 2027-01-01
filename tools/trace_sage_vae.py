"""Trace the installed Forge default BF16 Wan decoder, using only step12 as input.

Use the Forge interpreter with -I -B. The source is the locked 512² DPM++ 2M
capture or, with --large, an independently locked full-network capture.
The hooks neither return replacement values nor replay any tensor
into the model. All later convolutions are independent diagnostic replays.
Raw little-endian HWC files match the CUDA decoder's pixel-major layout.
"""

import argparse
from collections import Counter
from contextlib import contextmanager
from fnmatch import fnmatchcase
import hashlib
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_sage_shapes import exact, read
from forge_bench import FILES, NEGATIVE, PROMPT, isolate
from precision_bench import sha256, write


# Shared by mp-forge/default, mp-forge/sage-sm89-01 and mp/large/bf16-block-01.
DIGESTS = {
    "step12.bin": "6f8c315ac87569ccee3b4ebf2b9b0b85341658e7d9af2720dacf3ae68befd2cd",
    "diag/vae.input.bin": "c4cabc10f060ac9b3b9d12ab0ff007d802c2bd2248e73c1de6215fa317853100",
    "vae.bin": "e24fe5f46e6b471a29ec947d1ce75c8af5c6dda8c5b47c48e89435cc5c79cd35",
    "weights": "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f",
}
# Independent Forge captures only. Never derive these pins from the input
# being checked or from native decoder output. Missing pins fail closed.
LARGE_DIGESTS = {
    (768, 768): {
        "step12.bin": "7bb5c7b9bdd260662953122315cc738a180254b0935b1860c3baf302077e03e5",
        "diag/vae.input.bin": "167661b6fdaea7a5bdf18f3e627ce904328aecd3dd150e4d9da7befc1986240d",
        "vae.bin": "352b6e759a0227da34e41e18a7637f55d622c71cc03acdca334ba25dfd8dd8e3",
        "rgb.bin": "d7d621b4dc3eafbe5898ba761c3f16bcf6120fb2cc208ebcdd71a0b52f72c07d",
    },
    (1024, 1024): {
        "step12.bin": "8fce845ad989499f54011a14c166bb4c32de6c55ecf3dcb0e0485267d5e04b8d",
        "diag/vae.input.bin": "d05b2fbcc068db6342497194542eed27a8f5d706132a2d69fac12649faa539f7",
        "vae.bin": "c5f5e422312489e067cf36dd226e0f6d08fc59ca62e95518ab56ae84e73d4b08",
        "rgb.bin": "2433102ca2d135a90ed5a491d0ff8c9fea980c877d0ae0ff49d96b65761b6433",
    },
    (832, 1216): {
        "step12.bin": "517fac789823ae8ea422a0cbfa650ed37e1ee39e03779b206d5efe7c4e7fb3f8",
        "diag/vae.input.bin": "34ffbab324237b58e987124acb21053c5e5d7d5d6ff38439e598ff5da0a1718b",
        "vae.bin": "c4ac8cce85938baabac91680f14fe55a09f1e44279467b132000b603eedd151d",
        "rgb.bin": "fe5a37547db5b49d49c6acb60afd3dd9e903a7320a73d17adc8e145ade2da71f",
    },
    (1216, 832): {
        "step12.bin": "558417f308767fd1d4a44dce66b0d3f102346029b2873b48fe7c32bfc8f95afd",
        "diag/vae.input.bin": "6c9ababc2f7d864744cd38684cbd33407862adcc961dc092cf4b0c4f837fc3a8",
        "vae.bin": "69f837f5d9c19e9fd820e6b7314d038d7a79a22dbe8f00bd32b91bc9d22134c0",
        "rgb.bin": "e1cf986073aee0ff4c2181cb855bacf66143e5e9932b2d8bfe99c17e097e124a",
    },
}
LARGE_FILES = ("step12.bin", "diag/vae.input.bin", "vae.bin", "rgb.bin")
# Standard model and Qwen3 from the independently hashed A57 benchmark.
LARGE_WEIGHTS = ("bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e",
                 "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba",
                 DIGESTS["weights"])
SOURCES = ("backend/nn/wan_vae.py", "backend/attention.py", "backend/operations.py",
           "backend/nn/_wan_cache.py", "backend/patcher/vae.py", "backend/nn/_vae.py",
           "backend/diffusion_engine/base.py", "modules/processing.py",
           "modules_forge/packages/huggingface_guess/latent.py")
# Includes _wan_cache.py, whose strip geometry is checked in check_sage_vae.
LARGE_SOURCES = dict(zip(SOURCES, (
    "c0aae41dee3be552c377b52563e093f8e9d423f6a5233ca67338f1c717c4e30d",
    "ee82b9222da000f3893ca6b9c2cfe16fac6d2da017cfddbc34dfc04436431814",
    "5cda268f41dc632998ea3c7924cf134b72c979389cf2fac060fbce38aacda292",
    "0c9fc27876c4549e14d3d9e58bf2460c60c38d2136abc6caa06a1bd62c2e5a51",
    "ef7d5a629672148dac0af83e922038017f8c3bf73c4eed4d5b5ca441bffe63e8",
    "b3bf16b8868bf8e7ef035a8688cf6333b13c9406d0df1d5336382df2e1830a91",
    "7e09530907e2201209601cb5eb6c04a98ef4dd57e7b04cfa69400b2c72207ff8",
    "bcb9154478cd2df26f457f087e10b82d21c36fb61ed6c63f2a0bf8c368e2754f",
    "486f96960b7a935813375fe6cf0936fdcc1110fa0a64cb88ff6690d489b9c8ff",
), strict=True))
LATENT = [1, 16, 1, 64, 64]
NORM = "decoder.middle.0.residual.0"
ACT = "decoder.middle.0.residual.1"
CONVS = ("conv2", "decoder.conv1", "decoder.middle.0.residual.2",
         "decoder.middle.1.to_qkv", "decoder.middle.1.proj")
DEFAULT_SAVE = ("conv2.in", "conv2", "decoder.conv1", "decoder.middle.0*",
                "decoder.middle.1*", "decoder")


def large_source(reference, meta, sources):
    """Authenticate the independent seeded full-network trace before decoding."""
    import sage_matrix

    a = meta["args"]
    exact("large VAE prompt", [a["prompt"], a["negative"]], [PROMPT, NEGATIVE])
    exact("large VAE sources", sources, LARGE_SOURCES)
    # command validates CPU seed, CFG, solver and SM89 dispatch settings. It
    # only builds an argument list and cannot run either inference engine.
    sage_matrix.command(None, reference, meta, large=True)
    weights = dict(zip(meta["models"], LARGE_WEIGHTS, strict=True))
    checks = sage_matrix.preflight(reference, meta, dict(files=meta["models"], sha256=weights), {})
    exact("standard 28-block capture", checks["dit_blocks"], 28)
    exact("large VAE source nodes", checks["nodes"], 55)
    return dict(resolution=[a["width"], a["height"]], model_sha256=checks["model_sha256"],
                capture_sha256=checks["files_sha256"], rgb_sha256=meta["rgb_sha256"])


def verify_source(reference, forge, *, large=False):
    if sys.byteorder != "little":
        raise ValueError("Expected a little-endian host")
    meta, digest = read(reference / "manifest.json")
    diag, diag_digest = read(reference / "diag/tensors.json")
    config = meta["args"]
    files = [str(forge / "models" / path) for path in FILES]
    w, h = config["width"], config["height"]
    if large:
        pins = LARGE_DIGESTS.get((w, h), {})
        if set(pins) != set(LARGE_FILES):
            raise ValueError(f"No complete independent large Forge digests for {w}x{h}")
        digests = dict(pins, weights=DIGESTS["weights"])
        latent = [1, 16, 1, h//8, w//8]
    else:
        exact("locked 512x512 resolution", [w, h], [512, 512])
        digests, latent = DIGESTS, LATENT
    if (meta["profile"] != "default" or meta["sm"] != [8, 9] or meta["engine"] != "Anima"
            or meta.get("step_inputs_sha256") or config.get("serial") or config.get("lora")
            or meta["attention"]["vae"] != "pytorch_attention_vae"
            or meta["precision"]["vae"] != {"torch.bfloat16": 126892531}
            or Path(config["forge"]).resolve() != forge or meta["models"] != files
            or [config[k] for k in ("model", "text_encoder", "vae")] != files
            or (config["steps"], config["sampler"], config["scheduler"], config["seed"])
            != (12, "dpmpp-2m", "normal", 1234)
            or meta["shapes"]["step12"] != latent or meta["shapes"]["vae"] != [h, w, 3]
            or diag["shapes"]["vae.input"] != latent
            or [diag["dtypes"][k] for k in ("step12", "vae.input", "vae")]
            != ["torch.float32", "torch.bfloat16", "torch.bfloat16"]):
        raise ValueError("Expected the original Forge default single-frame BF16 capture")
    for name, expected in digests.items():
        path = Path(files[2]) if name == "weights" else reference / name
        if sha256(path) != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")
    sources = {name: sha256(forge / name) for name in SOURCES}
    for name, actual in sources.items():
        if (name in meta["sources"] or name in SOURCES[:3]) and meta["sources"].get(name) != actual:
            raise ValueError(f"Forge source differs from capture: {name}")
    source = dict(reference=str(reference), manifest_sha256=digest,
                  tensors_sha256=diag_digest, files=digests, sources=sources)
    if large:
        source.update(large_source(reference, meta, sources))
        for name in ("manifest.json", "step12.bin", "vae.bin", "rgb.bin"):
            expected = digest if name == "manifest.json" else digests[name]
            exact(f"large source {name}", source["capture_sha256"][name], expected)
    return meta, source


def check_runtime(runtime, meta, *, large):
    fields = ("gpu", "torch", "cuda", "precision", "attention", "cudnn_allow_tf32",
              "allow_bf16_reduced_precision_reduction")
    if large:
        fields += ("sm", "engine", "profile", "flags", "models", "packed_parameters", "rng",
                   "allow_tf32", "allow_fp16_accumulation", "allow_fp16_reduced_precision_reduction",
                   "allow_fp16_bf16_reduction_math_sdp")
    for key in fields:
        exact(f"runtime {key}", runtime[key], meta[key])


def widen(words):
    return (words.astype("<u4") << 16).view("<f4")


def bf16(x):
    """Round finite FP32 to nearest, ties to even, returning the raw bits."""
    u = np.asarray(x, dtype="<f4").view("<u4")
    return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype("<u2")


def compare(a, b):
    if a.shape != b.shape or a.dtype != np.uint16 or b.dtype != np.uint16 or not a.size:
        raise ValueError("Expected two BF16 word arrays of identical nonempty shape")
    delta = widen(a) - widen(b)
    if not np.isfinite(delta).all():
        raise ValueError("Non-finite values in BF16 comparison")
    return dict(elements=a.size, differing=int(np.count_nonzero(a != b)),
                max_abs=float(np.abs(delta).max()))


def norm_candidates(words):
    """Emulate two FP32 reductions on the same BF16 samples. BF16 squares
    here fit exactly in FP32. ATen's observed reduce_kernel<128,4> uses
    four y lanes and four accumulators per lane for channel-major input.
    """
    x = widen(words)
    if x.shape[-1] not in (96, 192, 384):
        raise ValueError("Unexpected Wan channel count")
    sq = x * x

    def sums(n):
        a = np.zeros((*sq.shape[:-1], n), "<f4")
        for i in range(0, x.shape[-1], n):
            a += sq[..., i:i+n]
        return a

    a = sums(16)
    v = ((a[..., :4] + a[..., 4:8]) + a[..., 8:12]) + a[..., 12:]
    aten = (v[..., 0] + v[..., 2]) + (v[..., 1] + v[..., 3])
    v = sums(32)
    for half in (16, 8, 4, 2, 1):
        v = v[..., :half] + v[..., half:]
    return dict(aten_4x4=bf16(np.sqrt(aten[..., None])), warp32=bf16(np.sqrt(v)))


def analyze_norm(data, gamma):
    x = data["decoder.conv1"]
    den = data[NORM + ".norm"]
    div = data[NORM + ".div"]
    scale = data[NORM + ".scale"]
    gain = np.sqrt(np.float32(x.shape[-1]))
    a = widen(data[NORM])
    # Host expf is a diagnostic approximation, not an oracle for CUDA expf.
    with np.errstate(over="ignore"):
        silu = bf16(a / (np.float32(1) + np.exp(-a)))
    return {
        **{k: compare(den, v) for k, v in norm_candidates(x).items()},
        "divide": compare(div, bf16(widen(x) / widen(data[NORM + ".clamp"]))),
        "fp32_scale": compare(scale, bf16(widen(div) * gain)),
        "bf16_scale": compare(scale, bf16(widen(div) * widen(bf16(gain)))),
        "gamma": compare(data[NORM + ".gamma"], bf16(widen(scale) * widen(gamma))),
        "plus_zero": compare(data[NORM], data[NORM + ".gamma"]),
        "silu_host_exp": compare(data[ACT], silu),
    }


def host(t):
    import torch

    if t.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"Unexpected dtype {t.dtype}")
    raw = t.detach().cpu().contiguous()
    return raw.view(torch.uint16).numpy() if t.dtype == torch.bfloat16 else raw.numpy()


def hwc(x):
    if (x.ndim not in (4, 5) or x.shape[0] != 1 or (x.ndim == 5 and x.shape[2] != 1)
            or not x.size or x.dtype not in (np.uint16, np.float32)):
        raise ValueError("Expected a single BF16 or FP32 NCHW/NCTHW frame")
    if x.dtype == np.uint16:
        if ((x & 0x7f80) == 0x7f80).any():
            raise ValueError("Non-finite BF16 activation")
    elif not np.isfinite(x).all():
        raise ValueError("Non-finite FP32 activation")
    return np.ascontiguousarray(x.reshape(x.shape[1], *x.shape[-2:]).transpose(1, 2, 0))


class Recorder:
    def __init__(self, out, selectors, digests=None):
        self.out, self.selectors = out, selectors
        self.digests = DIGESTS if digests is None else digests
        self.nodes = {}
        self.counts = Counter()
        self.norm = {}
        self.convs = {}
        self.stack = []

    def save(self, name, tensor, op):
        # Copy now: strip_residual can later add into the same tensor.
        raw = host(tensor)
        array = hwc(raw)
        self.counts[name] += 1
        index = self.counts[name]
        key = name if index == 1 else f"{name}.call{index}"
        if key in self.nodes:
            raise ValueError(f"Duplicate activation: {key}")
        info = dict(name=name, call=index, op=op, shape=list(array.shape), layout="HWC",
                    dtype="bfloat16" if raw.dtype == np.uint16 else "float32",
                    source_shape=list(raw.shape), source_stride=list(tensor.stride()),
                    source_sha256=hashlib.sha256(raw).hexdigest(),
                    bytes=array.nbytes, sha256=hashlib.sha256(array).hexdigest())
        if any(fnmatchcase(key, p) for p in self.selectors):
            info["file"] = key + ".bin"
            with (self.out / info["file"]).open("xb") as file:
                file.write(array)
        if key in ("conv2.in", "decoder"):
            expected = "diag/vae.input.bin" if key == "conv2.in" else "vae.bin"
            check = raw if key == "conv2.in" else array
            if raw.dtype != np.uint16 or hashlib.sha256(widen(check)).hexdigest() != self.digests[expected]:
                raise ValueError(f"Live Forge trace differs from {expected}")
        if key in ("decoder.conv1", ACT, NORM) or key.startswith(NORM + "."):
            self.norm[key] = array
        self.nodes[key] = info

    def hooks(self, name):
        def before(module, inputs):
            self.stack.append(name)
            if name in ("conv2", "decoder.middle.1.proj"):
                self.save(name + ".in", inputs[0], "input")

        def after(module, inputs, output):
            if self.stack.pop() != name:
                raise ValueError("Unbalanced Wan hooks")
            if name == "decoder":
                if not isinstance(output, (list, tuple)) or len(output) != 1:
                    raise ValueError("Expected one decoded frame")
                output = output[0]
            self.save(name, output, type(module).__name__)
            if name in CONVS:
                tensors = (inputs[0], module.weight, module.bias, output)
                self.convs[name] = tuple(t.detach().to(device=output.device, copy=True) for t in tensors)
            if name == NORM:
                self.gamma = host(module.gamma).reshape(-1)

        return before, after

    @contextmanager
    def observe(self, vae):
        from torch.utils._python_dispatch import TorchDispatchMode

        recorder = self

        class NormOps(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                result = func(*args, **(kwargs or {}))
                if recorder.stack and recorder.stack[-1] == NORM:
                    op = str(func)
                    part = {
                        "aten.linalg_vector_norm.default": "norm",
                        "aten.clamp_min.default": "clamp",
                        "aten.div.Tensor": "div",
                        "aten.mul.Tensor": "gamma" if hasattr(args[1], "shape") else "scale",
                        "aten.add.Tensor": "add",
                    }.get(op) if len(args) > 1 else None
                    if part:
                        recorder.save(NORM + "." + part, result, op)
                return result

        handles = []
        try:
            for name, module in vae.named_modules():
                if name in ("conv2", "decoder") or name.startswith("decoder."):
                    before, after = self.hooks(name)
                    handles.append(module.register_forward_pre_hook(before))
                    handles.append(module.register_forward_hook(after))
            with NormOps():
                yield
        finally:
            for handle in handles:
                handle.remove()

    def finish(self):
        required = ["conv2.in", "decoder", "decoder.middle.1.proj.in", ACT, NORM, *CONVS]
        required.extend(NORM + "." + k for k in ("norm", "clamp", "div", "scale", "gamma", "add"))
        required.extend(f"decoder.middle.{i}" for i in range(3))
        required.extend(f"decoder.upsamples.{i}" for i in range(15))
        if (self.stack or any(self.counts[k] != 1 for k in required)
                or any(not self.counts[f"decoder.head.{i}"] for i in range(3))):
            raise ValueError("Incomplete or repeated Wan decoder trace")
        for pattern in self.selectors:
            if not any(fnmatchcase(k, pattern) for k in self.nodes):
                raise ValueError(f"No such activation: {pattern}")
        return analyze_norm(self.norm, self.gamma)


def convolution_orders(a, channels):
    """Permute both operands identically. These are alternate accumulation
    orders, not claims about the internal implementation of cuDNN.
    """
    if a.ndim != 2 or a.shape[1] != 9 * channels:
        raise ValueError("Expected an RSC-packed 3x3 operand")
    for tile in (8, 16, 32, 64, 128):
        if channels > tile and channels % tile == 0:
            blocked = a.reshape(len(a), 9, channels // tile, tile).transpose(1, 2)
            yield f"c{tile}_rs", blocked.reshape_as(a)
    yield "reverse_rs", a.reshape(len(a), 9, channels).flip(1).reshape_as(a)


def replay_conv(tensors, spatial):
    """Only after the live decode. Compare the live convolution with separate
    bias and FP32-output GEMM candidates using the CUDA decoder's RSC order.
    """
    import torch
    import torch.nn.functional as F

    x, w, b, y = tensors
    if any(not t.is_cuda or t.dtype != torch.bfloat16 for t in tensors):
        raise ValueError("Expected live CUDA BF16 convolutions")
    if w.ndim == 5:
        x, w, y = x.squeeze(2), w[:, :, -1], y.squeeze(2)
    n, c, r, s = w.shape
    if r != s or r not in (1, 3) or list(x.shape) != [1, c, *spatial] or list(y.shape) != [1, n, *spatial]:
        raise ValueError("Unexpected first-stage convolution shape")
    conv = F.conv2d(x, w, b, padding=r // 2)
    base = F.conv2d(x, w, None, padding=r // 2)
    col = F.pad(x, (1, 1, 1, 1)) if r == 3 else x
    col = col.unfold(2, r, 1).unfold(3, r, 1).permute(0, 2, 3, 4, 5, 1)
    col = col.reshape(spatial[0] * spatial[1], -1).contiguous()
    weight = w.permute(0, 2, 3, 1).reshape(n, -1).contiguous()
    acc = torch.mm(col, weight.T, out_dtype=torch.float32)
    early = acc.bfloat16() + b
    late = (acc + b.float()).bfloat16()
    live = hwc(host(y)).reshape(-1, n)
    unbiased = hwc(host(base)).reshape(-1, n)
    orders = {}
    if r == 3:
        for (name, cols), (_, kernel) in zip(convolution_orders(col, c),
                                               convolution_orders(weight, c), strict=True):
            product = torch.mm(cols, kernel.T, out_dtype=torch.float32).bfloat16()
            orders[name] = dict(no_bias=compare(unbiased, host(product)),
                                with_bias=compare(live, host(product + b)))
    return dict(
        weight=list(w.shape),
        replay=compare(live, hwc(host(conv)).reshape(-1, n)),
        conv_round_then_bias=compare(live, hwc(host(base + b[None, :, None, None])).reshape(-1, n)),
        gemm_vs_conv_no_bias=compare(unbiased, host(acc.bfloat16())),
        gemm_round_then_bias=compare(live, host(early)),
        gemm_bias_then_round=compare(live, host(late)),
        between_orders=compare(host(early), host(late)),
        alternative_orders=orders,
    )


def worker(args, meta, source):
    from forge_precision import load

    root = Path.cwd()
    if root.parent != args.out or not root.name.startswith("tmp"):
        raise ValueError("Run only through the isolated launcher")
    for key in ("TRITON_HOME", "TRITON_CACHE_DIR", "TRITON_DUMP_DIR", "TRITON_OVERRIDE_DIR",
                "TORCH_EXTENSIONS_DIR", "TORCHINDUCTOR_CACHE_DIR"):
        os.environ[key] = str(root / key)
    model, parts, runtime = load(args.forge, args.out, "default")
    from modules import processing, devices
    import torch

    check_runtime(runtime, meta, large=args.large)
    if any(sha256(root / name) != value for name, value in source["sources"].items()):
        raise ValueError("Isolated copy differs from Forge")
    raw = (args.reference / "step12.bin").read_bytes()
    if hashlib.sha256(raw).hexdigest() != source["files"]["step12.bin"]:
        raise ValueError("Latent changed after preflight")
    shape = meta["shapes"]["step12"]
    recorder = Recorder(args.out, args.save or DEFAULT_SAVE, source["files"])
    with torch.inference_mode():
        z = torch.from_numpy(np.frombuffer(raw, "<f4").copy().reshape(shape))
        with recorder.observe(parts["vae"]):
            processing.decode_latent_batch(model, z.to(devices.device),
                                           target_device=devices.cpu, check_for_nans=True)
        norm = recorder.finish()
        replay = {k: replay_conv(recorder.convs[k], shape[-2:]) for k in CONVS}
    report = dict(source=source, runtime=runtime, cudnn=torch.backends.cudnn.version(),
                  norm=norm, replay=replay, nodes=recorder.nodes, selectors=recorder.selectors)
    write(args.out / "manifest.json", report)
    write(Path("results.json"), dict(manifest_sha256=sha256(args.out / "manifest.json"),
                                     nodes=len(recorder.nodes), norm=norm, replay=replay,
                                     bytes=sum(t["bytes"] for t in recorder.nodes.values() if "file" in t)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--large", action="store_true",
                        help="Use a separately locked standard 28-block large Forge --dispatch capture")
    parser.add_argument("--forge", type=Path, help="Defaults to the original trace's installation")
    parser.add_argument("--save", action="append", help="Replace the default selections with one or more globs")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="A new directory outside the source and Forge")
    mode.add_argument("--verify-only", action="store_true", help="CPU check of original trace and VAE sources")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    for key in ("count", "solver"):
        parser.add_argument("--" + key, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.reference = args.reference.resolve(strict=True)
    if not args.forge:
        args.forge = Path(read(args.reference / "manifest.json")[0]["args"]["forge"])
    args.forge = args.forge.resolve(strict=True)
    if args.out:
        args.out = args.out.resolve()
        if (args.out.is_relative_to(args.forge.parent) or args.out.is_relative_to(args.reference)
                or (not args.worker and args.out.exists())):
            parser.error("Use a new output directory outside the reference and Forge")
    meta, source = verify_source(args.reference, args.forge, large=args.large)
    if args.verify_only:
        print("Verified source", source["manifest_sha256"])
        return
    if args.worker:
        return worker(args, meta, source)
    args.out.mkdir(parents=True, exist_ok=False)
    extra = [str(args.reference), *["--save=" + p for p in args.save or ()]]
    if args.large:
        extra.append("--large")
    isolate(args.forge, args.out, 1, False, meta["args"]["sampler"],
            worker_script=__file__, extra_args=extra)


if __name__ == "__main__":
    main()
