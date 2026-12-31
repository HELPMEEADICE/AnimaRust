"""Independent CUDA oracle. Run only on trusted Forge sources with python -B.

Loads the installed network definitions without importing the WebUI or writing
into its installation. All scheduling, casts and trace hooks are test-only.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
from time import perf_counter
from types import SimpleNamespace

os.environ["HF_HUB_OFFLINE"] = "1"

import comfy_kitchen as ck
from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_activation
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.functional import scaled_dot_product_attention
from transformers import Qwen2Tokenizer, T5TokenizerFast
from tqdm.auto import trange

DEFAULT_PROMPT = ("masterpiece, best quality, scenery, a small red cabin beside a lake, "
                  "mountains, pine trees, blue sky, clouds, sunlight, reflection")
SOURCES = {}


def definitions(root, file, symbols, **bindings):
    # Only take named classes and functions. Top-level Forge code parses argv,
    # initializes WebUI services, and can download or rewrite tokenizer files.
    path = root / file
    source = path.read_bytes()
    SOURCES[file] = hashlib.sha256(source).hexdigest()
    tree = ast.parse(source, str(path))
    wanted = set(symbols.split())
    tree.body = [node for node in tree.body
                 if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                 and node.name in wanted]
    missing = wanted - {node.name for node in tree.body}
    if missing:
        raise RuntimeError(f"Missing definitions in {file}: {missing}")
    scope = {**globals(), **bindings}
    exec(compile(tree, str(path), "exec"), scope)
    return SimpleNamespace(**{name: scope[name] for name in wanted})


def attention_function(q, k, v, heads, mask=None, enable_gqa=False, **kwargs):
    assert q.shape[1] == heads and kwargs.get("skip_reshape")
    result = scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=enable_gqa)
    return result.transpose(1, 2).flatten(2)


def attention_function_vae(q, k, v):
    flat = [x.flatten(2).transpose(1, 2).unsqueeze(1) for x in (q, k, v)]
    return scaled_dot_product_attention(*flat).squeeze(1).transpose(1, 2).reshape_as(q)


def weights_manual_cast(layer, x):
    return layer.weight.to(x), None, torch.cuda.current_stream(x.device)


def main_stream_worker(weight, bias, stream):
    return torch.cuda.stream(stream)


def is_device_mps(device):
    return device.type == "mps"


class SingleFrameConv(nn.Conv3d):
    """Forge operations.py Conv3d, single-frame causal_zero branch."""
    def forward(self, x, autopad=None):
        if autopad != "causal_zero" or x.shape[2] != 1:
            raise ValueError("Only the one-frame inference case is supported")
        return F.conv2d(x.squeeze(2).half().float(), self.weight[:, :, -1],
                        self.bias, self.stride[1:], self.padding[1:],
                        self.dilation[1:], self.groups).unsqueeze(2)


class ReferenceConv2d(nn.Conv2d):
    def forward(self, x):
        return super().forward(x.half().float())


class ReferenceLinear(nn.Linear):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, device="meta", **kwargs)

    def forward(self, x):
        # Half multiplicands. Disable reduced-precision reductions below.
        flat = x.reshape(-1, x.shape[-1])
        if getattr(self, "group", 0):
            h = _build_hadamard(self.group, device=flat.device, dtype=torch.float32)
            rotated = _rotate_activation(flat, h, self.group)
        else:
            rotated = flat
        out = torch.mm(rotated.half(), self.weight.T, out_dtype=torch.float32)
        if self.bias is not None:
            out.add_(self.bias)
        for down, up, scale in getattr(self, "adapters", ()):
            # The low-rank update sees the original, unrotated activation.
            h = torch.mm(flat.half(), down.T, out_dtype=torch.float32)
            out.add_(torch.mm(h.half(), up.T, out_dtype=torch.float32), alpha=scale)
        return out.reshape(*x.shape[:-1], self.out_features)


def rms_norm(*args, add=False, **kwargs):
    if add:
        raise ValueError("Expected Qwen3 non-offset RMS norm")
    return nn.RMSNorm(*args, **kwargs)


def modules(root):
    utils = definitions(root, "backend/utils.py", "pad_to_patch_size")
    ops = SimpleNamespace(**{**vars(nn), "Linear": ReferenceLinear, "RMSNorm": rms_norm,
                             "Embedding": lambda *a, **kw: nn.Embedding(*a, device="meta", **kw),
                             "Conv3d": SingleFrameConv, "Conv2d": ReferenceConv2d})
    anima = definitions(
        root, "backend/nn/anima.py",
        "_fn VideoRopePosition3DEmb GPT2FeedForward SelfCrossAttention Timesteps "
        "TimestepEmbedding PatchEmbed FinalLayer Block Anima rotate_half "
        "apply_rotary_pos_emb RotaryEmbedding Attention TransformerBlock LLMAdapter",
        nn=ops, dynamic_args=SimpleNamespace(ref_latents=[]),
        pad_to_patch_size=utils.pad_to_patch_size,
    )
    llama = definitions(
        root, "backend/nn/llm/llama.py",
        "Qwen3_06BConfig precompute_freqs_cis rope_matrix apply_rope Attention MLP "
        "TransformerBlock Llama2_ BaseLlama Qwen3_06B",
        nn=ops, LLMAdapter=anima.LLMAdapter,
    )
    cache = definitions(
        root, "backend/nn/_wan_cache.py",
        "torch_cat_if_needed CausalConv3d strip_apply cached_chain strip_residual",
        ops=ops, CACHE_T=2, STRIP_ELEMS=2**24,
        memory_management=SimpleNamespace(is_device_mps=is_device_mps),
    )
    wan = definitions(
        root, "backend/nn/wan_vae.py", "RMS_norm Resample ResidualBlock AttentionBlock Decoder3d",
        nn=ops, **vars(cache),
    )
    latent = definitions(root, "modules_forge/packages/huggingface_guess/latent.py", "LatentFormat Wan21")
    tokens = definitions(
        root, "backend/text_processing/_comfy.py",
        "parse_parentheses token_weights escape_important unescape_important SDTokenizer",
        INF=99999999,
    )
    predictors = definitions(root, "backend/modules/k_prediction.py",
                             "time_snr_shift AbstractPrediction PredictionDiscreteFlow")
    wan.CausalConv3d = cache.CausalConv3d
    return anima, llama, wan, latent, tokens, predictors


def populate(module, tensors):
    # Only linear and embedding tables use meta initialization. Keep the
    # non-persistent rotary buffers, assign all parameters, then move buffers.
    state = {}
    for name, value in tensors.items():
        if name.endswith((".weight_scale", ".comfy_quant")):
            if tensors[name.rpartition(".")[0] + ".weight"].dtype not in (
                    torch.int8, torch.float8_e4m3fn, torch.float8_e5m2):
                raise ValueError(f"Unexpected quantization metadata {name}")
            continue
        node = module.get_submodule(name.rpartition(".")[0])
        dtype = torch.half if isinstance(node, ReferenceLinear) and name.endswith(".weight") else torch.float
        if value.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            stem = name.removesuffix("weight")
            descriptor = tensors.get(stem + "comfy_quant")
            if descriptor is not None:
                info = json.loads(bytes(descriptor.tolist()))
                if info != {"format": str(value.dtype).removeprefix("torch.")}:
                    raise ValueError(f"Unexpected FP8 format {name}: {info}")
            scale = tensors.get(stem + "weight_scale", torch.tensor(1.0))
            value = value.cuda().float() * scale.cuda().float().reshape(-1, 1)
        if value.dtype == torch.int8:
            info = json.loads(bytes(tensors[name.removesuffix("weight") + "comfy_quant"].tolist()))
            if info["format"] != "int8_tensorwise" or not isinstance(node, ReferenceLinear):
                raise ValueError(f"Unexpected INT8 weight {name}: {info}")
            node.group = int(info.get("convrot_groupsize", 256)) if info.get("convrot") else 0
            # Numerical oracle for the W8A16 path, not Forge dynamic W8A8.
            value = value.cuda().float() * tensors[name + "_scale"].cuda()
        state[name] = value.to(device="cuda", dtype=dtype)
    module.load_state_dict(state, strict=True, assign=True)
    return module.eval().cuda()


def attach_lora(dit, forge, spec):
    """Reference the local lora_unet_ up/down format, checking every key."""
    name, scale = spec.rsplit(":", 1)
    strength = float(scale)
    if not math.isfinite(strength):
        raise ValueError(f"Invalid LoRA strength {scale}")
    state = load_file(name)
    used = set()
    model_depth = len(dit.blocks)
    trained_depth = max(int(k.split("_")[3]) for k in state
                        if k.startswith("lora_unet_blocks_")) + 1
    if trained_depth == model_depth:
        indices = range(model_depth)
    else:
        tree = ast.parse((forge / "backend/nn/anima.py").read_bytes())
        mapping = next(ast.literal_eval(node.value) for node in tree.body
                       if isinstance(node, ast.AnnAssign) and node.target.id == "BLOCK_MAPPINGS")
        indices = mapping[trained_depth, model_depth]
    matches = 0
    for key, layer in dit.named_modules():
        if not isinstance(layer, ReferenceLinear):
            continue
        path = key.split(".")
        if path[0] == "blocks":
            path[1] = str(indices[int(path[1])])
        stem = "lora_unet_" + "_".join(path)
        down, up, alpha = [stem + part for part in (".lora_down.weight", ".lora_up.weight", ".alpha")]
        if down not in state:
            continue
        rank = state[down].shape[0]
        if state[down].shape != (rank, layer.in_features) or state[up].shape != (layer.out_features, rank):
            raise ValueError(f"Incompatible LoRA pair {stem}")
        factor = strength * (float(state.get(alpha, rank)) / rank)
        used.update([down, up, alpha])
        matches += 1
        if factor != 0:
            layer.adapters = [*getattr(layer, "adapters", ()),
                              (state[down].half().cuda(), state[up].half().cuda(), factor)]
    if not matches or state.keys() - used:
        raise ValueError(f"Unresolved LoRA keys {sorted(state.keys() - used)[:5]}")
    print(f"LoRA {Path(name).name} matched {matches} projections", flush=True)
    return matches


def gguf_layout(model):
    """Identify integrated components independently from the Rust loader."""
    from gguf import GGUFReader
    names = [t.name for t in GGUFReader(model).tensors]
    return (any(n.startswith("text_encoders.llm.") for n in names),
            any(n.startswith("first_stage_model.") for n in names))


def reference_weights(path, component):
    """Read native samples with ggml's decoder. Only this oracle expands GGUF."""
    if path.suffix.lower() != ".gguf":
        return load_file(path)
    import gguf
    reader = gguf.GGUFReader(path)
    prefixes = {"text": "text_encoders.llm.", "vae": "first_stage_model."}
    result = {}
    for t in reader.tensors:
        kind = next((k for k, prefix in prefixes.items() if t.name.startswith(prefix)), "dit")
        if kind != component:
            continue
        name = t.name.removeprefix(prefixes.get(kind, ""))
        if name in result:
            raise ValueError(f"Duplicate GGUF key {name}")
        shape = reader.fields.get("comfy.gguf.orig_shape." + t.name)
        dims = tuple(map(int, shape.contents() if shape else t.shape[::-1]))
        value = gguf.dequantize(t.data, t.tensor_type)
        result[name] = torch.from_numpy(value.reshape(dims).copy())
    if component == "vae":
        # GGUF stores at most four axes. The integrated file flattens the two
        # channel axes of the 3D convolutions. The output bias fixes their split.
        for name, value in result.items():
            if not name.endswith(".weight") or value.ndim != 4:
                continue
            bias = result[name.removesuffix("weight") + "bias"]
            if value.shape[0] != bias.numel():
                result[name] = value.reshape(bias.numel(), -1, *value.shape[1:])
    if not result:
        raise ValueError(f"Missing {component} in {path}")
    return result


def load_vae(args, wan):
    decoder = nn.Module()
    decoder.conv2 = wan.CausalConv3d(16, 16, 1)
    decoder.decoder = wan.Decoder3d(dim=96, z_dim=16, temporal_upsample=[True, True, False])
    return populate(decoder, {k: v for k, v in reference_weights(args.vae, "vae").items()
                              if k.startswith(("decoder.", "conv2."))})


def load_models(args):
    root = args.forge
    anima, llama, wan, latent, tokens, predictors = modules(root)
    if args.latent:
        return SimpleNamespace(vae=load_vae(args, wan), latent=latent.Wan21())
    config = root / "backend/huggingface/circlestone-labs/Anima"
    qtok = tokens.SDTokenizer(
        Qwen2Tokenizer.from_pretrained(config / "tokenizer", local_files_only=True),
        pad_with_end=False, has_start_token=False, has_end_token=False,
        pad_to_max_length=False, max_length=99999999, min_length=1, pad_token=151643,
    )
    ttok = tokens.SDTokenizer(
        T5TokenizerFast.from_pretrained(config / "tokenizer_2", local_files_only=True),
        pad_with_end=False, has_start_token=False, pad_to_max_length=False,
        max_length=99999999, min_length=1,
    )
    enc = reference_weights(args.text_encoder, "text")
    base = {}
    for key, value in reference_weights(args.model, "dit").items():
        key = key.removeprefix("net.").removeprefix("model.diffusion_model.")
        # 2.9B stores caches that Forge recomputes as non-persistent buffers.
        if key in {"pos_embedder.dim_spatial_range", "pos_embedder.dim_temporal_range", "pos_embedder.seq"}:
            continue
        (enc if key.startswith("llm_adapter.") else base)[key] = value
    depth = sum(key.endswith(".mlp.layer1.weight") for key in base)
    if depth not in (28, 40):
        raise ValueError(f"Unexpected DiT depth {depth}")
    te = populate(llama.Qwen3_06B({}), enc)
    del enc
    dit = populate(anima.Anima(
        in_channels=16, out_channels=16, patch_spatial=2, patch_temporal=1,
        model_channels=2048, num_heads=16, num_blocks=depth,
        rope_h_extrapolation_ratio=4.0, rope_w_extrapolation_ratio=4.0,
    ), base)
    del base
    vae = load_vae(args, wan)
    predictor = predictors.PredictionDiscreteFlow(
        SimpleNamespace(sampling_settings={"shift": args.shift, "multiplier": 1.0}))
    return SimpleNamespace(te=te, qtok=qtok, ttok=ttok, dit=dit, vae=vae,
                           latent=latent.Wan21(), predictor=predictor)


class Trace:
    def __init__(self, output, enabled):
        self.output = output
        self.enabled = enabled
        self.shapes = {}
        self.stages = {}
        self.step_inputs = {}

    def reset_input(self, folder, step, x):
        """Reset only the current state, never the reference prediction."""
        key = f"step{step}" if step else "noise"
        data = (folder / f"{key}.bin").read_bytes()
        if len(data) != 4 * x.numel():
            raise ValueError(f"{key}: Rust latent shape mismatch")
        a = np.frombuffer(data, "<f4")
        if not np.isfinite(a).all():
            raise ValueError(f"{key}: non-finite replay input")
        self.step_inputs[key] = hashlib.sha256(data).hexdigest()
        x.copy_(torch.from_numpy(a.copy()).reshape_as(x))

    def save(self, key, value):
        if not self.enabled:
            return
        data = value.float().contiguous().cpu().numpy().astype("<f4", copy=False)
        if not np.isfinite(data).all():
            raise ValueError(f"Non-finite values in {key}")
        self.shapes[key] = list(data.shape)
        data.tofile(self.output / f"{key}.bin")

    def once(self, key):
        def hook(module, inputs, result):
            if key not in self.shapes:
                self.save(key, result)
        return hook

    @contextmanager
    def measure(self, key):
        torch.cuda.synchronize()
        start = perf_counter()
        yield
        torch.cuda.synchronize()
        self.stages[key] = perf_counter() - start

    def capture(self, dit):
        if not self.enabled:
            return
        for i, block in enumerate(dit.blocks):
            block.register_forward_hook(self.once(f"block{i}"))
        attn = dit.blocks[0].self_attn
        attn.register_forward_hook(self.once("attn"))
        original = attn.compute_qkv

        def capture_qkv(*args, **kwargs):
            q, k, v = original(*args, **kwargs)
            if "rope" not in self.shapes:
                self.save("rope", q)
            return q, k, v

        attn.compute_qkv = capture_qkv


def encode(model, prompt, trace, prefix=""):
    # backend/text_processing/anima_engine.py ignores Qwen prompt weights,
    # applies T5 weights after the adapter, and zero-pads short contexts.
    qids = model.qtok.tokenize_with_weights(prompt)[0]
    tids = model.ttok.tokenize_with_weights(prompt)[0]
    q = torch.tensor([[i for i, w in qids]], device="cuda")
    t = torch.tensor([[i for i, w in tids]], device="cuda")
    weights = torch.tensor([[w for i, w in tids]], device="cuda").unsqueeze(-1)
    trace.save(prefix + "qwen_ids", q)
    trace.save(prefix + "t5_ids", t)
    text = model.te(q, attention_mask=(q != 151643), dtype=torch.float32)[0]
    trace.save(prefix + "text", text)
    cond = model.te.preprocess_text_embeds(text, t) * weights
    cond = F.pad(cond, (0, 0, 0, max(0, 512 - cond.shape[1])))
    trace.save(prefix + "cond", cond)
    return cond


def integrate(args, predictor, x, velocity, draw, trace):
    """Integrate with Forge's original k_diffusion methods and fixed increments."""
    sched = definitions(args.forge, "modules/sd_schedulers.py", "normal_scheduler simple_scheduler to_d")
    kd = definitions(
        args.forge, "modules_forge/packages/k_diffusion/sampling.py",
        "append_zero get_sigmas_karras get_ancestral_step sigma_to_half_log_snr "
        "half_log_snr_to_sigma offset_first_sigma_for_snr _is_const "
        "sample_euler_ancestral_RF sample_dpmpp_sde sample_dpmpp_2m",
        to_d=sched.to_d,
    )
    linker = definitions(args.forge, "modules_forge/packages/k_diffusion/external.py",
                         "ForgeScheduleLinker", sampling=kd).ForgeScheduleLinker(predictor)
    n = args.steps
    endpoints = n, float(predictor.sigma_min), float(predictor.sigma_max)
    if args.scheduler == "uniform":
        grid = predictor.sigma(torch.linspace(1.0, 0.0, n + 1))
    elif args.scheduler == "karras":
        grid = kd.get_sigmas_karras(*endpoints)
    else:
        grid = getattr(sched, args.scheduler + "_scheduler")(*endpoints, linker, "cpu")
    grid = grid.to(x.device)
    trace.sigmas = grid.cpu().tolist()
    if args.sampler == "euler":
        for i, (now, nxt) in enumerate(zip(grid, grid[1:]), 1):
            if args.step_inputs and i > 1:
                trace.reset_input(args.step_inputs, i - 1, x)
            x = x + velocity(x, now.view(1)) * (nxt - now)
            trace.save(f"step{i}", x)
        return x

    calls = 0

    def denoised(x, sigma):
        nonlocal calls
        if args.step_inputs and calls > 0:
            # These Forge solvers receive x by reference. Capture their own
            # previous prediction *before* reloading the Rust state in-place,
            # so both the denoiser and the update use that state. DPM++ 2M
            # retains its independent x0 from the preceding shared input.
            trace.save(f"step{calls}", x)
            trace.reset_input(args.step_inputs, calls, x)
        calls += 1
        return predictor.calculate_denoised(sigma, velocity(x, sigma), x)

    denoised.inner_model = linker

    def capture(info):
        # Forge calls back before the update. Input i is the output of i-1.
        if not args.step_inputs and info["i"] > 0:
            trace.save(f"step{info['i']}", info["x"])

    first = None

    def increment(s, t):
        nonlocal first
        z = draw()
        if args.sampler == "euler-a":
            return z
        # Reuse a normalized Brownian increment over the first subinterval.
        # Compare SDE coefficients separately from torchsde's seed indexing.
        if first is None:
            first = t, z
            return z
        (mid, z1), first = first, None
        return ((s - mid) / (s - t)).sqrt() * z1 + ((mid - t) / (s - t)).sqrt() * z

    sampler = {"euler-a": kd.sample_euler_ancestral_RF, "dpmpp-2m": kd.sample_dpmpp_2m,
               "dpmpp-sde": kd.sample_dpmpp_sde}[args.sampler]
    extra = {} if args.sampler == "dpmpp-2m" else {"noise_sampler": increment}
    result = sampler(denoised, x, grid, callback=capture, disable=True, **extra)
    trace.save(f"step{n}", result)
    return result


def generate(model, args, trace):
    with trace.measure("encode"):
        positive = encode(model, args.prompt, trace)
        negative = encode(model, args.negative, trace, "neg_")
    shape = (1, 16, 1, args.height // 8, args.width // 8)
    if args.rng == "nv":
        nv = runpy.run_path(str(args.forge / "modules/rng_philox.py"))["Generator"]
        rng = nv(args.seed)

        def draw():
            return torch.from_numpy(rng.randn(shape)).cuda()
    else:
        rng = torch.Generator().manual_seed(args.seed)

        def draw():
            return torch.randn(shape, generator=rng).cuda()

    x = torch.from_numpy(np.fromfile(args.noise, "<f4").reshape(shape)).cuda() if args.noise else draw()
    if args.step_inputs:
        # Keep random streams aligned: this reset follows the initial draw.
        trace.reset_input(args.step_inputs, 0, x)
    trace.save("noise", x)
    trace.capture(model.dit)
    first = True

    def velocity(x, sigma):
        nonlocal first
        t = model.predictor.timestep(sigma)
        p = model.dit(x, t, positive)
        n = model.dit(x, t, negative)
        if first:
            trace.save("pred", p)
            trace.save("neg_pred", n)
            first = False
        return n + args.cfg * (p - n)

    with trace.measure("denoise"):
        x = integrate(args, model.predictor, x, velocity, draw, trace)
    decode(model, x, trace)


def decode(model, x, trace):
    with trace.measure("vae"):
        raw = model.latent.process_out(x)
        image = model.vae.decoder(model.vae.conv2(raw))[0][0, :, 0].permute(1, 2, 0)
        if not torch.isfinite(image).all():
            raise ValueError("Non-finite VAE output")
        rgb = torch.round((image.clamp(-1, 1) + 1) * 127.5).to(torch.uint8)
    trace.save("vae", image)
    trace.save("rgb", rgb)
    Image.fromarray(rgb.cpu().numpy()).save(trace.output / "result.png")


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forge", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--text-encoder", type=Path)
    parser.add_argument("--vae", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/reference"))
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--negative", default="low quality, blurry, worst quality")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--noise", type=Path)
    parser.add_argument("--latent", type=Path, help="Decode one Rust stepN.bin without denoising")
    parser.add_argument("--step-inputs", type=Path, help="Diagnose local updates from Rust latent inputs")
    parser.add_argument("--rng", choices=("cpu", "nv"), default="cpu")
    parser.add_argument("--lora", action="append", default=[], metavar="PATH:WEIGHT")
    parser.add_argument("--cfg", type=float, default=4.0)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--sampler", choices=("euler", "euler-a", "dpmpp-2m", "dpmpp-sde"), default="euler")
    parser.add_argument("--scheduler", choices=("uniform", "simple", "normal", "karras"), default="uniform")
    parser.add_argument("--shift", type=float, default=1.0)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--benchmark", action="store_true", help="Disable tensor dumps")
    parser.add_argument("--math-sdpa", action="store_true", help="Calibrate reduction-order error")
    args = parser.parse_args()
    if args.step_inputs:
        if args.latent or args.benchmark or args.sampler == "dpmpp-sde":
            parser.error("Step replay requires one model evaluation per step and trace output")
        if args.output.resolve() == args.step_inputs.resolve() or args.output == Path("artifacts/reference"):
            parser.error("Select a separate --output for single-step diagnostics")
    if args.latent:
        if args.noise or args.lora:
            parser.error("--latent decodes an already denoised tensor. Omit --noise and --lora")
        if args.output == Path("artifacts/reference"):
            parser.error("Select a separate --output for decoder-only diagnostics")
    weights = args.forge / "models"
    args.model = args.model or weights / "Stable-diffusion/anima-base-v1.0.safetensors"
    if args.model.suffix.lower() == ".gguf":
        text, vae = gguf_layout(args.model)
        if text and not args.text_encoder:
            args.text_encoder = args.model
        if vae and not args.vae:
            args.vae = args.model
    args.text_encoder = args.text_encoder or weights / "text_encoder/qwen_3_06b_base.safetensors"
    args.vae = args.vae or weights / "VAE/qwen_image_vae.safetensors"
    if min(args.width, args.height, args.steps, args.shift) <= 0 or args.width % 16 or args.height % 16:
        parser.error("Positive steps, shift, and dimensions divisible by 16 required")
    if args.output.resolve().is_relative_to(args.forge.resolve().parent):
        parser.error("Select an output outside the reference installation")
    return args


@torch.inference_mode()
def main():
    args = options()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    trace = Trace(args.output, not args.benchmark)
    with trace.measure("load"):
        model = load_models(args)
    with trace.measure("lora"):
        hits = [attach_lora(model.dit, args.forge, spec) for spec in args.lora]
    with (torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
          if args.math_sdpa else nullcontext()):
        if args.latent:
            shape = (1, 16, 1, args.height // 8, args.width // 8)
            data = args.latent.read_bytes()
            if len(data) != 4 * math.prod(shape):
                raise ValueError(f"Wrong byte length for latent {shape}")
            x = torch.from_numpy(np.frombuffer(data, "<f4").copy().reshape(shape)).cuda()
            decode(model, x, trace)
        else:
            print(f"Loaded {len(model.dit.blocks)} DiT blocks in {trace.stages['load']:.2f}s", flush=True)
            generate(model, args, trace)
    stats = {
        "args": vars(args), "torch": torch.__version__, "device": torch.cuda.get_device_name(),
        "sources": SOURCES, "shapes": trace.shapes, "seconds": trace.stages, "lora_matches": hits,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    if args.latent:
        stats["latent_sha256"] = hashlib.sha256(data).hexdigest()
    if args.step_inputs:
        if len(trace.step_inputs) != args.steps:
            raise ValueError("Missing replay inputs")
        stats.update(step_inputs_sha256=trace.step_inputs, sigmas=trace.sigmas)
    (args.output / "manifest.json").write_text(json.dumps(stats, default=str, indent=2), "utf-8")
    print(trace.stages, f"peak allocated {stats['peak_allocated_bytes'] / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
