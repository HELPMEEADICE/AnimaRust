"""Independent CPU checks on one full Forge capture. Never feeds values into a sampler."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def verify(root):
    import torch

    meta = json.loads((root / "manifest.json").read_bytes())
    cfg, shapes = meta["args"], meta["shapes"]
    depth = sum(k.startswith("block") for k in shapes)
    if depth not in (28, 40) or cfg["rng"] != "cpu" or cfg["shift"] != 1.0:
        raise ValueError("Expected a supported single-image CPU RNG trace at shift 1")
    n = cfg["steps"]
    expected = {"noise", "pred", "neg_pred", "attn", "rope", "vae", "rgb"}
    expected.update(tag + name for name in ("text", "qwen_ids", "t5_ids", "cond") for tag in ("", "neg_"))
    expected.update(f"block{i}" for i in range(depth))
    expected.update(f"step{i + 1}" for i in range(n))
    if set(shapes) != expected:
        raise ValueError(f"Stage mismatch: {set(shapes) ^ expected}")

    def read(name):
        shape = shapes[name]
        x = np.fromfile(root / f"{name}.bin", "<f4").reshape(shape)
        if not np.isfinite(x).all():
            raise ValueError(f"{name}: non-finite data")
        return x

    for key in shapes:
        read(key)
    image = np.array(Image.open(root / "result.png").convert("RGB"))
    rgb = read("rgb")
    truncated = np.clip((read("vae") + 1.0) * 127.5, 0, 255).astype(np.uint8)
    if (not np.array_equal(truncated, rgb) or not np.array_equal(image, rgb)
            or hashlib.sha256(image.tobytes()).hexdigest() != meta["rgb_sha256"]):
        raise ValueError("VAE output, RGB bytes, PNG and hash disagree")

    gen = torch.Generator(device="cpu").manual_seed(cfg["seed"])
    draws = n if cfg["sampler"] == "euler-a" else 1
    shape = (1, 16, 1, cfg["height"] // 8, cfg["width"] // 8)
    for i in range(draws):
        sample = torch.randn(shape, generator=gen, dtype=torch.float32, device="cpu")
        file = root / (f"diag/increment{i}.bin" if i else "noise.bin")
        if sample.numpy().tobytes() != file.read_bytes():
            raise ValueError(f"CPU RNG mismatch for draw {i}")

    scheduler = cfg["scheduler"]
    if scheduler == "simple":
        levels = torch.tensor([1000 - int(i * (1000.0 / n)) for i in range(n)]) / 1000
    elif scheduler == "normal":
        levels = torch.linspace(1., 0.001, n, dtype=torch.float32)
    elif scheduler == "uniform":
        levels = torch.arange(n, 0, -1, dtype=torch.float32) / n
    else:
        raise ValueError(scheduler)
    if meta["sigmas"] != levels.tolist() + [0.0]:
        raise ValueError("Unexpected scheduler grid")
    observed = [[] for _ in range(2)]
    for step, branch in zip(meta["timesteps"], meta["cfg_batches"], strict=True):
        for t, j in zip(step, branch, strict=True):
            if j not in (0, 1):
                raise ValueError(f"Unexpected CFG branch {j}")
            observed[j].append(t)
    if observed != [levels.tolist()] * 2:
        raise ValueError("DiT timesteps disagree with the sampler")
    return dict(trace=str(root), nodes=len(shapes), draws=draws, rgb=meta["rgb_sha256"])


def diagnose(root):
    diag = root / "diag"
    errors = {}

    def data(name):
        return np.fromfile(diag / (name + ".bin"), "<f4")

    def half(x):
        return x.astype("f2").astype("f4")

    if json.loads((root / "manifest.json").read_bytes())["profile"] != "fp16":
        raise ValueError("--diagnose is specific to the Forge FP16 comparison profile")
    for name in ("model.layers.0", "llm_adapter.blocks.0"):
        stem = f"text.qwen3_06b.{name}.self_attn.q_proj"
        x = data(stem + ".in").reshape(-1, 1024)
        w = data(stem + ".weight").reshape(-1, 1024)
        y = data(stem).reshape(len(x), len(w))
        errors[name] = {
            "non_half_inputs": int(np.count_nonzero(x != half(x))),
            "sgemm_relative": float(np.linalg.norm(x @ w.T - y) / np.linalg.norm(y)),
            "rounded_relative": float(np.linalg.norm(half(x) @ w.T - y) / np.linalg.norm(y)),
        }
    global_mod = data("dit.t_embedder.1.linear_2")
    local = data("dit.blocks.0.adaln_modulation_self_attn")
    shift, scale, _ = half(global_mod + local).reshape(3, -1)
    x = data("dit.blocks.0.layer_norm_self_attn").reshape(-1, shift.size)
    expected = data("dit.blocks.0.self_attn.q_proj.in").reshape(x.shape)
    errors["ada_mismatches"] = {
        "rounded_scale": int(np.count_nonzero(half(shift + x * half(scale + 1)) != expected)),
        "unrounded_scale": int(np.count_nonzero(half(shift + x * (scale + 1)) != expected)),
        "fused": int(np.count_nonzero(half((shift + x.astype("f8") * half(scale + 1)).astype("f4")) != expected)),
    }
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--diagnose", action="store_true", help="Compare FP16 first-layer rounding hypotheses")
    args = parser.parse_args()
    for folder in args.traces:
        result = verify(folder)
        if args.diagnose:
            result["first_layer"] = diagnose(folder)
        print(json.dumps(result, ensure_ascii=False))
