"""Validate a merged CFG Forge --block-inputs capture on CPU, without inference."""

import argparse
import hashlib
import json
from math import prod
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_forge_precision
from check_sage_shapes import exact, read
import probe_sage as sage


TYPES = {"float16": "<f2", "bfloat16": "<u2", "float32": "<f4"}
STAGES = ("self_attn", "cross_attn", "mlp")


def specs(height, width, keys, dtype):
    """Derive shapes independently from single-frame Anima geometry."""
    if (any(type(x) is not int or x <= 0 for x in (height, width, keys))
            or height % 16 or width % 16 or dtype not in TYPES):
        raise ValueError("Invalid DiT geometry or dtype")
    h, w = height // 16, width // 16
    latent = [2, 16, 1, 2*h, 2*w]
    context = [2, 1, keys, 1024]
    x = [2, 1, h, w, 2048]
    seq = [2, h*w, 2048]
    emb = [2, 1, 2048]
    mod = [2, 1, 6144]
    residual = "float32" if dtype == "float16" else dtype
    result = {
        "latent": (dtype, latent), "context": (dtype, context), "t": ("float32", [2]),
        "x_embedder.in": (dtype, [2, 17, 1, 2*h, 2*w]),
        "x_embedder.proj.0": (dtype, [2, 1, h, w, 68]), "x_embedder": (dtype, x),
        "t_embedder.0": ("float32", emb), "t_embedder.1.in": (dtype, emb),
        "t_embedder.1.linear_1": (dtype, emb), "t_embedder.1.activation": (dtype, emb),
        "t_embedder.1.linear_2": (dtype, mod), "t_embedding_norm": (dtype, emb),
        "global": (dtype, mod), "rope_emb": ("float32", [1, h*w, 1, 64, 2, 2]),
        "block0": (residual, x), "dit.out": (dtype, latent),
        "mlp.layer1.in": (dtype, x), "mlp.layer1": (dtype, [*x[:-1], 8192]),
        "mlp.activation": (dtype, [*x[:-1], 8192]), "mlp.layer2": (dtype, x),
    }
    for stage in STAGES:
        stem = stage + "."
        result[stem + "modulation.0"] = dtype, emb
        result[stem + "modulation.1"] = dtype, [2, 1, 256]
        result[stem + "modulation.2"] = result[stem + "modulation"] = dtype, mod
        for name in ("scale", "scale_plus_one", "shift", "gate"):
            result[stem + name] = dtype, [2, 1, 1, 1, 2048]
        for name in ("norm", "residual", "after_gate", "ada"):
            result[stem + name] = residual, x
        result[stem + "out"] = dtype, x if stage == "mlp" else seq
        if stage != "mlp":
            for key in "qkv":
                source = context if stage == "cross_attn" and key != "q" else seq
                result[stem + key + "_proj.in"] = dtype, source
                result[stem + key + "_proj"] = dtype, [*source[:-1], 2048]
                result[stem + key] = dtype, [*source[:-1], 16, 128]
            result[stem + "output_proj.in"] = result[stem + "output_proj"] = dtype, seq
    return result


def load(folder, name, info, spec):
    dtype, shape = spec
    stride = [prod(shape[i + 1:]) for i in range(len(shape))]
    if name.endswith((".shift", ".scale", ".gate")):
        stride[0] *= 3  # Three views into the combined modulation tensor.
    path = folder / (name + ".bin")
    size = prod(shape) * np.dtype(TYPES[dtype]).itemsize
    if path.stat().st_size != size:
        raise ValueError(f"{name}: unexpected byte length")
    raw = path.read_bytes()
    exact(name + " metadata or SHA-256", info, dict(dtype=dtype, shape=shape, source_stride=stride,
                                                  bytes=size, sha256=hashlib.sha256(raw).hexdigest()))
    x = np.frombuffer(raw, TYPES[dtype]).reshape(shape)
    if dtype == "bfloat16":
        x = (x.astype("<u4") << 16).view("<f4")
    else:
        x = x.astype("<f4", copy=False)
    if not np.isfinite(x).all():
        raise ValueError(f"{name}: non-finite data")
    return x


def header(meta, block, digest, layers):
    exact("block reference", meta["block_inputs"], dict(manifest="diag/block/manifest.json", sha256=digest))
    args = meta["args"]
    cfg = meta["cfg_batches"][0]
    if (cfg not in ([0, 1], [1, 0]) or any(type(i) is not int for i in cfg)
            or args["serial"] is not False or args["profile"] != meta["profile"]):
        raise ValueError("Expected both CFG branches in the first DiT batch")
    exact("block header", {k: v for k, v in block.items() if k != "tensors"},
          dict(step=1, cfg=cfg, profile=meta["profile"], attention=meta["attention"]["dit"],
               storage="little-endian contiguous, original dtype"))
    dtype = layers["dit"]["inputs"][0][0]
    if args["profile"] == "fp16" and dtype != "float16":
        raise ValueError("Unexpected FP16 profile input dtype")
    keys = meta["shapes"]["cond"][1]
    for name in ("cond", "neg_cond"):
        exact(name, meta["shapes"][name], [1, keys, 1024])
    expected = specs(args["height"], args["width"], keys, dtype)

    def desc(key):
        dt, shape = expected[key]
        return [dt, *shape]

    exact("DiT inputs", layers["dit"]["inputs"], [desc("latent"), desc("t")])
    exact("DiT context", layers["dit"]["kwargs"]["context"], desc("context"))
    exact("DiT output", layers["dit"]["outputs"], desc("dit.out"))
    first = layers["dit.blocks.0"]
    exact("block inputs", first["inputs"], [desc("self_attn.residual"), desc("t_embedding_norm"), desc("context")])
    exact("block keywords", first["kwargs"],
          dict(rope_emb_L_1_1_D=desc("rope_emb"), adaln_lora_B_T_3D=desc("global")))
    exact("block output", first["outputs"], desc("block0"))
    return expected


def legacy_map():
    links = {"dit." + k: k for k in ("x_embedder.proj.0", "x_embedder", "t_embedder.0",
                                     "t_embedder.1.linear_1", "t_embedder.1.activation",
                                     "t_embedder.1.linear_2", "t_embedding_norm")}
    links.update({"dit.x_embedder.proj": "x_embedder", "dit.x_embedder.proj.1": "x_embedder"})
    for stage in STAGES:
        prefix = "dit.blocks.0."
        local = prefix + "adaln_modulation_" + stage
        links[local] = stage + ".modulation.2"
        for i in range(3):
            links[local + f".{i}"] = stage + f".modulation.{i}"
        links[prefix + "layer_norm_" + stage] = stage + ".norm"
        links[prefix + stage] = stage + ".out"
        if stage == "mlp":
            names = ("layer1.in", "layer1", "activation", "layer2")
        else:
            names = ("q_proj.in", "q_proj", "k_proj", "v_proj", "output_proj.in", "output_proj")
            links[prefix + stage + ".output_dropout"] = stage + ".out"
            links[prefix + stage + ".v_norm"] = stage + ".v"
            for key in "qkv":
                old = key if stage == "self_attn" else prefix + stage + "." + key + "_norm"
                links[old] = stage + "." + key
        for name in names:
            links[prefix + stage + "." + name] = stage + "." + name
    return links


def rounded(x, dtype):
    return sage.bf16(x) if dtype == "bfloat16" else x.astype(TYPES[dtype]).astype("<f4")


def verify_links(x, expected, *, previous=None, output="block0"):
    """Check actual casts, views and residual arithmetic rather than recomputing network layers."""
    def check(name, value):
        sage.require_exact(name, x[name], rounded(value, expected[name][0]).reshape(x[name].shape))

    padded = np.pad(x["latent"], ((0, 0), (0, 1), (0, 0), (0, 0), (0, 0)))
    check("x_embedder.in", padded)
    b, c, t, h, w = padded.shape
    patches = padded.reshape(b, c, t, h//2, 2, w//2, 2).transpose(0, 2, 3, 5, 1, 4, 6)
    check("x_embedder.proj.0", patches)
    check("t_embedder.1.in", x["t_embedder.0"])
    check("global", x["t_embedder.1.linear_2"])
    residual = x["x_embedder"] if previous is None else previous
    for stage in STAGES:
        p = stage + "."
        check(p + "residual", residual)
        check(p + "modulation", x[p + "modulation.2"] + x["global"])
        for key, part in zip(("shift", "scale", "gate"), np.split(x[p + "modulation"], 3, axis=-1)):
            check(p + key, part)
        check(p + "scale_plus_one", x[p + "scale"] + 1)
        # The BF16 product is exact in FP32. The FP16 profile's mixed
        # operands use separately rounded FP32 multiplication and addition.
        if expected[p + "gate"][0] in ("float16", "bfloat16"):
            check(p + "ada", x[p + "shift"] + x[p + "scale_plus_one"] * x[p + "norm"])
        if stage == "mlp":
            check("mlp.layer1.in", x["mlp.ada"])
            check("mlp.out", x["mlp.layer2"])
        else:
            for key in "qkv":
                value = x["context"] if stage == "cross_attn" and key != "q" else x[p + "ada"]
                check(p + key + "_proj.in", value)
            check(p + "v", x[p + "v_proj"])
            check(p + "out", x[p + "output_proj"])
        if expected[p + "gate"][0] in ("float16", "bfloat16"):
            check(p + "after_gate", residual + x[p + "gate"] * x[p + "out"].reshape(residual.shape))
        residual = x[p + "after_gate"]
    check(output, residual)


def verify_legacy(root, meta, layers, x, expected):
    diag = root / "diag"
    index, _ = read(diag / "tensors.json")
    cfg = meta["cfg_batches"][0]
    positive = cfg.index(0)

    def compare(path, key, value, shape):
        exact(key + " shape", shape, list(value.shape))
        if (path / (key + ".bin")).read_bytes() != value.tobytes():
            raise ValueError(f"{key}: legacy FP32 bytes differ")

    links = legacy_map()
    for old, key in links.items():
        dtype, shape = expected[key]
        exact(old + " dtype", index["dtypes"][old], "torch." + dtype)
        if old.startswith("dit."):
            desc = layers[old[:-3]]["inputs"][0] if old.endswith(".in") else layers[old]["outputs"]
            exact(old + " layer", desc, [dtype, *shape])
        compare(diag, old, x[key][positive:positive + 1], index["shapes"][old])
    for old, key in (("block0", "block0"), ("attn", "self_attn.out"), ("rope", "self_attn.q")):
        compare(root, old, x[key][positive:positive + 1], meta["shapes"][old])
    dtype = expected["latent"][0]
    file = root / ("noise.bin" if meta["sigmas"][0] == 1 else "diag/initial_latent.bin")
    noise = rounded(np.fromfile(file, "<f4").reshape(meta["shapes"]["noise"]), dtype)
    sage.require_exact("timestep", x["t"], np.array(meta["timesteps"][0], dtype="<f4"))
    for i, branch in enumerate(cfg):
        prefix = "neg_" if branch else ""
        cond = np.fromfile(root / (prefix + "cond.bin"), "<f4").reshape(meta["shapes"][prefix + "cond"])
        sage.require_exact(prefix + "cond", x["context"][i], rounded(cond, dtype))
        sage.require_exact(prefix + "latent", x["latent"][i:i + 1], noise)
        compare(root, prefix + "pred", x["dit.out"][i:i + 1], meta["shapes"][prefix + "pred"])
    return len(links)


def verify_sage(root, meta, x, required):
    path = root / "diag/sage"
    if "sage" not in meta or not path.exists():
        if required or "sage" in meta or path.exists():
            raise ValueError("Missing SageAttention capture or manifest reference")
        return 0
    info, digest = read(path / "manifest.json")
    exact("Sage manifest", meta.get("sage"), dict(manifest="diag/sage/manifest.json", sha256=digest))
    sage.verify(root)
    for kind, trace in info["traces"].items():
        exact("Sage CFG", trace["cfg"], meta["cfg_batches"][0])
        for key in ("q", "k", "v", "out"):
            label = kind + "_attn." + ("output_proj.in" if key == "out" else key)
            raw = trace["tensors"][key]
            shape = raw["shape"]
            values = sage.load_tensor(path / kind, key, raw, ("bfloat16", shape))
            hnd = x[label].reshape(2, -1, 16, 128).transpose(0, 2, 1, 3)
            sage.require_exact(label, values, hnd)
    return 8


def verify(root, require_sage=False, baseline=None):
    meta, _ = read(root / "manifest.json")
    folder = root / "diag/block"
    block, digest = read(folder / "manifest.json")
    layers, _ = read(root / "diag/layers.json")
    expected = header(meta, block, digest, layers)
    tensors = block["tensors"]
    if (len(expected) != 81 or set(tensors) != set(expected)
            or {p.stem for p in folder.glob("*.bin")} != set(expected)):
        raise ValueError("Expected exactly 81 block tensors and files")
    base = check_forge_precision.verify(root)
    values = {key: load(folder, key, tensors[key], spec) for key, spec in expected.items()}
    verify_links(values, expected)
    base.update(block_files=len(values), block_sha256=digest, cfg=block["cfg"],
                block_bytes=sum(t["bytes"] for t in tensors.values()),
                legacy_diag_exact=verify_legacy(root, meta, layers, values, expected),
                sage_exact=verify_sage(root, meta, values, require_sage))
    if baseline is not None:
        if root.resolve() == baseline.resolve():
            raise ValueError("Expected a separate baseline")
        other, _ = read(baseline / "manifest.json")
        exact("baseline nodes", other["shapes"], meta["shapes"])
        for key in meta["shapes"]:
            path = key + ".bin"
            if (root / path).read_bytes() != (baseline / path).read_bytes():
                raise ValueError(f"Baseline mismatch: {key}")
        base["baseline_exact"] = len(meta["shapes"])
    return base


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--require-sage", action="store_true", help="Require both SM89 SageAttention traces")
    parser.add_argument("--baseline", type=Path, help="Also compare every original reference node")
    args = parser.parse_args()
    print(json.dumps(verify(args.capture, args.require_sage, args.baseline), indent=2))
