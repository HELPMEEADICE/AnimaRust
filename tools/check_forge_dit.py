"""Read-only CPU experiments on a captured standard Forge FP16 trajectory.

Each experiment starts from that operator's actual inputs. Counts compare candidate
rounding rules, they are not a trajectory comparison or acceptance criteria.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def half(x):
    return x.astype("f2").astype("f4")


def diff(x, y):
    if x.shape != y.shape or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Non-finite or mismatched tensors")
    return int(np.count_nonzero(x != y))


def weight(model, name):
    # Only the norm vectors and final 64 x 2048 projection are read.
    with open(model, "rb") as fp:
        header = json.loads(fp.read(int.from_bytes(fp.read(8), "little")))
        info = header[f"net.{name}.weight"]
        if info["dtype"] != "BF16":
            raise ValueError("Expected BF16 source weights")
        start, end = info["data_offsets"]
        fp.seek(start, 1)
        values = np.frombuffer(fp.read(end - start), "<u2").astype("<u4")
        return half((values << 16).view("<f4").reshape(info["shape"]))


def inv_rms(x, stride):
    squares = (x * x).reshape(-1, 4, 32) if stride else (x * x).reshape(-1, 32, 4).transpose(0, 2, 1)
    a, b, c, d = np.moveaxis(squares, 1, 0)
    sums = ((a + b) + c) + d
    while sums.shape[1] > 1:
        left, right = np.split(sums, 2, axis=1)
        sums = left + right
    # The exact reciprocal square root rounded to F32 approximates MUFU.RSQ.
    v = sums / 128 + np.float32(1.e-6)
    return (1 / np.sqrt(v.astype("f8"))).astype("f4")


def norms(data, model, h, w):
    pos = np.arange(h * w, dtype="f4")
    freq = half(1 / half((10000 * 4 ** (42 / 40)) ** half(np.arange(21, dtype="f4") / 21)))
    angles = np.hstack((np.zeros((len(pos), 22), "f4"), (pos // w)[:, None] * freq, (pos % w)[:, None] * freq))
    c, s = np.cos(angles[:, None, :]), np.sin(angles[:, None, :])

    def rotate(u):
        a, b = np.split(u.reshape(-1, 16, 128), 2, axis=-1)
        # F32 FMA emulation. The other term rounds before the addition.
        a = a.astype("f8")
        y = np.concatenate((a * c - b * s, a * s + b * c), axis=-1)
        return half(y.astype("f4")).reshape(-1, 128)

    report = {}
    for kind in ("self", "cross"):
        for proj in ("q", "k"):
            name = f"blocks.0.{kind}_attn.{proj}"
            x = data("dit." + name + "_proj").reshape(-1, 128)
            scale = weight(model, name + "_norm")
            inv = inv_rms(x, kind == "self")
            u = (x * inv) * scale
            if kind == "self":
                y = data(proj).reshape(x.shape)
                report[name] = dict(count=y.size, rounded=diff(rotate(half(u)), y),
                                    unrounded=diff(rotate(u), y))
            else:
                y = data("dit." + name + "_norm").reshape(x.shape)
                report[name] = dict(count=y.size, after_scale=diff(half(u), y),
                                    before_scale=diff(half(half(x * inv) * scale), y))
    return report


def attention(data, n):
    def heads(name):
        return np.ascontiguousarray(data(name).reshape(n, 16, 128).transpose(1, 0, 2))

    q, k, v, expected = map(heads, ("q", "k", "v", "dit.blocks.0.self_attn.output_proj.in"))
    scale = np.float32(128 ** -0.5)
    log2e = np.float32(np.log2(np.e))

    def test(tile, variant="base"):
        row_max = np.full(q.shape[:2] + (1,), -np.inf, "f4")
        den = np.zeros_like(row_max)
        y = np.zeros_like(q)
        blocks = range(0, n, tile)
        for j in (reversed(blocks) if variant == "reverse" else blocks):
            block = slice(j, j + tile)
            scores = q @ k[:, block, :].transpose(0, 2, 1)
            if variant == "combined_scale":
                scores *= scale * log2e
            else:
                scores *= scale
                if variant == "half_scores":
                    scores = half(scores)
                scores *= log2e
            updated = np.maximum(row_max, scores.max(axis=-1, keepdims=True))
            p = np.exp2(scores - updated)
            ratio = np.exp2(row_max - updated)
            row_max = updated
            den = den * ratio + (half(p) if variant == "half_den_terms" else p).sum(axis=-1, keepdims=True)
            if variant == "normalize_first":
                update = (half(p / den) @ v[:, block]) * den
            else:
                update = (p if variant == "float_pv" else half(p)) @ v[:, block]
            y = y * ratio + update
        return diff(half(y / den), expected)

    results = {f"tile_{tile}": test(tile) for tile in (32, 64, 128)}
    for variant in ("reverse", "float_pv", "half_den_terms", "normalize_first", "half_scores", "combined_scale"):
        results[variant] = test(64, variant)
    return dict(count=expected.size, **results)


def final(data, model, h, w):
    def norm(x):
        u = x - x.mean(axis=-1, keepdims=True)
        return half(u * (1 / np.sqrt((u * u).mean(axis=-1, keepdims=True) + np.float32(1.e-6))))

    x = data("block27").reshape(-1, 2048)
    y = data("dit.final_layer.layer_norm").reshape(x.shape)
    local = data("dit.final_layer.adaln_modulation")
    shared = data("dit.t_embedder.1.linear_2")[:local.size]
    shift, scale = half(local + shared).reshape(2, -1)
    mul = y * half(1 + scale)
    mat = weight(model, "final_layer.linear")
    target = data("dit.final_layer.linear").reshape(-1, 64)

    def projection(u):
        return diff(half(half(u) @ mat.T), target)

    unpacked = target.reshape(h, w, 2, 2, 16).transpose(4, 0, 2, 1, 3).ravel()
    return dict(norm_count=y.size, rounded_input=diff(norm(half(x)), y), float_input=diff(norm(x), y),
                output_count=target.size, rounded_scale=projection(shift + mul),
                float_scale=projection(shift + y * (1 + scale)), rounded_product=projection(shift + half(mul)),
                unpack=diff(unpacked, data("pred")))


def diagnose(root):
    meta = json.loads((root / "manifest.json").read_bytes())
    cfg = meta["args"]
    if (meta["profile"] != "fp16" or cfg.get("lora") or "block27" not in meta["shapes"]
            or "block28" in meta["shapes"]):
        raise ValueError("Use the FP16 standard-model trace without LoRA")

    def data(name):
        source = root if name in ("block27", "pred") else root / "diag"
        return np.fromfile(source / (name + ".bin"), "<f4")

    model = cfg["model"]
    h, w = cfg["height"] // 16, cfg["width"] // 16
    return dict(numpy=np.__version__, rms=norms(data, model, h, w), sdpa=attention(data, h * w),
                final=final(data, model, h, w))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    print(json.dumps(diagnose(parser.parse_args().trace), indent=2))
