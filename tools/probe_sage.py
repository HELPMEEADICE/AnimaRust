"""Observe SageAttention 2++ inside the isolated forge_precision worker.

All binary files contain the original dtype bits in contiguous logical order.
In particular V remains in the kernel's transposed, padded and permuted layout.
"""

import argparse
from contextlib import contextmanager
from functools import wraps
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys

import numpy as np


KERNEL = "sageattention_qattn_sm89.qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf.default"
V_QUANT = "sageattention_fused.scale_fuse_quant_cuda.default"
V_PACK = "sageattention_fused.transpose_pad_permute_cuda.default"
PATHS = {"dit.blocks.0.self_attn": "self", "dit.blocks.0.cross_attn": "cross"}
DTYPES = {"bfloat16": "<u2", "int8": "i1", "float8_e4m3fn": "u1", "float32": "<f4"}


def specs(batch, queries, keys):
    """SM89, HND, 16 heads, D=128. Scale tails follow Triton's launch grid."""
    if batch not in (1, 2) or min(queries, keys) <= 0:
        raise ValueError("Invalid attention dimensions")
    q = [batch, 16, queries, 128]
    k = [batch, 16, keys, 128]
    packed = [batch, 16, 128, (keys + 63) // 64 * 64]
    return {
        "q": ("bfloat16", q), "k": ("bfloat16", k), "v": ("bfloat16", k),
        "k_mean": ("bfloat16", [batch, 16, 1, 128]), "k_smooth": ("bfloat16", k),
        "q_int8": ("int8", q), "k_int8": ("int8", k),
        "q_scale": ("float32", [batch, 16, (queries + 127) // 128 * 32]),
        "k_scale": ("float32", [batch, 16, (keys + 63) // 64 * 4]),
        "v_permuted": ("bfloat16", packed), "v_fp8": ("float8_e4m3fn", packed),
        "v_scale": ("float32", [batch, 16, 128]), "out": ("bfloat16", q),
    }


def save_tensor(root, name, tensor, spec):
    import torch

    dtype, shape = spec
    if list(tensor.shape) != shape or str(tensor.dtype) != "torch." + dtype:
        raise ValueError(f"{name}: expected {spec}, got {tensor.dtype} {tuple(tensor.shape)}")
    # A float32 conversion would lose original NaN payloads and float8 bits.
    data = tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    with (root / (name + ".bin")).open("xb") as file:
        file.write(data)
    return dict(dtype=dtype, shape=shape, source_stride=list(tensor.stride()),
                bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


class SageCapture:
    def __init__(self, diag, report):
        if (sys.byteorder != "little" or tuple(report["sm"]) != (8, 9)
                or report["attention"]["dit"] != "attention_sage"):
            raise ValueError("--sage requires the little-endian Forge SM89 SageAttention route")
        self.root = diag / "sage"
        self.root.mkdir()
        self.records = {}
        self.active = None

    @contextmanager
    def hook(self, attention, scope):
        """Observe the exact Forge entry. Restore its binding even on failure."""
        original = attention.sageattn

        @wraps(original)
        def observe(q, k, v, *args, **kwargs):
            path, branches = scope()
            kind = PATHS.get(path)
            if not kind or kind in self.records:
                return original(q, k, v, *args, **kwargs)
            record = dict(path=path, cfg=list(branches), layout=kwargs.get("tensor_layout"),
                          causal=kwargs.get("is_causal"), masked=kwargs.get("attn_mask") is not None,
                          values=dict(q=q, k=k, v=v), ops={})
            self.records[kind] = self.active = record
            try:
                output = original(q, k, v, *args, **kwargs)
                record["returned"] = output
                return output
            finally:
                self.active = None

        attention.sageattn = observe
        try:
            yield
        finally:
            attention.sageattn = original

    def dispatch(self, op, args, result):
        # Retain these tensors through sampling. No casts, replacements,
        # copies or extra GPU operations run inside the observed dispatch.
        if self.active is None:
            return
        values = self.active["values"]
        ops = self.active["ops"]
        if op == "aten.mean.dim":
            values["k_mean"] = result
        elif op == "aten.sub.Tensor":
            values["k_smooth"] = result
        elif op == V_PACK:
            values["v_permuted"] = args[1]
            ops[op] = list(args[2:])
        elif op == V_QUANT:
            ops[op] = list(args[3:])
        elif op == KERNEL:
            names = ("q_int8", "k_int8", "v_fp8", "out", "q_scale", "k_scale", "v_scale")
            values.update(zip(names, args[:7]))
            ops[op] = list(args[7:])

    def finish(self):
        if set(self.records) != {"self", "cross"}:
            raise ValueError("Missing first-block SageAttention calls")
        import sageattention
        import torch

        traces = {}
        for kind, rec in self.records.items():
            values = rec.pop("values")
            returned = rec.pop("returned", None)
            if (rec["layout"] != "HND" or rec["causal"] or rec["masked"]
                    or set(rec["ops"]) != {V_PACK, V_QUANT, KERNEL} or returned is None):
                raise ValueError(f"Unexpected {kind} SageAttention route: {rec}")
            n, m = values["q"].shape[2], values["k"].shape[2]
            expected = specs(len(rec["cfg"]), n, m)
            if set(values) != set(expected) or (kind == "self" and n != m):
                raise ValueError(f"{kind}: incomplete SM89 tensors: {set(values) ^ set(expected)}")
            if not torch.equal(returned.view(torch.int16), values["out"].view(torch.int16)):
                raise ValueError("Sage return value differs from the fused kernel output")
            folder = self.root / kind
            folder.mkdir()
            rec["tensors"] = {name: save_tensor(folder, name, values[name], spec)
                              for name, spec in expected.items()}
            traces[kind] = rec
        package = Path(sageattention.__file__).resolve().parent
        sources = {name: hashlib.sha256((package / name).read_bytes()).hexdigest()
                   for name in ("core.py", "quant.py", "triton/quant_per_thread.py", "sm89_compile.py")}
        report = dict(version=version("sageattention"), sources=sources, traces=traces,
                      storage="little-endian contiguous, original dtype", kernel=KERNEL,
                      kernel_args=["tensor_layout", "is_causal", "qk_quant_gran", "sm_scale", "return_lse"],
                      v_quant_args=["kv_len", "scale_max", "tensor_layout"])
        data = (json.dumps(report, indent=2) + "\n").encode()
        with (self.root / "manifest.json").open("xb") as f:
            f.write(data)
        self.records.clear()
        return dict(manifest="diag/sage/manifest.json", sha256=hashlib.sha256(data).hexdigest())


def load_tensor(folder, name, info, spec):
    dtype, shape = spec
    path = folder / (name + ".bin")
    size = int(np.prod(shape, dtype=object)) * np.dtype(DTYPES[dtype]).itemsize
    if ((info["dtype"], info["shape"]) != spec or len(info["source_stride"]) != len(shape)
            or info["bytes"] != size or path.stat().st_size != size):
        raise ValueError(f"{name}: invalid tensor metadata or length")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != info["sha256"]:
        raise ValueError(f"{name}: hash mismatch")
    x = np.frombuffer(data, DTYPES[dtype]).reshape(shape)
    if dtype == "bfloat16":
        x = (x.astype("<u4") << 16).view("<f4")
    if not np.isfinite(x).all() or (dtype == "float8_e4m3fn" and np.any((x & 127) == 127)):
        raise ValueError(f"{name}: non-finite data")
    return x


def bf16(x):
    bits = x.astype("<f4", copy=False).view("<u4")
    return ((bits + 0x7fff + ((bits >> 16) & 1)) & np.uint32(0xffff0000)).view("<f4")


def require_exact(label, actual, expected):
    if (actual.shape != expected.shape or actual.dtype != expected.dtype
            or actual.tobytes() != expected.tobytes()):
        raise ValueError(f"{label}: bytes differ")


def check_quant(x):
    """CPU rounding hypothesis for complete 128-query and 64-key tiles.

    V's encoded E4M3FN bytes are hashed, not regenerated. The kernel may use
    approximate reciprocals before the final FP8 rounding.
    """
    if x["q"].shape[2] % 128 or x["k"].shape[2] % 64:
        raise ValueError("The quantization probe requires complete Q and K tiles")
    require_exact("K mean", bf16(x["k"].mean(axis=2, keepdims=True, dtype="f8")), x["k_mean"])
    require_exact("K smoothing", bf16(x["k"] - x["k_mean"]), x["k_smooth"])
    for name, data in (("q", x["q"]), ("k", x["k_smooth"])):
        b, h, _, d = data.shape
        if name == "q":
            groups = data.reshape(b, h, -1, 4, 8, d)
            axes = (3, 5)
        else:
            groups = data.reshape(b, h, -1, 8, 4, 2, d)
            axes = (3, 5, 6)
        maximum = np.abs(groups).max(axis=axes, keepdims=True)
        # Model one FP32 FMA. The two FP32 factors multiply exactly in FP64.
        scale = (maximum.astype("f8") * np.float32(1 / 127) + np.float32(1e-7)).astype("f4")
        require_exact(name + " scale", scale.reshape(b, h, -1), x[name + "_scale"])
        y = groups / scale
        packed = np.trunc(y + np.sign(y) * .5).astype("i1").reshape(data.shape)
        require_exact(name + " INT8", packed, x[name + "_int8"])
    v = x["v"].transpose(0, 1, 3, 2)
    order = [0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15]
    require_exact("V layout", v.reshape(-1, 16)[:, order].reshape(v.shape), x["v_permuted"])
    require_exact("V scale", np.abs(v).max(axis=3) * np.float32(1 / 2.25), x["v_scale"])


def verify(root, baseline=None, quant=False):
    meta = json.loads((root / "manifest.json").read_bytes())
    folder = root / "diag/sage"
    raw = (folder / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta["sage"]["sha256"]:
        raise ValueError("Sage manifest hash mismatch")
    info = json.loads(raw)
    if info["kernel"] != KERNEL or set(info["traces"]) != {"self", "cross"}:
        raise ValueError("Expected both SM89 SageAttention traces")
    result = dict(root=str(root), kernel=KERNEL, quant_probe=quant, traces={})
    for kind, trace in info["traces"].items():
        cfg = trace["cfg"]
        if (cfg not in ([0], [0, 1], [1, 0]) or cfg != next(b for b in meta["cfg_batches"] if 0 in b)
                or PATHS.get(trace["path"]) != kind or trace["layout"] != "HND"
                or trace["causal"] or trace["masked"]):
            raise ValueError("Unexpected SageAttention layout or CFG order")
        tensors = trace["tensors"]
        n, m = tensors["q"]["shape"][2], tensors["k"]["shape"][2]
        expected = specs(len(cfg), n, m)
        if (set(tensors) != set(expected) or (kind == "self" and n != m)
                or trace["ops"] != {V_PACK: [1], V_QUANT: [m, 2.25, 1], KERNEL: [1, 0, 3, 128**-.5, 0]}):
            raise ValueError(f"{kind}: unexpected tensor set or fused kernel parameters")
        x = {key: load_tensor(folder / kind, key, tensors[key], spec) for key, spec in expected.items()}
        for key in ("q", "k", "v", "out"):
            if key == "out":
                tag = trace["path"] + ".output_proj.in"
            elif kind == "cross":
                tag = trace["path"] + "." + key + "_norm"
            else:
                tag = key
            data = x[key][cfg.index(0)].transpose(1, 0, 2).reshape(-1)
            require_exact(tag, data, np.fromfile(root / "diag" / (tag + ".bin"), "<f4"))
        if quant:
            check_quant(x)
        result["traces"][kind] = dict(cfg=cfg, queries=n, keys=m, files=len(tensors))
    if baseline:
        ref = json.loads((baseline / "manifest.json").read_bytes())
        if baseline.resolve() == root.resolve() or ref["shapes"] != meta["shapes"]:
            raise ValueError("Expected a separate Forge capture with the same nodes")
        for key in ref["shapes"]:
            name = key + ".bin"
            if (baseline / name).read_bytes() != (root / name).read_bytes():
                raise ValueError(f"Different baseline node {key}")
        result["baseline_exact"] = len(ref["shapes"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="Forge --profile default --sage capture")
    parser.add_argument("--baseline", type=Path, help="Check every node against a previous complete capture")
    parser.add_argument("--quant", action="store_true", help="Check Q/K quantization, V layout and scales on CPU")
    args = parser.parse_args()
    print(json.dumps(verify(args.capture, args.baseline, args.quant), indent=2))
