"""Replay the 16 fixed ConvRot256 projections of a merged Forge CFG capture.

This development-only diagnostic uses the installed CUDA quantizer and
independent INT32 products. Never supply its files to a sampling request.
"""
import argparse
import hashlib
from importlib.metadata import version
import json
from math import prod
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_sage as bench
import check_block_inputs as block
from check_sage_shapes import exact, read, unique
from precision_bench import sha256, write


def projections():
    """Map model names to the actual BF16 tensors, including the two-row gates."""
    for stage in block.STAGES:
        for i in (1, 2):
            yield (f"adaln_modulation_{stage}.{i}", f"{stage}.modulation.{i-1}", f"{stage}.modulation.{i}")
        if stage == "mlp":
            yield "mlp.layer1", "mlp.layer1.in", "mlp.layer1"
            yield "mlp.layer2", "mlp.activation", "mlp.layer2"
        else:
            for proj in ("q_proj", "k_proj", "v_proj", "output_proj"):
                name = f"{stage}.{proj}"
                yield name, name + ".in", name


def validate_header(meta, layers):
    args = meta["args"]
    exact("SM89 ConvRot probe inputs", [meta["sm"], meta["profile"], args["dispatch"], args["lora"],
          args["serial"], args["width"], args["height"], args["steps"], args["sampler"], args["scheduler"]],
          [[8, 9], "default", True, [], False, 512, 512, 12, "dpmpp-2m", "normal"])
    exact("CFG order", meta["cfg_batches"], [[1, 0]] * 12)
    exact("DiT depth", sorted(k for k in meta["shapes"] if k.startswith("block")),
          sorted(f"block{i}" for i in range(40)))
    exact("packed DiT", meta["packed_parameters"]["dit"], {"TensorWiseINT8Layout": 640})
    for key, _, _ in projections():
        layer = layers["dit.blocks.0." + key]
        exact(key + " layout", layer["layout"], "TensorWiseINT8Layout")
        exact(key + " storage", layer["packed"][0], "int8")


def save(folder, name, tensor):
    raw = tensor.contiguous().cpu().numpy().tobytes()
    with (folder / (name + ".bin")).open("xb") as f:
        f.write(raw)
    return dict(shape=list(tensor.shape), dtype=str(tensor.dtype), bytes=len(raw),
                sha256=hashlib.sha256(raw).hexdigest())


def verify_case(folder, row, spec):
    key, src, dst = spec
    exact("projection", [row["name"], row["src"], row["dst"]], [key, src, dst])
    shapes = block.specs(512, 512, 512, "bfloat16")
    x, y = shapes[src][1], shapes[dst][1]
    m, n, k = prod(x[:-1]), y[-1], x[-1]
    exact(key + " dimensions", row["mnk"], [m, n, k])
    files = {"activation": ([m, k], "torch.int8", 1), "scale": ([m, 1], "torch.float32", 4),
             "accumulator": ([m, n], "torch.int32", 4)}
    exact("tensor names", sorted(row["files"]), sorted(files))
    exact("tensor inventory", sorted(p.name for p in folder.iterdir()), sorted(f + ".bin" for f in files))
    for name, (shape, dtype, size) in files.items():
        path = folder / (name + ".bin")
        exact(name + " size", path.stat().st_size, prod(shape) * size)
        exact(name + " metadata", row["files"][name], dict(shape=shape, dtype=dtype,
              bytes=prod(shape) * size, sha256=sha256(path)))
    exact(key + " scale variants", sorted(row["checks"]), ["scales", "wx", "xw"])
    for comparison in row["checks"].values():
        exact(key + " elements", comparison["elements"], m * n)
        if type(comparison["differing"]) is not int or not 0 <= comparison["differing"] <= m * n:
            raise ValueError("Invalid difference count")


def matching_orders(cases):
    result = {}
    for kind, small, count in (("gemv", True, 6), ("gemm", False, 10)):
        rows = [r for r in cases if (r["mnk"][0] == 2) == small]
        exact(kind + " count", len(rows), count)
        result[kind] = [order for order in ("xw", "wx", "scales")
                        if not any(row["checks"][order]["differing"] for row in rows)]
    return result


def verify(root, replay_dir):
    meta, digest = read(root / "manifest.json")
    report, _ = read(replay_dir / "report.json")
    validate_header(meta, read(root / "diag/layers.json")[0])
    exact("source", [report["reference"], report["manifest_sha256"], report["model_sha256"]],
          [str(root), digest, sha256(Path(meta["args"]["model"]))])
    exact("Forge checks", report["checks"], block.verify(root, require_sage=True))
    for spec, row in zip(projections(), report["cases"], strict=True):
        verify_case(replay_dir / spec[0], row, spec)
    orders = matching_orders(report["cases"])
    exact("matching scale orders", {k: report[k] for k in orders}, orders)
    exact("acceptance", report["passed"], all(orders.values()))
    print(orders)
    return int(not report["passed"])


def replay(torch, quantize, weights, source, out, tensors, key, src, dst):
    def load(name):
        t = bench.raw_tensor(source, name, tensors[name], torch)
        if t.dtype != torch.bfloat16 or t.shape[0] != 2:
            raise ValueError(f"Expected merged BF16 {name}")
        return t.reshape(-1, t.shape[-1]).cuda()

    x, ref = load(src), load(dst)
    m, k = x.shape
    n = ref.shape[1]
    prefix = "net.blocks.0." + key + "."
    desc = weights.get_tensor(prefix + "comfy_quant")
    exact(key + " descriptor", json.loads(desc.numpy().tobytes(), object_pairs_hook=unique),
          dict(format="int8_tensorwise", convrot=True, convrot_groupsize=256))
    w, scale = [weights.get_tensor(prefix + name).cuda() for name in ("weight", "weight_scale")]
    if (k not in (256, 1024, 2048, 8192) or m not in (2, 1024, 2048)
            or w.shape != (n, k) or w.dtype != torch.int8 or scale.shape != (n, 1)
            or scale.dtype != torch.float32 or ref.shape[0] != m or not scale.isfinite().all()):
        raise ValueError(f"Unexpected quantized weight or output at {key}")
    q, xs = quantize(x.contiguous(), 256)
    if (q.shape != x.shape or q.dtype != torch.int8 or xs.dtype != torch.float32
            or xs.shape != (m, 1) or not xs.isfinite().all()):
        raise ValueError(f"Unexpected activation quantization at {key}")
    # Pad only the diagnostic integer product. K<=8192 bounds each dot by
    # 2**27, and no padded row participates in the two-row comparison.
    # Torch's CUDA _int_mm requires M strictly greater than 16.
    mm = torch.nn.functional.pad(q, (0, 0, 0, 32-m)) if m == 2 else q
    acc = torch._int_mm(mm, w.T.contiguous())[:m]
    value, ws = acc.float(), scale.T
    checks = {}
    for order, result in (("xw", (value * xs) * ws), ("wx", (value * ws) * xs),
                          ("scales", value * (xs * ws))):
        checks[order] = bench.compare(torch, result.bfloat16(), ref)
    folder = out / key
    folder.mkdir()
    files = {name: save(folder, name, tensor) for name, tensor in
             (("activation", q), ("scale", xs), ("accumulator", acc))}
    return dict(name=key, src=src, dst=dst, mnk=[m, n, k], checks=checks, files=files)


def run(root, out):
    meta, digest = read(root / "manifest.json")
    forge = Path(meta["args"]["forge"]).resolve(strict=True)
    model = Path(meta["args"]["model"]).resolve(strict=True)
    exact("checkpoint", str(model), str(forge / "models/Stable-diffusion/Anima-2.9B-preview-v1_int8_convrot.safetensors"))
    exact("active checkpoint", meta["models"][0], str(model))
    layers, _ = read(root / "diag/layers.json")
    validate_header(meta, layers)
    cache = bench.isolate(out, forge, root)
    verified = block.verify(root, require_sage=True)
    manifest, block_sha = read(root / "diag/block/manifest.json")
    exact("block after validation", block_sha, verified["block_sha256"])
    import torch
    from safetensors import safe_open
    from comfy_kitchen.backends.cuda import quantize_int8_rowwise_convrot64 as quantize

    exact("capture environment", [str(torch.__version__), torch.version.cuda, torch.cuda.get_device_name(),
          list(torch.cuda.get_device_capability())], [meta["torch"], meta["cuda"], meta["gpu"], meta["sm"]])
    report = dict(reference=str(root), manifest_sha256=digest, model_sha256=sha256(model),
                  comfy_kitchen=version("comfy-kitchen"), torch=str(torch.__version__),
                  checks=verified, cache=cache, cases=[], passed=False, scope="Fixed first block, both branches")
    try:
        with torch.inference_mode(), safe_open(str(model), framework="pt", device="cpu") as weights:
            for projection in projections():
                row = replay(torch, quantize, weights, root / "diag/block", out,
                             manifest["tensors"], *projection)
                report["cases"].append(row)
                print(row["name"], row["mnk"], row["checks"], flush=True)
        exact("unchanged manifest", sha256(root / "manifest.json"), digest)
        # A candidate order must match every output bit in its dispatch
        # family. Keep all non-matching orders and differences in the report.
        report.update(matching_orders(report["cases"]))
        report["passed"] = bool(report["gemv"] and report["gemm"])
    finally:
        write(out / "report.json", report)
    return int(not report["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--out", type=Path)
    dest.add_argument("--verify", type=Path, help="Check the replay files and original capture on CPU")
    args = parser.parse_args()
    if not sys.flags.isolated or not sys.dont_write_bytecode or sys.byteorder != "little":
        parser.error("Run with the little-endian Forge interpreter -I -B")
    if args.verify:
        sys.exit(verify(args.capture.resolve(strict=True), args.verify.resolve(strict=True)))
    sys.exit(run(args.capture.resolve(strict=True), args.out.resolve()))
