"""Validate one CUDA CLI against seeded Forge default SM89 BF16 captures.

Use the Forge interpreter with -I -B. --verify-only reads captures on CPU
without starting either executable. --benchmark-config optionally pins the
three model hashes to a precision_bench config from the same installation.
Offline LoRA captures require --dispatch --block-inputs and ordered file
digests. The validated profile covers all ten dense projections per block.
Each run covers one DiT depth. --dit-blocks can pin it in advance.
The default scope remains 512x512. --large is an independent, explicit
Sage experiment on the standard 28-block model with Forge --dispatch.
--large-auto --attention auto requires the same kernels via default selection.
"""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_sage
import check_block_inputs
import check_dit_trace
from check_sage_shapes import exact, read, unique
import forge_bench
import mixed_matrix as matrix
import probe_sage
from precision_bench import SOLVERS, check_sage_forge, check_sage_native, sha256, write


DIT_PARAMETERS = {28: 1_956_405_248, 40: 2_786_883_584}
LARGE_RESOLUTIONS = ((768, 768), (1024, 1024), (832, 1216), (1216, 832))


def tensor_directory(path, widths):
    """Read only the safetensors directory. Reject duplicate keys and aliased payloads."""
    with Path(path).open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        file_size = f.seek(0, 2)
        if not 0 < size <= min(100_000_000, file_size - 8):
            raise ValueError(f"Invalid safetensors header size: {path}")
        f.seek(8)
        entries = json.loads(f.read(size), object_pairs_hook=unique)
    if not isinstance(entries, dict):
        raise ValueError(f"Invalid safetensors directory: {path}")
    entries.pop("__metadata__", None)
    spans = []
    for name, entry in entries.items():
        shape, offsets = entry["shape"], entry["data_offsets"]
        if (entry["dtype"] not in widths or not isinstance(shape, list)
                or any(type(n) is not int or n <= 0 for n in shape)
                or not isinstance(offsets, list) or len(offsets) != 2
                or any(type(n) is not int for n in offsets)
                or offsets[1] - offsets[0] != widths[entry["dtype"]] * math.prod(shape)):
            raise ValueError(f"Invalid dense tensor: {path} {name}")
        spans.append(offsets)
    end = 0
    for start, stop in sorted(spans):
        if start != end:
            raise ValueError(f"Non-contiguous safetensors payload: {path}")
        end = stop
    if not entries or end + 8 + size != file_size:
        raise ValueError(f"Unexpected safetensors payload size: {path}")
    return entries


def bf16_shapes(path):
    return {name: entry["shape"] for name, entry in tensor_directory(path, {"BF16": 2}).items()}


def dit_weights():
    """Expected relative names and shapes of the seven shared and twenty per-block weights."""
    shared = {"x_embedder.proj.1": [2048, 68], "t_embedding_norm": [2048],
              "t_embedder.1.linear_1": [2048, 2048], "t_embedder.1.linear_2": [6144, 2048],
              "final_layer.adaln_modulation.1": [256, 2048], "final_layer.adaln_modulation.2": [4096, 256],
              "final_layer.linear": [64, 2048]}
    block = {"mlp.layer1": [8192, 2048], "mlp.layer2": [2048, 8192]}
    for stage in ("mlp", "self_attn", "cross_attn"):
        block[f"adaln_modulation_{stage}.1"] = [256, 2048]
        block[f"adaln_modulation_{stage}.2"] = [6144, 256]
    for stage, width in (("self_attn", 2048), ("cross_attn", 1024)):
        for key in ("q", "k"):
            block[f"{stage}.{key}_norm"] = [128]
        for key in ("q", "k", "v", "output"):
            block[f"{stage}.{key}_proj"] = [2048, width if key in ("k", "v") else 2048]
    return ({k + ".weight": v for k, v in shared.items()}, {k + ".weight": v for k, v in block.items()})


PROJECTIONS = {k.removesuffix(".weight"): shape for k, shape in dit_weights()[1].items()
               if k.endswith("_proj.weight") or k.startswith("mlp.")}
MERGE_DTYPE = "torch.float16 + torch.float32 -> torch.float16"
LORA_SOURCES = {"backend/memory_management.py", "backend/patcher/base.py", "backend/patcher/lora.py",
                "modules_forge/packages/comfy/weight_adapter/lora.py", "extensions-builtin/sd_forge_lora/networks.py"}


def lora_specs(meta):
    """Keep request order, including repeated inputs. A merged target is counted only once."""
    args = meta["args"]
    specs = args["lora"]
    if not isinstance(specs, list):
        raise ValueError("Expected an ordered LoRA list")
    if not specs:
        if (meta.get("lora_merges", {}) != {} or meta.get("lora_sha256", []) != []
                or meta.get("lora_targets", []) != [] or meta.get("lora_weights", {}) != {}
                or meta.get("online_lora", False) is not False):
            raise ValueError("Unexpected LoRA metadata without adapters")
        return []
    if meta.get("online_lora") is not False or args.get("dispatch") is not True or "block_inputs" not in meta:
        raise ValueError("Expected offline LoRA capture with --dispatch --block-inputs")
    pairs = []
    for spec in specs:
        if not isinstance(spec, str):
            raise ValueError("Invalid offline LoRA argument")
        name, strength = spec.rsplit(":", 1)
        path, weight = Path(name), float(strength)
        if (not path.is_absolute() or not path.is_file() or path.suffix.lower() != ".safetensors"
                or not math.isfinite(weight) or abs(weight) > float(np.finfo("f4").max)
                or struct.unpack("<f", struct.pack("<f", weight))[0] == 0):
            raise ValueError(f"Invalid offline LoRA: {spec}")
        pairs.append([name, weight])
    return pairs


def check_lora_values(path, entries):
    # Reject NaN/Inf in source precision without first narrowing BF16 to half.
    formats = {"F16": ("<u2", 0x7c00), "BF16": ("<u2", 0x7f80), "F32": ("<u4", 0x7f800000)}
    with Path(path).open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        f.seek(8 + size)
        for key, entry in sorted(entries.items(), key=lambda item: item[1]["data_offsets"][0]):
            dtype, exponent = formats[entry["dtype"]]
            start, end = entry["data_offsets"]
            for offset in range(start, end, 1 << 20):
                length = min(end - offset, 1 << 20)
                data = f.read(length)
                if len(data) != length or ((np.frombuffer(data, dtype) & exponent) == exponent).any():
                    raise ValueError(f"Invalid or non-finite LoRA factor: {key}")


def lora_factors(path, depth):
    """Independently derive ranks from complete 28/40-layer native LoRA pairs."""
    entries = tensor_directory(path, {"F16": 2, "BF16": 2, "F32": 4})
    check_lora_values(path, entries)
    source = 40 if any(k.startswith(("lora_unet_blocks_39_", "diffusion_model.blocks.39.")) for k in entries) else 28
    if source > depth:
        raise ValueError("Cannot map a larger LoRA to a smaller DiT")
    ranks, dtypes = {}, set()
    for i in range(source):
        for name, (n, k) in PROJECTIONS.items():
            stem = f"lora_unet_blocks_{i}_{name.replace('.', '_')}"
            if stem + ".lora_down.weight" not in entries:
                stem = f"diffusion_model.blocks.{i}.{name}"
            down = entries.pop(stem + ".lora_down.weight", None)
            up = entries.pop(stem + ".lora_up.weight", None)
            alpha = entries.pop(stem + ".alpha", None)
            if (not up or not down or len(down["shape"]) != 2 or down["shape"][1] != k
                    or up["shape"] != [n, down["shape"][0]]
                    or alpha is not None and math.prod(alpha["shape"]) != 1):
                raise ValueError(f"Missing or invalid LoRA projection: {stem}")
            ranks[i, name] = down["shape"][0]
            dtypes.update([down["dtype"], up["dtype"]])
    if entries:
        raise ValueError(f"Unexpected LoRA input: {next(iter(entries))}")
    return ranks, dict(path=str(path), source_blocks=source, dtypes=sorted(dtypes), ranks=sorted(set(ranks.values())))


def lora_checks(ref, meta, depth):
    """Cross-check file shapes, actual FP32 deltas and per-target FP16 merge calls."""
    pairs = lora_specs(meta)
    if not pairs:
        return None
    targets = {f"diffusion_model.blocks.{i}.{name}.weight" for i in range(depth) for name in PROJECTIONS}
    if not isinstance(meta.get("lora_targets"), list):
        raise ValueError("Missing LoRA merge targets")
    # Different matrices can be visited independently. The order of the
    # factors contributing to any one matrix must match the request.
    exact("unique LoRA merge targets", sorted(meta["lora_targets"]), sorted(targets))
    exact("LoRA temporary and computation dtypes", meta["lora_merges"], {MERGE_DTYPE: len(targets)})
    # Forge's Anima target -> source mapping. Every adapter contributes a
    # separate matrix multiplication even when multiple adapters share a key.
    expand = (0, 1, 1, 2, 3, 3, 4, 5, 5, 6, 7, 7, 8, 9, 9, 10, 11, 11, 12, 13,
              14, 14, 15, 16, 16, 17, 18, 18, 19, 20, 20, 21, 22, 22, 23, 24, 24, 25, 26, 27)
    adapters, calls = [], Counter()
    for (path, strength), digest in zip(pairs, meta["lora_sha256"], strict=True):
        ranks, details = lora_factors(path, depth)
        adapters.append(dict(details, strength=strength, sha256=digest))
        mapping = expand if details["source_blocks"] < depth else range(depth)
        for idx in mapping:
            for name, (n, k) in PROJECTIONS.items():
                calls[n, k, ranks[idx, name]] += 1
                calls[n, k, None] += 1
    expected = []
    for (n, k, rank), count in calls.items():
        out = ["float32", n, k]
        inputs = [["float32", n, rank], ["float32", rank, k]] if rank else [out]
        expected.append(dict(path="lora", op="aten.mm.default" if rank else "aten.mul.Tensor",
                             inputs=inputs, outputs=out, count=count))
    observed = [x for x in read(ref / "diag/calls.json")[0] if x["path"] == "lora"]
    def signature(row):
        return json.dumps(row, sort_keys=True, allow_nan=False)

    exact("LoRA FP32 dispatch", sorted(observed, key=signature), sorted(expected, key=signature))
    files = meta["lora_weights"]
    exact("LoRA first-block weights", sorted(files), sorted(f"dit.blocks.0.{name}" for name in PROJECTIONS))
    for name, (n, k) in PROJECTIONS.items():
        key = f"dit.blocks.0.{name}"
        info = files[key]
        exact("LoRA BF16 weight metadata", info, dict(dtype="bfloat16", shape=[n, k], source_stride=[k, 1],
              bytes=n * k * 2, sha256=info["sha256"]))
        probe_sage.load_tensor(ref / "diag", key + ".weight", info, ("bfloat16", [n, k]))
    return dict(adapters=adapters, merged_matrices=len(targets), fp32_mm=len(targets) * len(pairs),
                temporary=MERGE_DTYPE, final_dtype="bfloat16")


def model_depth(meta):
    """Cross-check the actual checkpoint inventory with the parameters loaded by Forge."""
    dit, text, vae = map(bf16_shapes, meta["models"])
    canonical = set()
    weights, positions, adapter = {}, {}, 0
    for key, shape in dit.items():
        name = key.removeprefix("model.diffusion_model.").removeprefix("diffusion_model.").removeprefix("net.")
        if name in canonical:
            raise ValueError(f"Duplicate canonical tensor: {name}")
        canonical.add(name)
        if name.startswith("llm_adapter."):
            adapter += math.prod(shape)
        elif name.startswith("pos_embedder."):
            positions[name] = shape
        else:
            weights[name] = shape
    if positions:
        # 2.9B stores these buffers, which Forge excludes from named_parameters().
        exact("position buffers", positions, {"pos_embedder.dim_spatial_range": [21],
              "pos_embedder.dim_temporal_range": [22], "pos_embedder.seq": [256]})
    indices = {key.split(".")[1] for key in weights if key.startswith("blocks.")}
    depth = len(indices)
    if depth not in DIT_PARAMETERS or indices != {str(i) for i in range(depth)}:
        raise ValueError("Expected 28 or 40 consecutive DiT blocks starting at zero")
    shared, block = dit_weights()
    expected = {**shared, **{f"blocks.{i}.{k}": v for i in range(depth) for k, v in block.items()}}
    exact("DiT weights and shapes", weights, expected)

    def total(tensors):
        return sum(map(math.prod, tensors.values()))

    params = total(weights)
    exact("DiT parameter count", params, DIT_PARAMETERS[depth])
    exact("adapter parameter count", adapter, 134_663_680)
    exact("Forge BF16 component counts", meta["precision"],
          {name: {"torch.bfloat16": count} for name, count in
           (("dit", params), ("text", total(text) + adapter), ("vae", total(vae)))})
    return depth


def stage_shapes(meta, depth):
    """Derive the entire root inventory independently of the manifest's block and step keys."""
    h, w = meta["args"]["height"], meta["args"]["width"]
    latent = [1, 16, 1, h // 8, w // 8]
    tokens = (h // 16) * (w // 16)
    expected = dict(noise=latent, pred=latent, neg_pred=latent, rope=[1, tokens, 16, 128],
                    attn=[1, tokens, 2048], vae=[h, w, 3], rgb=[h, w, 3])
    for prefix in ("", "neg_"):
        for key in ("qwen_ids", "t5_ids"):
            name = prefix + key
            ids = meta["shapes"].get(name)
            if not isinstance(ids, list) or len(ids) != 2 or type(ids[1]) is not int or ids[1] <= 0:
                raise ValueError(f"Invalid token dimensions: {name}")
            expected[name] = [1, ids[1]]
        expected[prefix + "text"] = [1, expected[prefix + "qwen_ids"][1], 1024]
        expected[prefix + "cond"] = [1, 512, 1024]
    expected.update({f"block{i}": [1, 1, h // 16, w // 16, 2048] for i in range(depth)})
    expected.update({f"step{i+1}": latent for i in range(meta["args"]["steps"])})
    exact("root stages and shapes", meta["shapes"], expected)


def command(exe, folder, meta, attention="sage", *, large=False, large_auto=False):
    if attention not in ("auto", "sage"):
        raise ValueError("Sage validation requires --attention auto or sage")
    check_sage_forge(meta)
    a = meta["args"]
    lora_specs(meta)
    size = a["width"], a["height"]
    if any(type(v) is not int for v in size):
        raise ValueError("Expected integer image dimensions")
    if large_auto and (not large or attention != "auto"):
        raise ValueError("The Auto large geometry check requires Auto attention")
    if large:
        if (size not in LARGE_RESOLUTIONS or attention != ("auto" if large_auto else "sage") or a["lora"]
                or (a["steps"], a["sampler"], a["scheduler"], a["cfg"], a["shift"]) !=
                   (12, "dpmpp-2m", "normal", 4., 1.) or a.get("dispatch") is not True):
            raise ValueError("Expected a supported large resolution, matching attention, Forge --dispatch, "
                             "12-step DPM++ 2M Normal, CFG 4, shift 1 and no LoRA")
        models = Path(a["forge"]) / "models"
        exact("standard Forge model paths", meta["models"], [str((models / f).resolve()) for f in forge_bench.FILES])
    elif size != (512, 512):
        raise ValueError("Expected 512x512. Use --large for the separate Sage experiment")
    if (a["serial"] is not False
            or not math.isfinite(a["cfg"]) or a["cfg"] <= 1
            or type(a["steps"]) is not int or not 1 <= a["steps"] <= 1000
            or type(a["seed"]) is not int or not 0 <= a["seed"] < 2**32):
        raise ValueError("Expected supported step count, CPU seed and batched CFG > 1")
    solver = a["sampler"]
    if solver not in SOLVERS or a["scheduler"] != SOLVERS[solver]:
        raise ValueError("Unsupported sampler/scheduler pair")
    name, scheduler, function = forge_bench.SOLVERS[solver]
    exact("sampler function", meta["sampler_function"], function or "sample_euler")
    expected = (f"Steps: {a['steps']}, Sampler: {name}, Schedule type: {scheduler}, "
                f"CFG scale: {a['cfg']}, Seed: {a['seed']}, Size: {a['width']}x{a['height']},")
    if expected not in meta["infotext"].splitlines()[-1] or f"RNG: CPU, Shift: {a['shift']}," not in meta["infotext"]:
        raise ValueError("Sampling parameters disagree with Forge infotext")
    argv, batch = matrix.launch(exe, "cuda", folder, meta)
    if batch != 2:
        raise ValueError("Sage requires two CFG branches")
    exact("CLI LoRA order", [argv[i+1] for i, arg in enumerate(argv) if arg == "--lora"], a["lora"])
    exact("CLI offline merge flag", argv.count("--merge-lora"), int(bool(a["lora"])))
    return [*argv, "--attention", attention, "--device", "0"]


def source_checks(ref, meta, depth=None):
    results, _ = read(ref / "results.json")
    elapsed = results.pop("process_seconds")
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("Invalid Forge process duration")
    exact("Forge worker results", results, meta)
    env, _ = read(ref / "environment.json")
    check_sage_forge(env)
    exact("Forge environment", {k: meta[k] for k in env}, env)
    exact("default Forge flags", meta["flags"],
          [f for f in forge_bench.FLAGS if not f.startswith(("--fp16-", "--use-"))])
    forge = Path(meta["args"]["forge"]).resolve(strict=True)
    sources = meta["sources"]
    required = {"backend/attention.py", "backend/nn/anima.py", "backend/nn/llm/llama.py",
                "backend/nn/wan_vae.py", "modules_forge/packages/k_diffusion/sampling.py"}
    if meta["args"]["lora"]:
        required.update(LORA_SOURCES)
    if not required.issubset(sources):
        raise ValueError("Missing Forge source hashes")
    for key, digest in sources.items():
        path = (forge / key).resolve(strict=True)
        if not path.is_relative_to(forge) or sha256(path) != digest:
            raise ValueError(f"Different Forge source: {key}")
    layers, layer_sha = read(ref / "diag/layers.json")
    h, w = meta["args"]["height"], meta["args"]["width"]
    latent = ["bfloat16", 2, 16, 1, h // 8, w // 8]
    exact("DiT input", layers["dit"]["inputs"], [latent, ["float32", 2]])
    exact("DiT output", layers["dit"]["outputs"], latent)
    exact("context", layers["dit"]["kwargs"]["context"], ["bfloat16", 2, 1, 512, 1024])
    if depth is not None:
        outputs = {k: v["outputs"] for k, v in layers.items() if k.startswith("dit.blocks.") and k.count(".") == 2}
        exact("Forge block layers", outputs,
              {f"dit.blocks.{i}": ["bfloat16", 2, 1, h // 16, w // 16, 2048] for i in range(depth)})
        if meta["args"]["lora"]:
            for i in range(depth):
                for name, shape in PROJECTIONS.items():
                    key = f"dit.blocks.{i}.{name}"
                    exact(f"merged {key} dtype and shape", layers[key]["weight"], ["bfloat16", *shape])
    exact("VAE input", layers["vae.decoder"]["inputs"], [["bfloat16", 1, 16, 1, h // 8, w // 8]])
    exact("VAE output", layers["vae.decoder"]["outputs"], [["bfloat16", 1, 3, 1, h, w]])
    return layer_sha


def model_checks(meta, benchmark, cache):
    paths = meta["models"]
    pairs = lora_specs(meta)
    if benchmark is not None:
        exact("benchmark model paths", paths, benchmark["files"])
        exact("benchmark LoRA order and strengths", pairs, benchmark.get("lora", []))
    hashes = {}
    for name in paths:
        path = Path(name)
        stat = path.stat()
        key = stat.st_size, stat.st_mtime_ns
        if name not in cache:
            cache[name] = key, sha256(path)
        saved, hashes[name] = cache[name]
        if saved != key or (benchmark is not None and benchmark["sha256"][name] != hashes[name]):
            raise ValueError(f"Changed model file: {name}")
    if pairs:
        # Never reuse a cached digest for a small adapter, even if the file
        # size and mtime survived a replacement between preflight and launch.
        digests = [sha256(Path(name)) for name, _ in pairs]
        exact("ordered LoRA SHA-256", digests, meta["lora_sha256"])
        if benchmark is not None:
            exact("benchmark LoRA SHA-256", digests, [benchmark["sha256"][name] for name, _ in pairs])
    return hashes


def fingerprints(ref, meta):
    extra = []
    if meta["args"]["lora"]:
        extra = ["diag/calls.json", *(f"diag/dit.blocks.0.{name}.weight.bin" for name in PROJECTIONS)]
    elif (meta["args"]["width"], meta["args"]["height"]) in LARGE_RESOLUTIONS:
        extra = ["diag/calls.json"]
    return {name: sha256(ref / name) for name in
            ("manifest.json", "results.json", "environment.json", "diag/layers.json", "result.png",
             *extra, *(k + ".bin" for k in meta["shapes"]))}


def large_dispatch(ref, meta, depth):
    """The Forge dispatch hook counts the first and last denoising steps together."""
    a = meta["args"]
    exact("large model depth", depth, 28)
    exact("large dispatch capture", a.get("dispatch"), True)
    rows, digest = read(ref / "diag/calls.json")
    queries = (a["width"] // 16) * (a["height"] // 16)
    calls = [r for r in rows if r["op"].startswith("sageattention_qattn_")]
    expected = {}
    for kind, keys in (("self_attn", queries), ("cross_attn", 512)):
        specs = probe_sage.specs(2, queries, keys)
        names = ("q_int8", "k_int8", "v_fp8", "out", "q_scale", "k_scale", "v_scale")
        inputs = [[specs[key][0], *specs[key][1]] for key in names]
        for i in range(depth):
            path = f"dit.blocks.{i}.{kind}"
            expected[path] = dict(path=path, op=probe_sage.KERNEL, inputs=inputs,
                                  outputs=["float32", 0], count=2)
    exact("SM89 dispatch paths", sorted(r["path"] for r in calls), sorted(expected))
    for row in calls:
        exact(f"SM89 dispatch {row['path']}", row, expected[row["path"]])
    return dict(kernel=probe_sage.KERNEL, queries=queries, calls=sum(r["count"] for r in calls),
                observed_steps=[1, a["steps"]], sha256=digest)


def preflight(ref, meta, benchmark, cache):
    models = model_checks(meta, benchmark, cache)
    depth = model_depth(meta)
    stage_shapes(meta, depth)
    layers = source_checks(ref, meta, depth)
    adapters = lora_checks(ref, meta, depth)
    if "block_inputs" in meta:
        checks = check_block_inputs.verify(ref)
    else:
        checks = matrix.verify(ref)
    if "trace_dit" in meta:
        checks["dit"] = check_dit_trace.verify(ref)
    if "sage" in meta:
        _, checks["sage"] = bench_sage.preflight(ref, meta)
    if adapters:
        checks["lora"] = adapters
    exact("reference node count", checks["nodes"], 15 + depth + meta["args"]["steps"])
    exact("root stage files", sorted(p.stem for p in ref.glob("*.bin")), sorted(meta["shapes"]))
    hashes = fingerprints(ref, meta)
    exact("layer digest", hashes["diag/layers.json"], layers)
    if (meta["args"]["width"], meta["args"]["height"]) in LARGE_RESOLUTIONS:
        checks["dispatch"] = large_dispatch(ref, meta, depth)
        exact("dispatch digest", hashes["diag/calls.json"], checks["dispatch"]["sha256"])
    return dict(checks, dit_blocks=depth, model_sha256=models, files_sha256=hashes)


def check_large_cli(stats, meta, depth):
    # Both explicit Sage and Auto must report this exact geometry and route.
    w, h = meta["args"]["width"], meta["args"]["height"]
    if (w, h) not in LARGE_RESOLUTIONS or depth != 28:
        raise ValueError("Expected a standard 28-block large resolution experiment")
    plan = stats["precision"]
    expected = dict(mode="auto", sage=True, accelerated_bf16=True, dit_blocks=28, dit="bf16",
                    source_text_weights=True, text="fp32-dense", residual="bf16", sampler="fp32",
                    quantized=False, resolution=[w, h], condition_rows=512, fallback=None)
    for key, value in expected.items():
        if key not in plan:
            raise ValueError(f"Missing large Sage {key}")
        exact(f"large Sage {key}", plan[key], value)
    for key, markers in (("attention", ("SageAttention", "SM89", "INT8", "E4M3FN")),
                         ("gemm", ("cuBLASLt", "BF16", "FP32")),
                         ("vae", ("BF16", "FP32")), ("vae_attention", ("BF16", "FP32"))):
        if not isinstance(plan.get(key), str) or any(marker not in plan[key] for marker in markers):
            raise ValueError(f"Unexpected CUDA Sage {key} kernel")
    exact("large Sage memory", stats["memory"], "High")


def check_cli(stats, meta, depth=None, *, large=False):
    if depth is None:
        depth = model_depth(meta)
    exact("Sage backend", stats["backend"], "cuda")
    exact("active Sage route", stats["precision"].get("sage"), True)
    if large:
        check_large_cli(stats, meta, depth)
    else:
        check_sage_native(stats["precision"], [stats])
    if depth != 28 or "dit_blocks" in stats["precision"]:
        exact("CLI dit_blocks", stats["precision"].get("dit_blocks"), depth)
    pairs = lora_specs(meta)
    if pairs or any(key in stats for key in ("loras", "merge_lora", "merged_matrices")):
        exact("CLI merge_lora", stats.get("merge_lora"), bool(pairs))
        exact("CLI merged_matrices", stats.get("merged_matrices"), depth * len(PROJECTIONS) if pairs else 0)
        items = stats.get("loras")
        if not isinstance(items, list) or len(items) != len(pairs):
            raise ValueError("Unexpected CLI LoRA count")
        for (name, weight), item in zip(pairs, items):
            # Rust parses strengths as f32. Compare those bits regardless of
            # whether the JSON serializer widened the printed value to f64.
            value = item.get("strength")
            if (item.get("path") != name or type(value) not in (float, int) or not math.isfinite(value)
                    or struct.pack("<f", value) != struct.pack("<f", weight)):
                raise ValueError("Unexpected CLI LoRA order or strength")
    exact("CUDA device name", stats["device_name"], meta["gpu"])
    exact("Sage condition length", stats["precision"]["condition_rows"], 512)
    exact("CFG batch", stats["cfg_batch"], 2)
    if (len(stats["steps_s"]) != meta["args"]["steps"]
            or any(not math.isfinite(t) or t < 0 for t in stats["steps_s"])):
        raise ValueError("Invalid CLI step timings")


def run_case(args, ref, folder, config, benchmark, cache, expected_depth=None):
    rows, errors = [], []
    job = dict(case=ref.name, reference=str(ref), backend="cuda", attention=config["attention"], errors=errors,
               strict_precision_match=False)
    try:
        meta, digest = read(ref / "manifest.json")
        job["manifest_sha256"] = digest
        json.dumps(meta, allow_nan=False)
        large = config.get("large", False)
        argv = command(args.exe, folder, meta, config["attention"], large=large,
                       large_auto=config.get("large_auto", False))
        job.update(args=meta["args"], forge_precision=meta["precision"],
                   forge_attention=meta["attention"], sm=meta["sm"])
        checks = preflight(ref, meta, benchmark, cache)
        exact("reference manifest digest", checks["files_sha256"]["manifest.json"], digest)
        job["checks"] = checks
        depth = job["dit_blocks"] = checks["dit_blocks"]
        if expected_depth is not None:
            exact("DiT depth for this run", depth, expected_depth)
        if not args.verify_only:
            exact("benchmark_inputs SHA-256", sha256(args.inputs), config["inputs_sha256"])
            checks["native"] = matrix.check_draws(args.inputs, ref, meta)
            exact("CLI SHA-256", sha256(args.exe), config["exe_sha256"])
            write(folder / "launch.json", dict(argv=argv, manifest_sha256=digest))
            try:
                stats, problems = matrix.execute(argv, folder, meta, "cuda", 2)
                json.dumps(stats, allow_nan=False)
                job["stats"] = stats
                errors.extend(problems)
                stdout = folder / "stdout.jsonl"
                if stdout.is_file():
                    exact("CLI output", read(stdout)[0], stats)  # Also reject duplicate JSON fields.
                check_cli(stats, meta, depth, large=large)
            except Exception as exc:
                errors.append(f"CLI: {exc}")
            # Preserve every failed or missing stage, even for a partial CLI trace.
            rows.extend(matrix.stages(ref, folder, meta["shapes"], config["limits"]))
            if len(rows) != checks["nodes"]:
                errors.append("Incomplete comparison")
            if sorted(p.stem for p in (folder / "trace").glob("*.bin")) != sorted(meta["shapes"]):
                errors.append("Unexpected CLI trace stage inventory")
            exact("CLI changed during sampling", sha256(args.exe), config["exe_sha256"])
            exact("reference changed during sampling", fingerprints(ref, meta), checks["files_sha256"])
            model_checks(meta, benchmark, cache)
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    failed = [r["stage"] for r in rows if r["errors"]]
    job.update(passed=not (failed or errors), nodes=len(rows), exact=sum(r["exact"] for r in rows),
               failed=failed, first_failure=next(iter(failed), None))
    return job, rows


def run(args):
    refs = args.references
    if len(set(refs)) != len(refs):
        raise ValueError("Duplicate reference path")
    limits, limits_sha = read(matrix.LIMITS)
    benchmark, config_sha = read(args.benchmark_config) if args.benchmark_config else (None, None)
    depth = getattr(args, "dit_blocks", None)
    large_auto = getattr(args, "large_auto", False)
    large = getattr(args, "large", False) or large_auto
    if large:
        if depth not in (None, 28) or args.attention != ("auto" if large_auto else "sage"):
            raise ValueError("Large checks require 28 blocks and a matching --attention mode")
        depth = 28
    config = dict(backend="cuda", precision="auto", attention=args.attention, memory="high",
                  requested_dit_blocks=depth,
                  verify_only=args.verify_only, references=list(map(str, refs)),
                  limits=limits, limits_sha256=limits_sha, benchmark_config_sha256=config_sha,
                  benchmark_config=str(args.benchmark_config) if benchmark else None,
                  model_digest_source="benchmark config" if benchmark else "current files only")
    if large:
        config["large"] = True
        if large_auto:
            config["large_auto"] = True
    if not args.verify_only:
        config.update(exe=str(args.exe), exe_sha256=sha256(args.exe),
                      inputs=str(args.inputs), inputs_sha256=sha256(args.inputs))
    for ref in refs:
        if args.out.is_relative_to(ref):
            raise ValueError("Write outside the reference directories")
        try:
            meta, _ = read(ref / "manifest.json")
            install = Path(meta["args"]["forge"]).resolve().parent
        except (OSError, ValueError, KeyError, TypeError):
            continue  # Record the unreadable case in the output and continue.
        if args.out.is_relative_to(install):
            raise ValueError("Write outside the Forge installation")
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "config.json", config)
    jobs, cache = [], {}
    with ((args.out / "summary.jsonl").open("x", encoding="utf-8") as log,
          (args.out / "metrics.csv").open("x", encoding="utf-8", newline="") as out):
        dimensions = ["width", "height"] if large else []
        table = csv.DictWriter(out, fieldnames=["index", "case", "seed", "sampler", "passed", "stage",
                               "stage_passed", "exact", *matrix.METRICS, "errors", "case_errors", "dit_blocks",
                               *dimensions],
                               lineterminator="\n")
        table.writeheader()
        for index, ref in enumerate(refs, 1):
            folder = args.out / f"{index:03}-{ref.name}"
            folder.mkdir()
            job, rows = run_case(args, ref, folder, config, benchmark, cache, depth)
            if depth is None:
                depth = job.get("dit_blocks")
            job.update(index=index, directory=folder.name)
            jobs.append(job)
            write(folder / "report.json", dict(job, stages=rows))
            print(json.dumps(job, allow_nan=False), file=log, flush=True)
            a = job.get("args", {})
            for row in rows or [{}]:
                table.writerow(dict(index=index, case=ref.name, seed=a.get("seed"), sampler=a.get("sampler"),
                                    **{d: a.get(d) for d in dimensions},
                                    passed=job["passed"], stage=row.get("stage"),
                                    stage_passed=not row["errors"] if row else None, exact=row.get("exact"),
                                    **row.get("metrics", {}), errors=" | ".join(row.get("errors", [])),
                                    case_errors=" | ".join(job["errors"]), dit_blocks=job.get("dit_blocks")))
            out.flush()
            scope = (f"reference only: {job.get('checks', {}).get('nodes', 0)} nodes" if args.verify_only
                     else f"{job['exact']}/{job['nodes']} exact")
            print(folder.name, "PASS" if job["passed"] else "FAIL", scope,
                  "failed", job["failed"], *job["errors"], flush=True)
    passed = all(j["passed"] for j in jobs)
    write(args.out / "report.json", dict(config=config, jobs=jobs, passed=passed, dit_blocks=depth,
                                         strict_precision_match=False, free_sampling=not args.verify_only))
    return int(not passed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--references", nargs="+", type=Path, required=True)
    p.add_argument("--exe", type=Path, default=Path("target/release/anima-cli" + matrix.SUFFIX))
    p.add_argument("--inputs", type=Path, default=Path("target/release/examples/benchmark_inputs" + matrix.SUFFIX))
    p.add_argument("--benchmark-config", type=Path)
    p.add_argument("--dit-blocks", type=int, choices=tuple(DIT_PARAMETERS),
                   help="Require one depth. By default the first valid checkpoint determines it.")
    p.add_argument("--attention", choices=("auto", "sage"), default="sage",
                   help="Both modes require the actual CUDA SM89 Sage pipeline, including auto")
    geometry = p.add_mutually_exclusive_group()
    geometry.add_argument("--large-auto", action="store_true",
                          help="Require --attention auto to select the full large 28-block Sage pipeline.")
    geometry.add_argument("--large", action="store_true",
                   help="Separate --attention sage experiment on 768x768, 1024x1024, 832x1216 or 1216x832. "
                        "Use Forge --dispatch, standard 28 blocks and 12-step DPM++ 2M Normal.")
    p.add_argument("--verify-only", action="store_true", help="Check references only, CPU, no Rust commands")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out = args.out.resolve()
    args.references = [ref.resolve() for ref in args.references]
    args.exe, args.inputs = args.exe.resolve(), args.inputs.resolve()
    if args.benchmark_config:
        args.benchmark_config = args.benchmark_config.resolve()
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
