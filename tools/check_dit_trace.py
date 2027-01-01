"""Check every merged CFG step from forge_precision --trace-dit on CPU."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_block_inputs as block
import check_forge_precision
from check_sage_shapes import exact, read
from probe_sage import require_exact


def linked(root, folder, link):
    path = folder / "manifest.json"
    value, digest = read(path)
    exact(str(path), link, dict(manifest=path.relative_to(root).as_posix(), sha256=digest))
    return value


def tensors(folder, manifest, specs):
    info = manifest["tensors"]
    if set(info) != set(specs) or {p.stem for p in folder.glob("*.bin")} != set(specs):
        raise ValueError(f"{folder}: unexpected tensor files or keys")
    return {name: block.load(folder, name, info[name], spec) for name, spec in specs.items()}


def verify_detail(root, folder, link, specs, x, step, cfg, index, trace):
    name = f"block{index}"
    detail = linked(root, folder / name, link)
    exact("selected block", {k: v for k, v in detail.items() if k != "tensors"},
          dict(index=index, step=step, cfg=cfg, profile=trace["profile"],
               attention=trace["attention"], storage=trace["storage"]))
    expected = dict(specs)
    expected[name] = expected.pop("block0")
    v = tensors(folder / name, detail, expected)
    for key in ("latent", "context", "t", "x_embedder", "t_embedding_norm", "global", name):
        require_exact(key, v[key], x[key])
    require_exact("pred", v["dit.out"], x["pred"])
    previous = x[f"block{index-1}"] if index else x["x_embedder"]
    block.verify_links(v, expected, previous=previous, output=name)
    return len(v)


def verify_step(root, meta, x, step, cfg, depth, dtype):
    t = np.array(meta["timesteps"][step - 1], dtype="<f4")
    require_exact("t", x["t"], t)
    source = "noise" if meta["sigmas"][0] == 1 else "diag/initial_latent"
    if step > 1:
        source = f"step{step - 1}"
    latent = np.fromfile(root / (source + ".bin"), "<f4").reshape(meta["shapes"]["noise"])
    for i, branch in enumerate(cfg):
        require_exact("latent", x["latent"][i:i + 1], block.rounded(latent, dtype))
        prefix = "neg_" if branch else ""
        cond = np.fromfile(root / (prefix + "cond.bin"), "<f4").reshape(meta["shapes"][prefix + "cond"])
        require_exact("context", x["context"][i], block.rounded(cond, dtype))
        if step == 1 and x["pred"][i].tobytes() != (root / (prefix + "pred.bin")).read_bytes():
            raise ValueError(f"First {prefix}pred differs")
    b, t, h, w, _ = x["final_layer"].shape
    restored = x["final_layer"].reshape(b, t, h, w, 2, 2, 16).transpose(0, 6, 1, 2, 4, 3, 5)
    require_exact("unpatchify", x["pred"], restored.reshape(b, 16, t, 2*h, 2*w))
    if step == 1:
        paths = {f"block{i}": f"block{i}.bin" for i in range(depth)}
        for key in ("x_embedder", "t_embedding_norm", "final_layer"):
            paths[key] = f"diag/dit.{key}.bin"
        paths["global"] = "diag/dit.t_embedder.1.linear_2.bin"
        for key, path in paths.items():
            if x[key][cfg.index(0)].tobytes() != (root / path).read_bytes():
                raise ValueError(f"{path}: legacy bytes differ")


def verify(root, baseline=None):
    meta, _ = read(root / "manifest.json")
    result = check_forge_precision.verify(root)
    folder = root / "diag/dit"
    trace = linked(root, folder, meta["trace_dit"])
    args = meta["args"]
    depth = sum(k.startswith("block") for k in meta["shapes"])
    count = args["steps"]
    exact("trace header", {k: v for k, v in trace.items() if k not in ("steps", "inspect")},
          dict(depth=depth, profile=meta["profile"], attention=meta["attention"]["dit"],
               storage="little-endian contiguous, original dtype"))
    if (args["serial"] is not False or len(trace["steps"]) != count or len(meta["cfg_batches"]) != count
            or {p.name for p in folder.iterdir() if p.is_dir()} != {f"step{i+1}" for i in range(count)}):
        raise ValueError("Incomplete merged CFG step trace")
    inspect = [tuple(pair) for pair in trace["inspect"]]
    if len(set(inspect)) != len(inspect) or any(type(s) is not int or type(i) is not int
                                               or not 1 <= s <= count or not 0 <= i < depth for s, i in inspect):
        raise ValueError("Invalid selected blocks")
    layers, _ = read(root / "diag/layers.json")
    dtype = layers["dit"]["inputs"][0][0]
    specs = block.specs(args["height"], args["width"], meta["shapes"]["cond"][1], dtype)
    step_specs = {key: specs[key] for key in ("latent", "context", "t", "x_embedder", "t_embedding_norm", "global")}
    step_specs.update({f"block{i}": specs["block0"] for i in range(depth)})
    step_specs["pred"] = specs["dit.out"]
    step_specs["final_layer"] = dtype, [*specs["x_embedder"][1][:-1], 64]
    detail_files = 0
    for step, link in enumerate(trace["steps"], 1):
        path = folder / f"step{step}"
        record = linked(root, path, link)
        cfg = meta["cfg_batches"][step-1]
        if cfg not in ([1, 0], [0, 1]):
            raise ValueError("Missing merged CFG branch")
        exact("step", record["step"], step)
        exact("step CFG", record["cfg"], cfg)
        selected = {f"block{i}": i for s, i in inspect if s == step}
        if set(record["details"]) != set(selected) or {p.name for p in path.iterdir() if p.is_dir()} != set(selected):
            raise ValueError(f"Step {step}: missing or extra inspected blocks")
        x = tensors(path, record, step_specs)
        verify_step(root, meta, x, step, cfg, depth, dtype)
        for key, index in selected.items():
            detail_files += verify_detail(root, path, record["details"][key], specs, x, step, cfg, index, trace)
        del x
    if baseline:
        if root.resolve() == baseline.resolve():
            raise ValueError("Expected an independent capture")
        original, _ = read(baseline / "manifest.json")
        exact("baseline shapes", original["shapes"], meta["shapes"])
        for key in meta["shapes"]:
            path = key + ".bin"
            if (root / path).read_bytes() != (baseline / path).read_bytes():
                raise ValueError(f"Baseline differs at {key}")
        result["baseline_exact"] = len(meta["shapes"])
        if "trace_dit" in original:
            # Selected details may move between diagnostic runs. Their main
            # per-step tensor inventories and both CFG branches must not.
            base_folder = baseline / "diag/dit"
            other = linked(baseline, base_folder, original["trace_dit"])
            for step, (a, b) in enumerate(zip(trace["steps"], other["steps"], strict=True), 1):
                current = linked(root, folder / f"step{step}", a)
                prior = linked(baseline, base_folder / f"step{step}", b)
                for key in ("step", "cfg", "tensors"):
                    exact(f"baseline step {step} {key}", current[key], prior[key])
            result["baseline_trace_hashes"] = count * len(step_specs)
    return dict(result, steps=count, blocks=depth, files=count * len(step_specs), inspect=inspect,
                detail_files=detail_files, trace_sha256=meta["trace_dit"]["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--baseline", type=Path, help="Check every original stage against another capture")
    args = parser.parse_args()
    print(json.dumps(verify(args.capture, args.baseline), indent=2))
