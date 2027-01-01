"""Compare a native Wan decoder trace to an isolated Forge BF16 capture on CPU.

The first reference may contain only hashes for most layers. Extra captures
can supply the missing raw strips only if their full activation hashes match.
Live tensors and pre-SiLU norm replays are counted separately. This is a
fixed-latent diagnostic, independent of the image acceptance thresholds.
For a large trace use the Forge interpreter with -I -B and also pass
--large-reference pointing to its original full-network Forge capture.
Rectangular native/seams diagnostics are checked automatically when present.
Use --require-seams to reject a missing capture as well.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
from math import prod
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_sage_shapes import exact, read
from precision_bench import table, write
from trace_sage_vae import DIGESTS, LARGE_DIGESTS, bf16, check_runtime, verify_source, widen

STANDARD = (512, 512)
STRIP_ELEMS = 2**24  # Forge backend/nn/_wan_cache.py, pinned in trace_sage_vae.py.
SEAM_KEYS = tuple(f"decoder.upsamples.{i}.residual.{j}" for i in (8, 9, 10) for j in (2, 3, 4))


def specification(full, resolution=STANDARD):
    """Match the decoder's execution order, including the separate norm probes."""
    if resolution != STANDARD and resolution not in LARGE_DIGESTS:
        raise ValueError("Unsupported fixed-latent Wan resolution")
    expected = {}

    def add(key, channels, replay=False):
        expected[key] = ([h, w, channels], "norm_replay" if replay else "live")

    def residual(prefix, cin, cout):
        for i in (0, 1, 2, 3, 4, 6):
            add(f"{prefix}.residual.{i}", cin if i < 2 else cout, i in (0, 3))
        if cin != cout:
            add(prefix + ".shortcut", cout)
        add(prefix, cout)

    w, h = (n // 8 for n in resolution)
    add("conv2.in", 16)
    add("conv2", 16)
    add("decoder.conv1", 384)
    residual("decoder.middle.0", 384, 384)
    for suffix in (".norm", ".to_qkv", ".proj.in", ".proj", ""):
        add("decoder.middle.1" + suffix, 1152 if suffix == ".to_qkv" else 384)
    if full:
        residual("decoder.middle.2", 384, 384)
        channels = 384
        for i in range(15):
            key = f"decoder.upsamples.{i}"
            if i % 4 == 3:
                channels //= 2
                h *= 2
                w *= 2
                add(key + ".resample.1", channels)
                add(key, channels)
            else:
                new_channels = 384 if i == 4 else channels
                residual(key, channels, new_channels)
                channels = new_channels
        add("decoder.head.0", 96, True)
        add("decoder.head.1", 96)
        add("decoder.head.2", 3)
    w, h = resolution
    add("decoder", 3)
    return expected


def check_info(key, info, resolution=STANDARD):
    shape = info["shape"]
    w, h = resolution if resolution != STANDARD else (1152, 1152)
    if (info["layout"] != "HWC" or info["dtype"] != "bfloat16" or len(shape) != 3
            or any(type(n) != int or not 1 <= n <= cap for n, cap in zip(shape, (h, w, 1152)))
            or type(info["bytes"]) != int or info["bytes"] != 2 * prod(shape)
            or ("file" in info and info["file"] != key + ".bin")):
        raise ValueError(f"Invalid BF16 HWC metadata for {key}")


def tensor(root, key, info):
    path = root / info["file"]
    if path.resolve().parent != root or path.stat().st_size != info["bytes"]:
        raise ValueError(f"Invalid file or size: {key}")
    x = np.fromfile(path, "<u2").reshape(info["shape"])
    if ((x & 0x7f80) == 0x7f80).any():
        raise ValueError(f"Non-finite BF16: {key}")
    if "sha256" in info and hashlib.sha256(x).hexdigest() != info["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {key}")
    return x


def validate_files(root, nodes):
    expected = {n["file"] for n in nodes.values() if "file" in n}
    if expected != {p.name for p in root.glob("*.bin")}:
        raise ValueError(f"Binary file set differs from manifest in {root}")


def native_manifest(root, resolution=STANDARD):
    meta, digest = read(root / "manifest.json")
    if meta["backend"] != "cuda" or meta["byte_order"] != "little" or type(meta["all"]) != bool:
        raise ValueError("Expected native CUDA decoder trace")
    spec = specification(meta["all"], resolution)
    nodes = meta["nodes"]
    if set(nodes) != set(spec):
        raise ValueError(f"Native node set differs: {set(spec) ^ set(nodes)}")
    for i, (key, (shape, origin)) in enumerate(spec.items()):
        info = nodes[key]
        check_info(key, info, resolution)
        if (type(info["index"]) != int or info["index"] != i or info["shape"] != shape
                or info["origin"] != origin or "file" not in info):
            raise ValueError(f"Native order, shape, file or origin differs: {key}")
    validate_files(root, nodes)
    return {k: nodes[k] for k in spec}, dict(path=str(root), all=meta["all"], manifest_sha256=digest)


def strip_plan(name, height, resolution=STANDARD):
    """Return (stored start, owned start, owned end, stored end) in output rows.

    Wan strip_apply splits along input height before multiplying by the
    upsampling factor. In particular ceil(256/3)*2 is 172, not ceil(512/3).
    """
    # strip_apply uses the input channels and the scaled area, before
    # halving channels in resample.1. A residual splits its input once for
    # the entire chain. Its parent output is already assembled by Forge.
    upsample = re.fullmatch(r"decoder\.upsamples\.(\d+)\.(resample\.1|residual\.\d|shortcut)", name)
    if upsample:
        index = int(upsample[1])
        if upsample[2] == "resample.1":
            channels, halo, scale = {3: 384, 7: 384, 11: 192}[index], 1, 2
        else:
            channels = (384, 384, 384, None, 192, 384, 384, None, 192, 192, 192, None, 96, 96, 96)[index]
            halo, scale = 2, 1
    elif name.startswith("decoder.head."):
        channels, halo, scale = 96, 1, 1
    else:
        return [(0, 0, height, height)]
    w, h = resolution
    width, remainder = divmod(height * w, h)
    if remainder or height % scale or width % scale:
        raise ValueError(f"Invalid strip geometry: {name}")
    count = (height * width * channels + STRIP_ELEMS - 1) // STRIP_ELEMS
    step = max(halo, (height // scale + count - 1) // count) * scale
    return [(max(0, a - halo * scale), a, min(a + step, height), min(a + step + halo * scale, height))
            for a in range(0, height, step)]


def grouped(nodes, resolution=STANDARD):
    groups = defaultdict(list)
    for key, info in nodes.items():
        groups[info["name"]].append(key)
    for name, calls in groups.items():
        calls.sort(key=lambda k: nodes[k]["call"])
        for i, key in enumerate(calls, 1):
            if (type(nodes[key]["call"]) != int or nodes[key]["call"] != i
                    or key != (name if i == 1 else f"{name}.call{i}")):
                raise ValueError(f"Missing or repeated Forge strip: {key}")
    for name, (shape, _) in specification(True, resolution).items():
        plan = strip_plan(name, shape[0], resolution)
        if len(groups[name]) != len(plan):
            raise ValueError(f"Missing or extra Forge calls: {name}")
        for key, (lo, _, _, hi) in zip(groups[name], plan):
            if nodes[key]["shape"] != [hi - lo, *shape[1:]]:
                raise ValueError(f"Forge strip shape differs: {key}")
    return groups


def reference_manifests(roots, large=None):
    paths, records = {}, []
    nodes = source = None
    resolution = tuple(large[1]["resolution"]) if large else STANDARD
    digests = large[1]["files"] if large else DIGESTS
    for root in roots:
        meta, digest = read(root / "manifest.json")
        result, _ = read(root / "results.json")
        data, runtime = meta["nodes"], meta["runtime"]
        if (result["manifest_sha256"] != digest or result["nodes"] != len(data)
                or meta["source"]["files"] != digests or runtime["profile"] != "default"
                or runtime["attention"]["vae"] != "pytorch_attention_vae"
                or runtime["precision"]["vae"] != {"torch.bfloat16": 126892531}):
            raise ValueError(f"Incorrect reference provenance: {root}")
        if large:
            exact("large decoder source", meta["source"], large[1])
            check_runtime(runtime, large[0], large=True)
            check_endpoints(data, large[1])
        if nodes is None:
            nodes, source = data, meta["source"]
        if source != meta["source"] or set(nodes) != set(data):
            raise ValueError("Extra reference belongs to another run")
        for key, info in data.items():
            check_info(key, info, resolution)
            if (not re.fullmatch(r"[a-z0-9_.]+", key)
                    or not re.fullmatch(r"[0-9a-f]{64}", info["sha256"])
                    or any(info[k] != nodes[key][k] for k in ("name", "call", "shape", "op", "sha256"))):
                raise ValueError(f"Invalid or inconsistent reference activation: {key}")
            if "file" in info:
                tensor(root, key, info)
                paths.setdefault(key, (root, info))
        validate_files(root, data)
        records.append(dict(path=str(root), manifest_sha256=digest))
    return nodes, grouped(nodes, resolution), paths, records


def check_endpoints(nodes, source):
    """Bind the independent decoder's BF16 input/output to the original full generation."""
    w, h = source["resolution"]
    for name, path, shape in (("conv2.in", "diag/vae.input.bin", (16, h//8, w//8)),
                              ("decoder", "vae.bin", (h, w, 3))):
        raw = (Path(source["reference"]) / path).read_bytes()
        exact(path, hashlib.sha256(raw).hexdigest(), source["files"][path])
        values = np.frombuffer(raw, "<f4").reshape(shape)
        words = bf16(values)
        if not np.isfinite(values).all() or widen(words).tobytes() != raw:
            raise ValueError(f"Invalid BF16 source: {name}")
        if name == "conv2.in":
            words = np.ascontiguousarray(words.transpose(1, 2, 0))
        exact(name + " BF16 digest", nodes[name]["sha256"], hashlib.sha256(words).hexdigest())


def reference_values(name, x, nodes, keys, paths, resolution=STANDARD):
    """Return digest, optional contiguous HWC values, method.

    At an internal cut the convolution's strip-local padding can differ from
    a full image on halo rows only. A hash of a padded strip therefore cannot
    in general establish a mismatch on its owned rows.
    """
    def raw(key):
        root, info = paths[key]
        return tensor(root, key, info)

    if len(keys) == 1:
        key = keys[0]
        return nodes[key]["sha256"], raw(key) if key in paths else None, "raw" if key in paths else "sha256"
    plan = strip_plan(name, x.shape[0], resolution)
    parent = None
    if name.endswith(".resample.1"):
        parent = name.removesuffix(".resample.1")
    elif name == "decoder.head.2":
        parent = "decoder"
    if all(k in paths for k in keys):
        # Exclude both overlap regions, including any artificial padding.
        y = np.empty_like(x)
        for key, (lo, a, b, _) in zip(keys, plan, strict=True):
            y[a:b] = raw(key)[a-lo:b-lo]
        digest = hashlib.sha256(y).hexdigest()
        if parent and digest != nodes[parent]["sha256"]:
            raise ValueError(f"Reassembled strips disagree with {parent}")
        return digest, y, "strips_cropped"
    if parent:
        return nodes[parent]["sha256"], raw(parent) if parent in paths else None, "assembled_" + parent
    if all(hashlib.sha256(x[lo:hi]).hexdigest() == nodes[key]["sha256"]
           for key, (lo, _, _, hi) in zip(keys, plan, strict=True)):
        # Every row has been checked, including halos. There is no independent
        # digest for the full tensor here.
        return None, None, "strip_sha256"
    return None, None, "missing_raw_halos"


def compare_node(name, info, x, nodes, keys, paths, resolution=STANDARD):
    expected, y, method = reference_values(name, x, nodes, keys, paths, resolution)
    actual = hashlib.sha256(x).hexdigest()
    if method == "missing_raw_halos":
        status = "unverified"
    else:
        status = "equal" if method == "strip_sha256" or actual == expected else "different"
    differing = maximum = first = None
    if status == "equal":
        differing, maximum = 0, 0.0
    elif y is not None:
        mask = x != y
        differing = int(np.count_nonzero(mask))
        first = list(map(int, np.unravel_index(mask.argmax(), x.shape)))
        maximum = float(np.max(np.abs(widen(x[mask]) - widen(y[mask]))))
    return dict(index=info["index"], name=name, origin=info["origin"], status=status,
                method=method, shape=list(x.shape), elements=x.size, differing=differing,
                max_abs=maximum, first_hwc=first, native_sha256=actual,
                reference_sha256=expected, calls=keys)


def summary(rows):
    results = {}
    for origin in ("live", "norm_replay"):
        group = [r for r in rows if r["origin"] == origin]
        counts = Counter(r["status"] for r in group)
        first = next((r["name"] for r in group if r["status"] == "different"), None)
        results[origin] = dict(nodes=len(group), equal=counts["equal"], different=counts["different"],
                               unverified=counts["unverified"], first_difference=first)
    return results


def seam_inventory(native, resolution, required):
    folder = native / "seams"
    if not folder.exists() and not folder.is_symlink() and not required:
        return None
    if resolution not in ((832, 1216), (1216, 832)):
        raise ValueError("Seam rows require a rectangular Forge reference")
    if not folder.is_dir() or folder.is_symlink() or folder.resolve() != folder:
        raise ValueError(f"Missing or redirected seams directory: {folder}")
    expected = {key + ".bin" for key in SEAM_KEYS}
    actual = {path.name for path in folder.iterdir()}
    if actual != expected:
        raise ValueError(f"Seam file set differs: {actual ^ expected}")
    for file in expected:
        path = folder / file
        if not path.is_file() or path.is_symlink() or path.resolve() != path:
            raise ValueError(f"Invalid seam file: {path}")
    return folder


def compare_seams(folder, paths, resolution):
    """Compare the duplicate halo rows, not the main tensor's cropped owners."""
    width, height = (n // 2 for n in resolution)
    shape = [2, width, 192]
    rows = []
    for name in SEAM_KEYS:
        plan = strip_plan(name, height, resolution)
        cut = 2 * ((height + 2) // 3)
        if len(plan) != 3 or cut != plan[1][2] or cut != plan[2][1]:
            raise ValueError(f"Unexpected seam boundary: {name}")
        filename = name + ".bin"
        data = tensor(folder, name, dict(file=filename, shape=shape, bytes=2 * prod(shape)))
        file_hash = hashlib.sha256(data).hexdigest()
        # Call 2 stores one extra row from the C32 side, and call 3 stores
        # one from the C64 side. Each row must use that call's own padding.
        for index, (call, y) in enumerate(((2, cut), (3, cut - 1))):
            key = f"{name}.call{call}"
            if key not in paths:
                raise ValueError(f"Seams require the complete raw Forge strip: {key}")
            root, info = paths[key]
            lo, start, end, hi = plan[call - 1]
            check_info(key, info, resolution)
            source = root / (key + ".bin")
            if (info.get("file") != source.name or source.is_symlink() or source.resolve() != source
                    or info["name"] != name or info["call"] != call
                    or info["shape"] != [hi - lo, width, 192] or not info.get("sha256")
                    or not lo <= y < hi or start <= y < end):
                raise ValueError(f"Invalid seam reference: {key}")
            # tensor verifies the full strip SHA and finiteness before slicing.
            ref = tensor(root, key, info)[y - lo]
            x = data[index]
            mask = x != ref
            differing = int(np.count_nonzero(mask))
            first = [y, *map(int, np.unravel_index(mask.argmax(), x.shape))] if differing else None
            rows.append(dict(name=name, cut=cut, call=call, global_y=y, local_y=y - lo,
                             native_file=str(folder / filename), native_row=index, native_file_sha256=file_hash,
                             reference_file=str(source), strip_sha256=info["sha256"],
                             native_sha256=hashlib.sha256(x).hexdigest(),
                             reference_sha256=hashlib.sha256(ref).hexdigest(),
                             shape=list(x.shape), elements=x.size, differing=differing, first_hwc=first,
                             status="different" if differing else "equal"))
    return rows


def run(references, native, out, large_reference=None, require_seams=False):
    if (out.exists() or len(set(references)) != len(references)
            or any(out.is_relative_to(p) for p in [*references, native])):
        raise ValueError("Use distinct references and a fresh directory outside all captures")
    large, resolution = None, STANDARD
    if large_reference is not None:
        forge = Path(read(large_reference / "manifest.json")[0]["args"]["forge"]).resolve(strict=True)
        if out.is_relative_to(large_reference) or out.is_relative_to(forge.parent):
            raise ValueError("Keep outputs outside both Forge and the large capture")
        large = verify_source(large_reference, forge, large=True)
        resolution = tuple(large[1]["resolution"])
    actual, run_info = native_manifest(native, resolution)
    seams = seam_inventory(native, resolution, require_seams)
    if seams and not run_info["all"]:
        raise ValueError("Seams require a full native decoder trace")
    nodes, groups, paths, provenance = reference_manifests(references, large)
    seam_rows = compare_seams(seams, paths, resolution) if seams else []
    rows = []
    endpoints = {}
    for name, info in actual.items():
        x = tensor(native, name, info)
        rows.append(compare_node(name, info, x, nodes, groups[name], paths, resolution))
        if large and name == "conv2.in":
            z = np.ascontiguousarray(widen(x).transpose(2, 0, 1))
            endpoints["diag/vae.input.bin"] = hashlib.sha256(z).hexdigest()
        if large and name == "decoder":
            y = widen(x)
            endpoints["vae.bin"] = hashlib.sha256(y).hexdigest()
            # Diagnostic truncation of the raw decoder output. The actual CLI
            # RGB bytes and PNG are checked separately by sage_matrix.
            rgb = np.clip((y + 1.) * 127.5, 0, 255).astype(np.uint8)
            endpoints["rgb.bin"] = hashlib.sha256(rgb.astype("<f4")).hexdigest()
            endpoints["rgb_u8"] = hashlib.sha256(rgb).hexdigest()
    failures = []
    if large:
        source = large[1]
        expected = dict(source["files"], rgb_u8=source["rgb_sha256"])
        failures = [k for k in ("diag/vae.input.bin", "vae.bin", "rgb.bin", "rgb_u8")
                    if endpoints.get(k) != expected[k]]
        run_info.update(source=source, endpoint_sha256=endpoints, endpoint_errors=failures)
    out.mkdir(parents=True, exist_ok=False)
    result = summary(rows)
    report = dict(fixed_latent=True, native=run_info, references=provenance, summary=result, comparisons=rows)
    seam_failures = sum(row["status"] == "different" for row in seam_rows)
    if seam_rows:
        stats = dict(files=len(SEAM_KEYS), rows=len(seam_rows), equal=len(seam_rows) - seam_failures,
                     different=seam_failures)
        report["seams"] = dict(stats, comparisons=seam_rows)
        table(out / "seams.csv", seam_rows)
        print("seams", stats)
    write(out / "results.json", report)
    table(out / "report.csv", rows)
    for origin, stats in result.items():
        print(origin, stats)
    if failures or seam_failures or any(s["different"] for s in result.values()):
        return 1
    return 2 if any(s["unverified"] for s in result.values()) else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("reference", "native", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--extra-reference", type=Path, action="append", default=[],
                        help="Additional matching raw strips from another trace_sage_vae run")
    parser.add_argument("--large-reference", type=Path,
                        help="Original large Forge generation used with trace_sage_vae.py --large")
    parser.add_argument("--require-seams", action="store_true",
                        help="Require the extra rectangular halo rows (always checked when present)")
    args = parser.parse_args()
    refs = [p.resolve(strict=True) for p in [args.reference, *args.extra_reference]]
    return run(refs, args.native.resolve(strict=True), args.out.resolve(),
               args.large_reference.resolve(strict=True) if args.large_reference else None, args.require_seams)


if __name__ == "__main__":
    sys.exit(main())
