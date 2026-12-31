"""Verify a real, unmodified community AIO against the three split catalogs.

Development-only. Uses only Python stdlib and the native AnimaRust executable.
No model is written, converted or fetched. An optional render is a smoke test,
independent of the layer parity suite.
"""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess


DEFAULT_SHA = "8d94d08993514fae82d312b42c69ae3695f9b4ba72ad15374fb67580cebfba37"


def catalog(path):
    with path.open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        if size > 100_000_000:
            raise ValueError(f"Unexpected header length in {path}")
        data = json.loads(f.read(size))
    data.pop("__metadata__", None)
    return {name.removeprefix("net."): item["shape"] for name, item in data.items()}


def run(args):
    with args.model.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != args.sha256.lower():
        raise ValueError(f"Unexpected SHA256 {actual} for {args.model}")
    cmd = [args.cli.resolve(), "inspect", "--model", args.model, "--tensors"]
    raw = subprocess.check_output(cmd, encoding="utf-8")
    info, end = json.JSONDecoder().raw_decode(raw)
    components = {part["type"] for part in info["components"]}
    if not {"Anima/Cosmos", "Qwen", "VAE"}.issubset(components):
        raise ValueError(f"Missing integrated component in {components}")
    combined = {}
    for line in raw[end:].strip().splitlines():
        key, dims = line.split(" ", 1)
        combined[key] = json.loads(dims)
    expected = {}
    for name in (
        "Stable-diffusion/anima-base-v1.0.safetensors",
        "text_encoder/qwen_3_06b_base.safetensors",
        "VAE/qwen_image_vae.safetensors",
    ):
        expected.update(catalog(args.models / name))
    if combined != expected:
        problems = sorted(k for k in combined.keys() | expected.keys()
                          if combined.get(k) != expected.get(k))
        raise ValueError(f"{len(problems)} differing tensor shapes or keys, first {problems[:5]}")
    print(json.dumps({"sha256": actual, "matching_shapes": len(expected), "catalog": info}))
    if args.render:
        if args.render.exists():
            raise FileExistsError(f"Choose an unused output path: {args.render}")
        subprocess.run([
            args.cli.resolve(), "generate", "--model", args.model,
            "--backend", args.backend,
            "--prompt", "masterpiece, best quality, scenery, red lighthouse on a rocky coast, ocean, clouds, sunset",
            "--width", "512", "--height", "512", "--steps", "8", "--cfg", "1",
            "--seed", "1234", "--output", args.render,
        ], check=True)
        with args.render.open("rb") as f:
            header = f.read(24)
        if header[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack(">II", header[16:]) != (512, 512):
            raise ValueError("Expected a 512×512 PNG")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True, help="Forge split model root")
    parser.add_argument("--model", type=Path, required=True, help="Native integrated GGUF")
    parser.add_argument("--sha256", default=DEFAULT_SHA, help="Expected AIO SHA256")
    parser.add_argument("--render", type=Path, help="Optional path for a new smoke-test PNG")
    parser.add_argument("--backend", choices=["cuda", "vulkan"], default="cuda")
    run(parser.parse_args())
