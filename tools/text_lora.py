"""Development-only Forge text LoRA oracle and native GPU trace comparison."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import compare
import reference as ref
from safetensors import safe_open
import torch


def text_model(root):
    _, llama, _, _, tokens, _ = ref.modules(root)
    config = root / "backend/huggingface/circlestone-labs/Anima"
    common = dict(pad_with_end=False, has_start_token=False, pad_to_max_length=False,
                  max_length=99999999, min_length=1)
    qtok = tokens.SDTokenizer(
        ref.Qwen2Tokenizer.from_pretrained(config / "tokenizer", local_files_only=True),
        has_end_token=False, pad_token=151643, **common)
    ttok = tokens.SDTokenizer(
        ref.T5TokenizerFast.from_pretrained(config / "tokenizer_2", local_files_only=True), **common)
    models = root / "models"
    state = ref.load_file(models / "text_encoder/qwen_3_06b_base.safetensors")
    with safe_open(models / "Stable-diffusion/anima-base-v1.0.safetensors", framework="pt") as f:
        state.update({k.removeprefix("net."): f.get_tensor(k) for k in f.keys()
                      if k.startswith("net.llm_adapter.")})
    return SimpleNamespace(te=ref.populate(llama.Qwen3_06B({}), state), qtok=qtok, ttok=ttok)


def attach(te, path, strength):
    # Resolve the installed Forge layer names directly. Require all seven
    # projections per block and account for the entire lora_te_ namespace.
    used = set()
    with safe_open(path, framework="pt") as f:
        for i in range(28):
            for proj in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                         "self_attn.o_proj", "mlp.down_proj", "mlp.gate_proj", "mlp.up_proj"):
                name = f"layers.{i}.{proj}"
                layer = te.get_submodule("model." + name)
                stem = "lora_te_" + name.replace(".", "_")
                keys = [stem + suffix for suffix in (".lora_down.weight", ".lora_up.weight", ".alpha")]
                down, up, alpha = map(f.get_tensor, keys)
                rank = down.shape[0]
                if (not isinstance(layer, ref.ReferenceLinear) or not rank
                        or down.shape != (rank, layer.in_features)
                        or up.shape != (layer.out_features, rank)
                        or alpha.numel() != 1 or not math.isfinite(float(alpha))):
                    raise ValueError(f"Bad pair {stem}")
                scale = strength * float(alpha) / rank
                layer.adapters = [(down.cuda().half(), up.cuda().half(), scale)] if scale else []
                used.update(keys)
        if used != {k for k in f.keys() if k.startswith("lora_te")}:
            raise ValueError("Unresolved text adapter keys")


@torch.inference_mode()
def reference(args):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = text_model(args.forge)
    for case, strength in [("base", None), ("active", 0.8), ("zero", 0.0)]:
        folder = args.output / "reference" / case
        folder.mkdir(parents=True)
        if strength is not None:
            attach(model.te, args.lora, strength)
        trace = ref.Trace(folder, True)
        ref.encode(model, ref.DEFAULT_PROMPT, trace)
        ref.encode(model, args.negative, trace, "neg_")
        manifest = {"args": {"model": "anima-base-v1.0", "lora": strength},
                    "shapes": trace.shapes, "sources": ref.SOURCES}
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), "utf-8")
    return trace.shapes


def changes(folder, shapes):
    rows = {}
    for key, shape in shapes.items():
        before, active, zero = [compare.raw(folder / case, key, shape)
                                for case in ("base", "active", "zero")]
        if before.tobytes() != zero.tobytes():
            raise ValueError(f"{folder.name}/{key} did not recover bitwise at strength zero")
        row = compare.metrics(before, active)
        if (row["max_abs"] == 0) != key.endswith("_ids"):
            raise ValueError(f"{folder.name}/{key} unexpected response to nonzero strength")
        rows[key] = row
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--forge", type=Path, required=True)
    p.add_argument("--lora", type=Path, required=True)
    p.add_argument("--exe", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--backend", choices=("cuda", "vulkan"), nargs="+", default=["cuda", "vulkan"])
    args = p.parse_args()
    args.negative = "low quality, blurry, worst quality"
    if args.output.resolve().is_relative_to(args.forge.resolve().parent):
        p.error("Choose an output folder outside Forge")
    args.output.mkdir(parents=True, exist_ok=False)
    limits = json.loads(Path(__file__).with_name("fp16-flow.json").read_text("utf-8"))
    shapes = reference(args)
    torch.cuda.empty_cache()
    oracle = args.output / "reference"
    results = {"reference_changes": changes(oracle, shapes)}
    errors = []
    for backend in args.backend:
        native = args.output / backend
        env = dict(os.environ, ANIMA_MODELS=str(args.forge / "models"),
                   ANIMA_TEXT_LORA=str(args.lora), ANIMA_TRACE=str(native),
                   ANIMA_PROMPT=ref.DEFAULT_PROMPT, ANIMA_NEGATIVE=args.negative)
        subprocess.run([args.exe, backend], env=env, check=True)
        results[backend] = {"changes": changes(native, shapes)}
        for case in ("base", "active", "zero"):
            report = compare.compare(oracle / case, native / case, limits=limits)
            results[backend][case] = report["metrics"]
            errors.extend(f"{backend}/{case} {e}" for e in report["errors"])
    results.update(errors=errors, limits=limits, shapes=shapes)
    (args.output / "report.json").write_text(json.dumps(results, indent=2, allow_nan=False), "utf-8")
    if errors:
        raise SystemExit("\n".join(errors))
    print("Text LoRA checks passed for", ", ".join(args.backend))


if __name__ == "__main__":
    main()
