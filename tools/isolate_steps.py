"""Compare free-running drift with one-step errors on shared Rust latents."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from compare import metrics, raw


def analyze(reference, native, replay):
    ref = json.loads((reference / "manifest.json").read_text("utf-8"))
    local = json.loads((replay / "manifest.json").read_text("utf-8"))
    if ref.get("step_inputs_sha256") or not local.get("step_inputs_sha256"):
        raise ValueError("Expected a full reference followed by a --step-inputs replay")
    for key in ("model", "text_encoder", "sampler", "scheduler", "steps", "shift", "cfg", "seed",
                "rng", "noise", "width", "height", "prompt", "negative", "lora", "math_sdpa"):
        if ref["args"].get(key, False) != local["args"].get(key, False):
            raise ValueError(f"Replay parameter {key} differs from the full reference")
    if not ref["shapes"]["noise"] == local["shapes"]["noise"]:
        raise ValueError("Inconsistent latent shapes")
    if any(local["sources"].get(k) != v for k, v in ref["sources"].items()):
        raise ValueError("Forge reference sources changed")
    shape = ref["shapes"]["noise"]
    out = []
    for i in range(ref["args"]["steps"]):
        key = f"step{i}" if i else "noise"
        source = native / f"{key}.bin"
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if local["step_inputs_sha256"][key] != digest:
            raise ValueError(f"Stale step replay: {source}")
        target = f"step{i+1}"
        candidate = raw(native, target, shape)
        drift = metrics(raw(reference, target, shape), candidate)
        single = metrics(raw(replay, target, shape), candidate)
        out.append({
            "step": i + 1,
            "sigma": local["sigmas"][i],
            "sigma_next": local["sigmas"][i + 1],
            "input_sha256": digest,
            **{f"free_{k}": v for k, v in drift.items()},
            **{f"local_{k}": v for k, v in single.items()},
        })
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Normal reference.py run")
    parser.add_argument("native", type=Path, help="Rust --dump directory")
    parser.add_argument("replay", type=Path, help="reference.py --step-inputs output")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    rows = analyze(args.reference, args.native, args.replay)
    print(f"{'step':>4} {'sigma':>10} {'free_rel':>11} {'local_rel':>11} {'local_rmse':>11} {'local_max':>11}")
    for row in rows:
        print(f"{row['step']:4} {row['sigma']:10.6f} {row['free_relative_rmse']:11.6g} "
              f"{row['local_relative_rmse']:11.6g} {row['local_rmse']:11.6g} "
              f"{row['local_max_abs']:11.6g}")
    if args.csv:
        with args.csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
