"""Infer an FP32 rank-eight reduction tree, then check real Forge products."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np


def reduction(probes, rank):
    # For each triple, exactly one placement of 1 survives cancellation of
    # +2**27 and -2**27. The latter two must share the earlier parent.
    ancestors = {pair: set(pair) for pair in combinations(range(rank), 2)}
    for triple, result in zip(combinations(range(rank), 3), probes, strict=True):
        if sorted(result) != [0, 0, 1]:
            raise ValueError(f"No unique pair at {triple}: {result}")
        outsider = triple[list(result).index(1)]
        for pair in combinations(triple, 2):
            if outsider in pair:
                ancestors[pair].update(triple)

    def resolve(group):
        if len(group) == 1:
            return next(iter(group))
        first = min(group)
        left = {first}
        for other in group - left:
            parents = ancestors[first, other]
            if not parents <= group:
                raise ValueError("Inconsistent parent groups")
            if parents < group:
                left.update(parents)
        if left == group:
            raise ValueError("No binary reduction fits the measurements")
        return [resolve(left), resolve(group - left)]

    return resolve(set(range(rank)))


def probe(m, k, n):
    import torch
    rows = []
    for triple in combinations(range(k), 3):
        for outsider in triple:
            row = [0.] * k
            first, second = (i for i in triple if i != outsider)
            row[first], row[second], row[outsider] = 2.**27, -(2.**27), 1.
            rows.append(row)
    if len(rows) > m:
        raise ValueError("Insufficient rows")
    a = torch.zeros((m, k), dtype=torch.float32, device="cuda")
    a[:len(rows)] = torch.tensor(rows, dtype=torch.float32, device="cuda")
    b = torch.ones((k, n), dtype=torch.float32, device="cuda")
    out = torch.mm(a, b)[:len(rows)].cpu().numpy()
    if not (out == out[:, :1]).all():
        raise ValueError("Nonuniform column reductions")
    measurements = out[:, 0].reshape(-1, 3).tolist()
    return reduction(measurements, k), measurements


def replay(tensors, order):
    def dot(node, start, stop):
        if isinstance(node, int):
            return tensors["up"][start:stop, node:node+1] * tensors["down"][node:node+1]
        left, right = node
        return dot(left, start, stop) + dot(right, start, stop)

    expected = tensors["mm"]
    errors = 0
    for start in range(0, len(expected), 128):
        result = dot(order, start, start + 128)
        errors += int((result.view("u4") != expected[start:start+128].view("u4")).sum())
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    info = json.loads((a.reference / "manifest.json").read_bytes())
    if a.out.exists() or a.out.resolve().is_relative_to(Path(info["args"]["forge"]).resolve().parent):
        parser.error("Choose a new output outside Forge")
    import torch
    if (info["gpu"] != torch.cuda.get_device_name() or info["torch"] != str(torch.__version__)
            or info["allow_tf32"]):
        parser.error("Match the original GPU, PyTorch version and FP32 policy")
    torch.backends.cuda.matmul.allow_tf32 = False
    records = {}
    for key, data in info["lora_mm"].items():
        m, k, n = map(int, key.split("-"))
        if k != 8 or data["device"] != "cuda:0":
            raise ValueError((key, data["device"]))
        inputs = {}
        for name, shape in (("up", [m, k]), ("down", [k, n]), ("mm", [m, n])):
            meta = data["tensors"][name]
            raw = (a.reference / "diag" / f"merge-{key}-{name}.bin").read_bytes()
            if (meta["dtype"] != "float32" or meta["shape"] != shape
                    or hashlib.sha256(raw).hexdigest() != meta["sha256"]):
                raise ValueError(f"Invalid capture {key} {name}")
            inputs[name] = np.frombuffer(raw, dtype="<f4").reshape(shape)
        order, probes = probe(m, k, n)
        serial = 0
        for i in range(1, k):
            serial = [serial, i]
        records[key] = dict(order=order, triples=probes, elements=m*n, serial_errors=replay(inputs, serial),
                            tree_errors=replay(inputs, order))
        print(key, order, records[key]["serial_errors"], records[key]["tree_errors"], flush=True)
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(records, f, allow_nan=False, indent=2)
    if not records or any(r["tree_errors"] for r in records.values()):
        raise SystemExit("Reduction replay mismatch")


if __name__ == "__main__":
    main()
