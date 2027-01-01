"""Inspect FP32 text projection reductions in the local Forge Python environment.

Run with -I -B. This is a development test, without model weights or Forge imports.
It emits a compact interval CSV on stdout. No filesystem writes are performed.
For every matrix height, compare 128 FP32 outputs bit-for-bit for each of two
independent synthetic inputs. CUDA runs torch.nn.functional.linear. NumPy
generates reference signatures on the CPU for different FP32 summation orders.
Use --cpu to check signature generation alone, without loading torch.

Each CSV row describes an inclusive range of M for X[M,K] @ W[N,K].T.
The inputs represent dense text activations and widened half weights. An
ordinary split has ceil(K/splits) terms except for the final tail. One
lane denotes a sequential FMA chain. Four lanes interleave groups of eight
products and sum in pairs. bias_first adds the bias to the first split
before folding subsequent splits. Lane counts of 8, 16 and 32 identify
the separate small-matrix shader.
"""

import argparse
import csv
from functools import lru_cache
import sys

import numpy as np


SHAPES = (
    (1024, 1024, False),
    (2048, 1024, False),
    (3072, 1024, False),
    (1024, 2048, False),
    (1024, 3072, False),
    (4096, 1024, True),
    (1024, 4096, True),
    (1024, 1024, True),
)
CHANNELS = 128
HEADER = ("n", "k", "bias", "m_first", "m_last", "splits", "lanes", "bias_first")


def operands(k, bias, seed):
    rng = np.random.default_rng(seed + k)
    x = rng.standard_normal((1, k), "f4")
    w = rng.standard_normal((CHANNELS, k), "f4").astype("f2").astype("f4")
    b = np.zeros(CHANNELS, "f4")
    if bias:
        b = (rng.standard_normal(CHANNELS, "f4") * 0.125).astype("f2").astype("f4")
    return x, w, b


def ordinary(products, b):
    """Evaluate split-K candidates in parallel. Round after every FP32 FMA."""
    k, channels = products.shape
    splits = np.arange(1, 33)
    width = (k + splits - 1) // splits
    seq = np.zeros((len(splits), channels), "f4")
    acc = np.zeros((len(splits), 4, channels), "f4")
    totals = np.zeros((2, len(splits), channels), "f4")
    with_bias = totals + b
    for i, prod in enumerate(products):
        # Each product of FP32 and widened FP16 is exact in float64.
        seq[:] = seq + prod
        lane = (i % width // 8) % 4
        idx = splits - 1, lane
        acc[idx] = acc[idx] + prod
        ends = ((i + 1) % width == 0) | (i + 1 == k)
        if ends.any():
            u, v, w, z = acc[ends].transpose(1, 0, 2)
            parts = np.stack((seq[ends], (u + v) + (w + z)))
            totals[:, ends] += parts
            with_bias[:, ends] += parts
            seq[ends] = 0
            acc[ends] = 0
    for s in splits:
        for row, lanes in enumerate((1, 4)):
            yield (int(s), lanes, 0), totals[row, s - 1] + b
            if s > 1 and np.any(b):
                yield (int(s), lanes, 1), with_bias[row, s - 1]


def small(products, b):
    """Single-row GEMV and very short TN GEMM with a 16-lane linear fold."""
    k, channels = products.shape
    for lanes in (8, 16, 32):
        partial = np.zeros((lanes, channels), "f4")
        for tile in products.reshape(-1, lanes, channels):
            partial[:] = partial + tile
        while len(partial) > 1:
            mid = len(partial) // 2
            partial = partial[:mid] + partial[mid:]
        yield (1, lanes, 0), partial[0] + b
    if k == 1024:
        parts = np.zeros((4, 16, channels), "f4")
        for tile in products.reshape(4, 16, 16, channels).transpose(1, 0, 2, 3):
            parts[:] = parts + tile
        acc = np.zeros(channels, "f4")
        for val in parts[0] + parts[1] + parts[2] + parts[3]:
            acc += val
        yield (4, 16, 0), acc + b


@lru_cache(maxsize=12)
def signatures(k, bias, seed):
    x, w, b = operands(k, bias, seed)
    products = np.ascontiguousarray((x.astype("f8") * w).T)
    out = {}
    for func in (ordinary, small):
        for rule, values in func(products, b):
            out.setdefault(values.tobytes(), set()).add(rule)
    return out


def scan(torch, n, k, bias, seed, limit):
    x, w, b = operands(k, bias, seed)
    rows = torch.from_numpy(x).cuda().repeat(limit, 1)
    weight = torch.from_numpy(w).cuda().repeat(n // CHANNELS, 1)
    add = torch.from_numpy(b).cuda().repeat(n // CHANNELS) if bias else None
    samples = []
    for m in range(1, limit + 1):
        result = torch.nn.functional.linear(rows[:m], weight, add)
        samples.append(result[0, :CHANNELS].clone())
    return torch.stack(samples).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--limit", type=int, default=1024)
    args = parser.parse_args()
    if not 1 <= args.limit <= 1024:
        parser.error("limit must be in 1..1024")
    seeds = (9982, 15123)
    if args.cpu:
        for _, k, bias in SHAPES:
            tables = [signatures(k, bias, s) for s in seeds]
            common = [
                a & b
                for a in tables[0].values()
                for b in tables[1].values()
                if a & b
            ]
            if any(len(conf) != 1 for conf in common):
                raise RuntimeError(f"Ambiguous signatures for K={k}, bias={bias}")
        print("CPU signature sets distinguish all candidate orders")
        return 0

    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    print(torch.cuda.get_device_name(), torch.__version__, file=sys.stderr)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(HEADER)
    missing = 0
    with torch.inference_mode():
        for n, k, bias in SHAPES:
            samples = [scan(torch, n, k, bias, s, args.limit) for s in seeds]
            tables = [signatures(k, bias, s) for s in seeds]
            prior = None
            first = 1
            for m in range(1, args.limit + 1):
                matches = set.intersection(
                    *(
                        table.get(row[m - 1].tobytes(), set())
                        for table, row in zip(tables, samples)
                    )
                )
                if len(matches) == 1:
                    rule = matches.pop()
                else:
                    rule = (-1, 0, 0)
                    missing += 1
                if prior is not None and rule != prior:
                    writer.writerow((n, k, int(bias), first, m - 1, *prior))
                    first = m
                prior = rule
            writer.writerow((n, k, int(bias), first, args.limit, *prior))
    print(f"{missing} of {len(SHAPES) * args.limit} shapes unresolved", file=sys.stderr)
    return int(missing > 0)


if __name__ == "__main__":
    sys.exit(main())
