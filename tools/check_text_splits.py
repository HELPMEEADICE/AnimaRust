"""Probe FP16 linear projection reductions on the reference CUDA device.

Examples
    python tools/check_text_splits.py --m 29,687,781 > selected.csv
    python tools/check_text_splits.py --all > ranges.csv

For X[M,K] @ W[N,K].T, ordinary terms contribute 1. Column j contains
one term 2**28 at K index 8*j. After this term, groups of eight ones are
too small to affect the FP32 Tensor Core accumulator (spacing 32). In
column zero, subtracting 2**28 therefore leaves K minus the first chunk
width. Later columns reveal a downward jump at each new chunk. Check
all jumps, then test the proposed reduction on fresh random FP16 inputs.

The random check compares up to 29 rows and 2048 columns. Each reference
partial uses a padded 29x2048 output, first probed to confirm it has no
split for that K. Add partials in ascending order in FP32. Each CSV row
groups consecutive M values with one chunk width (K means unsplit).
The different column counts bit mismatches in the endpoint checks. A mismatch
means the inferred layout is unreliable for this environment. M=1 uses
a different GEMV kernel. These measurements are development diagnostics,
not a runtime dependency or a portable cuBLAS algorithm identifier.
"""

import argparse
import csv
import sys

import torch


SHAPES = [(1024, k) for k in (1024, 2048, 3072, 4096)] + [
    (n, 1024) for n in (512, 2048, 3072, 4096)
]


def mm(x, w):
    return torch.mm(x, w.T, out_dtype=torch.float32)


def probe(ms, n, k, device):
    x = torch.full((max(ms), k), 16384.0, dtype=torch.float16, device=device)
    w = torch.full((n, k), 1.0 / 16384, dtype=torch.float16, device=device)
    j = torch.arange(k // 8, device=device)
    w[j, j * 8] = 16384.0
    rows = torch.stack([mm(x[:m], w)[0, : k // 8].clone() for m in ms])
    widths = (k - (rows[:, 0] - 2**28)).long()
    jumps = rows[:, 1:] < rows[:, :-1] - 32
    expected = (8 * j[1:]) % widths[:, None].clamp_min(1) == 0
    valid = (widths > 0) & (widths <= k) & (widths % 32 == 0)
    valid &= (jumps == expected).all(dim=1)
    if not valid.all():
        i = int((~valid).nonzero()[0, 0])
        raise ValueError(f"Unexpected partition for M,N,K={ms[i]},{n},{k}")
    return widths.tolist()


def verify(m, n, k, chunk, device, checked):
    x = torch.randn((m, k), device=device, dtype=torch.float16)
    w = torch.randn((n, k), device=device, dtype=torch.float16)
    actual = mm(x, w)[:29, :2048]
    rows, cols = actual.shape
    ref = None
    for start in range(0, k, chunk):
        width = min(chunk, k - start)
        if width not in checked:
            if probe([29], 2048, width, device) != [width]:
                raise ValueError(f"Control GEMM is itself partitioned at K={width}")
            checked.add(width)
        a = x.new_zeros((29, width))
        b = w.new_zeros((2048, width))
        a[:rows] = x[:rows, start : start + width]
        b[:cols] = w[:cols, start : start + width]
        part = mm(a, b)
        ref = part if ref is None else ref + part
    different = actual.view(torch.int32) != ref[:rows, :cols].view(torch.int32)
    return int(different.sum())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--m", default="687,781", help="comma-separated row counts")
    group.add_argument("--all", action="store_true", help="scan M=2..1024")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index")
    args = parser.parse_args()
    try:
        ms = (
            list(range(2, 1025))
            if args.all
            else sorted(set(map(int, args.m.split(","))))
        )
    except ValueError:
        parser.error("--m must contain comma-separated integers")
    if min(ms) < 2 or max(ms) > 1024:
        parser.error("M must be in 2..1024")
    device = torch.device("cuda", args.device)
    print(torch.cuda.get_device_name(device), torch.__version__, file=sys.stderr)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.manual_seed(9876)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("n", "k", "m_first", "m_last", "chunk", "different"))
    checked = set()
    failed = False
    for n, k in SHAPES:
        widths = probe(ms, n, k, device)
        first = 0
        for i, m in enumerate(ms):
            if i + 1 < len(ms) and ms[i + 1] == m + 1 and widths[i + 1] == widths[i]:
                continue
            # Check both ends of every interval, including unsplit shapes.
            diff = sum(
                verify(r, n, k, widths[i], device, checked)
                for r in sorted({ms[first], m})
            )
            writer.writerow((n, k, ms[first], m, widths[i], diff))
            failed |= diff != 0
            first = i + 1
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
