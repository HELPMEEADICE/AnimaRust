"""Replay DiT block-zero SDPA denominator orders against a fixed Forge FP16 trace.

One 1024-token image, 16 heads of width 128, FP32 files holding half values.
Capture exp2, the peak rescaling factors and the unnormalized P*V numerator
once, then vary only the FP32 denominator and final division. This diagnostic
does not generate images, replace a sampling trace or define new thresholds.
"""
import argparse
import csv
import ctypes as ct
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
CUDA = HERE.parent / "kernels/cuda"
ROWS = 1024 * 16
SIZE = ROWS * 128
LAYOUT = ("mma", "interleaved", "contiguous", "two_halves", "reverse_fragments",
          "reverse_pair", "interleave_fragments", "interleave_halves")
METHOD = ("serial", "pairs", "two_chains", "four_ab_cd", "four_ac_bd", "four_left",
          "serial_halves", "even_odd_pairs", "four_pairs")
CARRY = ("group_then_global", "tile_then_global", "group_then_lane", "carry_in_lane",
         "global_fma", "carry_parallel_chains", "lane_then_tile", "lane_fma")
DIVISION = ("frcp_rn_mul", "fdiv_rn", "rcp_approx_mul", "fdividef")
# Only digests are checked in. "sdpa" is the historical CUDA result, never
# the target. "expected" is the independently captured Forge output_proj input.
SHA256 = {
    "rope": "a11673d9bad79b5ac17482c9f7f29bd833b18f448feac0c4eda0e690ad6c08d7",
    "key": "47936896ce4a313c30bf8b2051d20f9036db00457246a118292281e077fa44c4",
    "value": "192699a62a709ee0049d5200aeed5cb38e78a35b8b481ba4833c2631b321c255",
    "sdpa": "9bd14d1eea945ee0bffe92cf8057198cbeed6d26ce2bd6b5fbc7afc6e5082d8f",
    "expected": "a9584d7dbeb766d8ebc80e1651a2648d7255a8060d66cc91a5b603513fdb20d8",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source():
    """Keep the original mixed128 entry and add a separate instrumented copy."""
    original = (CUDA / "mixed.cu").read_text(encoding="utf-8")
    prefix = (CUDA / "inference.cu").read_text(encoding="utf-8").split("// NVRTC,")[0]
    template = original[original.index("template<int D,int T,bool Tiled="):
                        original.index('extern "C" __global__ void mixed_tiled128')]
    replacements = [
        ("void mixed_attention(", "void capture_attention("),
        ("int heads,int padding=0)", "int heads,float*probs,float*scales,float*numer,int padding=0)"),
        ("mx[r]=m;", """if(y==0)scales[((base+8*r)*heads+warp%heads)*16+start/64]=scale;
            mx[r]=m;"""),
        ("score[j][2*r+u]=a;", """score[j][2*r+u]=a;
                    probs[((base+r*8)*heads+warp%heads)*1024+start+8*j+2*y+u]=a;"""),
        ("out[off]=half_round(", """numer[qo+off]=acc[j][2*r];
            numer[qo+off+1]=acc[j][2*r+1];
            out[off]=half_round("""),
    ]
    for old, new in replacements:
        if template.count(old) != 1:
            raise ValueError(f"Update capture instrumentation for mixed.cu at {old!r}")
        template = template.replace(old, new)
    candidates = (HERE / "probe_mixed_softmax.cu").read_text(encoding="utf-8")
    return "\n".join([prefix, original, "#if __CUDA_ARCH__ >= 800", template, candidates, "#endif\n"]).encode()


def configs():
    # Index 0 is the original 32-column, global reduction. Index 5 is the
    # recovered 64-column lane-local FMA order. Keep stable IDs in the CSV.
    result = [(4, 0, 0, 0, 0)]
    for layout in range(len(LAYOUT)):
        for g in (8, 4, 2, 1):
            for method in range(len(METHOD)):
                if (g == 1 and method) or (g == 2 and method > 2):
                    continue
                for reverse in range(2):
                    for carry in range(len(CARRY)):
                        if carry in (4, 7) and g != 8:
                            continue
                        if carry in (1, 6) and g == 8:
                            continue
                        if carry == 5 and method not in (2, 3, 4, 5, 8):
                            continue
                        row = g, layout, method, reverse, carry
                        if row != result[0]:
                            result.append(row)
    return np.array(result, dtype=np.int32)


def read_tensor(path, checksum):
    if path.stat().st_size != 4 * SIZE:
        raise ValueError(f"{path}: expected {4 * SIZE} bytes")
    values = np.fromfile(path, dtype="<f4")
    if values.size != SIZE or digest(values) != checksum:
        raise ValueError(f"{path}: SHA-256 mismatch")
    if not np.isfinite(values).all() or np.abs(values).max() > 65504:
        raise ValueError(f"{path}: non-finite or overflowing value")
    if not np.array_equal(values, values.astype("f2").astype("f4")):
        raise ValueError(f"{path}: expected widened FP16 values")
    return values


def compare(values, expected):
    nonzero = values.view("i4") != expected.view("i4")
    return dict(differing=int(nonzero.sum()), rows=int(nonzero.reshape(-1, 128).any(axis=1).sum()),
                max_abs=float(np.abs(values - expected).max()))


def run(code, arrays, variants, batch):
    import check_sdpa
    import torch

    torch.set_num_threads(1)
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError("SM80+ CUDA device required")
    q, k, v, legacy, expected = [torch.from_numpy(arrays[name]).cuda() for name in SHA256]

    def blank(*shape):
        return torch.full(shape, float("nan"), device="cuda", dtype=torch.float32)

    native, observed, numer = blank(SIZE), blank(SIZE), blank(SIZE)
    probs, scales, replay = blank(ROWS, 1024), blank(ROWS, 16), blank(2, SIZE)
    device_configs = torch.from_numpy(variants).cuda()
    stats = torch.zeros((len(variants), 4, 4), device="cuda", dtype=torch.int32)
    stream = torch.cuda.current_stream()
    stream.synchronize()
    driver, module = check_sdpa.compile_kernel(code)

    def launch(name, grid, params):
        # All pointers refer to tensors kept alive on this stream. Each
        # ctypes argument is passed by address and lives through the launch.
        kernel = ct.c_void_p()
        check_sdpa.check(driver.cuModuleGetFunction(ct.byref(kernel), module, name.encode()),
                         "cuModuleGetFunction")
        values = [ct.c_int(p) if isinstance(p, int) else ct.c_void_p(p.data_ptr()) for p in params]
        ptrs = (ct.c_void_p * len(values))(*(ct.addressof(x) for x in values))
        check_sdpa.check(driver.cuLaunchKernel(kernel, *grid, 128, 1, 1, 0,
                                               ct.c_void_p(stream.cuda_stream), ptrs, None), name)

    def identical(first, second, name):
        count = (first.view(torch.int32) != second.view(torch.int32)).sum().item()
        if count:
            raise RuntimeError(f"{name}: {count} differing elements")

    try:
        launch("mixed128", (ROWS // 64, 1, 1), [q, k, v, native, 1024, 1024, 16])
        launch("capture", (ROWS // 64, 1, 1), [q, k, v, observed, probs, scales, numer])
        stream.synchronize()
        identical(observed, native, "instrumented vs unmodified mixed128")
        if not all(torch.isfinite(x).all().item() for x in (observed, probs, scales, numer)):
            raise RuntimeError("Non-finite or incomplete intermediate capture")
        started = time.perf_counter()
        for offset in range(0, len(variants), batch):
            count = min(batch, len(variants) - offset)
            launch("evaluate", (ROWS // 32, count, 1),
                   [probs, scales, numer, expected, device_configs, stats, replay, offset])
            stream.synchronize()
        elapsed = time.perf_counter() - started
        identical(replay[0], legacy, "index 0 frcp_rn_mul vs historical sdpa.bin")
        identical(replay[1], native, "index 5 rcp_approx_mul vs unmodified mixed128")
        output = native.cpu().numpy()
        meta = dict(device=torch.cuda.get_device_name(), cuda=torch.version.cuda, torch=torch.__version__,
                    evaluation_s=elapsed, native_sha256=digest(output), native=compare(output, arrays["expected"]))
        return stats.cpu().numpy(), meta
    finally:
        check_sdpa.check(driver.cuModuleUnload(module), "cuModuleUnload")


def scores(variants, stats, legacy, native):
    if stats.shape != (len(variants), 4, 4) or not (stats[:, :, 3] == ROWS // 32).all():
        raise ValueError("Incomplete GPU statistics")
    rows = []
    for i, (g, layout, method, rev, carry) in enumerate(variants):
        for j, div in enumerate(DIVISION):
            differing, maxbits, nrows, _ = stats[i, j]
            maximum = float(maxbits.view("f4"))
            if not (0 <= nrows <= ROWS and nrows <= differing <= nrows * 128
                    and np.isfinite(maximum) and maximum >= 0):
                raise ValueError(f"Invalid statistics for variant {i}, {div}")
            rows.append(dict(index=i, columns=8 * int(g), layout=LAYOUT[layout], method=METHOD[method],
                             shuffle="2,1" if rev else "1,2", carry=CARRY[carry], division=div,
                             differing=int(differing), rows=int(nrows), max_abs=maximum))
    for index, reference in ((0, legacy), (5 * 4 + 2, native)):
        if any(rows[index][name] != value for name, value in reference.items()):
            raise RuntimeError(f"GPU statistics disagree with host comparison at {rows[index]}")
    return sorted(rows, key=lambda row: (row["differing"], row["max_abs"], row["rows"]))


def save(out, report):
    out.mkdir(parents=True, exist_ok=False)
    rows = report["results"]
    with (out / "scores.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (out / "scores.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="historical CUDA trace with rope/key/value/sdpa.bin")
    parser.add_argument("--expected", type=Path, required=True, help="Forge dit.blocks.0.self_attn.output_proj.in.bin")
    parser.add_argument("--out", type=Path, help="new directory for CSV and JSON")
    parser.add_argument("--compile-only", action="store_true", help="verify inputs and compile PTX without a GPU")
    parser.add_argument("--batch", type=int, default=16, choices=range(1, 65), metavar="1..64",
                        help="reduction variants per launch")
    args = parser.parse_args(argv)
    if not args.compile_only:
        if not args.out or args.out.exists():
            parser.error("specify a fresh --out directory")
        if any(args.out.resolve().is_relative_to(path.resolve()) for path in (args.inputs, args.expected.parent)):
            parser.error("keep reports outside input paths")

    paths = {name: args.inputs / (name + ".bin") for name in SHA256}
    paths["expected"] = args.expected
    arrays = {name: read_tensor(path, SHA256[name]) for name, path in paths.items()}
    legacy = compare(arrays["sdpa"], arrays["expected"])
    code, variants = source(), configs()
    print(f"Historical CUDA vs Forge {legacy}", flush=True)
    print(f"{len(variants)} reduction orders x {len(DIVISION)} divisions", flush=True)
    if args.compile_only:
        import check_sdpa

        ptx = check_sdpa.compile_kernel(code, compile_only=True)
        print(f"Offline PTX OK, {len(ptx)} bytes")
        return
    stats, meta = run(code, arrays, variants, args.batch)
    rows = scores(variants, stats, legacy, meta["native"])
    report = dict(**meta, inputs_sha256=SHA256, source_sha256=digest(code),
                  arch="compute_80", legacy=legacy, results=rows)
    save(args.out, report)
    for row in rows[:10]:
        print(row)
    print(f"Diagnostic only, {sum(row['differing'] == 0 for row in rows)} exact variants")


if __name__ == "__main__":
    main()
