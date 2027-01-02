"""Time two native check_sage builds on the same independently pinned Forge latent."""
import argparse
import math
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import precision_bench as bench
from check_sage_shapes import exact, read
from trace_sage_vae import verify_source


RGB512 = "c0f427b34d66055457109e99ff039336eee6d20bf2967ebb7d39d438e7326d5e"
ROLES = ("baseline", "candidate")


def timings(info, count, request):
    exact("request", info["request"], request)
    exact("fixed latent", [info["fixed_latent"], info["cfg_batch"]], [True, 0])
    plan = info["precision"]
    expected = dict(mode="auto", sage=True, dit_blocks=28, quantized=False, fallback=None,
                    resolution=[request["width"], request["height"]])
    exact("native route", {k: plan[k] for k in expected}, expected)
    for k in ("vae", "vae_attention"):
        if not all(word in plan[k] for word in ("BF16", "FP32")):
            raise ValueError("Expected BF16 decoder with FP32 accumulation")
    first = info["seconds_including_traces"]
    exact("VAE only", [first["text"], first["denoise"]], [0.0, 0.0])
    values = info.get("fixed_decode_seconds", [first["decode"]])
    if (not isinstance(values, list) or len(values) != count or values[0] != first["decode"]
            or any(type(v) is not float or not math.isfinite(v) or v <= 0 for v in values)):
        raise ValueError("Invalid fixed decode samples")
    return values


def pixels(path, width, height, digests):
    for key in ("vae.bin", "rgb.bin"):
        exact(key, bench.sha256(path / key), digests[key])
    with Image.open(path / "result.png") as png:
        exact("PNG dimensions", list(png.size), [width, height])
        image = np.asarray(png.convert("RGB"))
    rgb = np.fromfile(path / "rgb.bin", dtype="<f4").reshape(height, width, 3)
    if not np.array_equal(image, rgb):
        raise ValueError("Saved PNG differs from verified RGB")


def run(args):
    ref = args.reference.resolve(strict=True)
    request = read(ref / "manifest.json")[0]["args"]
    forge = Path(request["forge"]).resolve(strict=True)
    out = args.out.resolve()
    if out.is_relative_to(ref) or out.is_relative_to(forge.parent):
        raise ValueError("Use a new directory outside the capture and Forge")
    width, height = request["width"], request["height"]
    meta, source = verify_source(ref, forge, large=(width, height) != (512, 512))
    digests = {"rgb.bin": RGB512, **source["files"]}
    exact("reference RGB", bench.sha256(ref / "rgb.bin"), digests["rgb.bin"])
    exe = {role: str(getattr(args, role).resolve(strict=True)) for role in ROLES}
    hashes = {role: bench.sha256(Path(path)) for role, path in exe.items()}
    if len(set(hashes.values())) != 2:
        raise ValueError("Select two different check_sage builds")
    gpu = bench.gpu_sample(capability=True)
    exact("GPU", [gpu["name"], gpu["compute_cap"]], [meta["gpu"], "8.9"])
    config = dict(engines=list(reversed(ROLES)) if args.candidate_first else list(ROLES),
                  cold=3, warmup=3, hot=10, exe=exe, exe_sha256=hashes, gpu=gpu, source=source,
                  request=request, rgb_sha256=digests["rgb.bin"], argv=sys.orig_argv,
                  scope="decode_latent through host float output, excluding pixel conversion and PNG")
    out.mkdir(parents=True, exist_ok=False)
    bench.write(out / "config.json", config)
    samples, processes, plans = [], [], {}
    for role, launch, count in bench.runs(config):
        directory = out / f"{role}-{launch}"
        directory.mkdir()
        dest = directory / "capture"
        cmd = [exe[role], str(ref), "--vae" if count == 1 else "--bench-vae", str(dest)]
        bench.monitor(directory, cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu["uuid"]))
        proc = read(directory / "process.json")[0]
        if proc["warnings"] or not proc["peak_gpu_device_mib"] or not proc["peak_process_rss_mib"]:
            raise ValueError("Incomplete system counters")
        processes.append(dict(role=role, launch=launch, **proc))
        info = read(dest / "run.json")[0]
        values = timings(info, count, request)
        exact("same build precision", info["precision"], plans.setdefault(role, info["precision"]))
        pixels(dest, width, height, digests)
        for index, seconds in enumerate(values):
            phase = "cold" if index == 0 else "warmup" if index <= config["warmup"] else "hot"
            samples.append(dict(role=role, launch=launch, index=index, phase=phase, seconds=seconds))
        print(directory.name, len(values), "exact", flush=True)
    summary = []
    for phase in ("cold", "warmup", "hot"):
        for role in ROLES:
            times = [s["seconds"] for s in samples if (s["role"], s["phase"]) == (role, phase)]
            exact("sample count", len(times), config[phase])
            summary.append(dict(role=role, phase=phase, **bench.statistics_row(times)))
    bench.table(out / "samples.csv", samples)
    bench.table(out / "summary.csv", summary)
    bench.table(out / "processes.csv", processes)
    bench.write(out / "audit.json", dict(plans=plans, exact_decodes=len(samples),
                note="Paired native decoder only. Forge provides independent values, no timing."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "out", *ROLES):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--candidate-first", action="store_true")
    run(parser.parse_args())
