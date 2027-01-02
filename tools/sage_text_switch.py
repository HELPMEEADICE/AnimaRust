"""Compare stock Sage to compact BF16 storage, cached Lt plans and fused Wan tiles."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import precision_bench as bench
from check_sage_shapes import exact, unique
from sage_lt_pair import COMPACT

ROLES = ("baseline", "candidate")
WEIGHTS = ("bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e",
           "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba",
           "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f")
FIRST = "d4e8da1a9abc01400bade109218436438cbc37fb57b4bdf54bd70f3cc607f6e9"
TIMES = ("request_rgb_s", "text_s", "denoise_s", "vae_s", "png_s", "live", "peak")
PROMPTS = [bench.PROMPT, bench.NEGATIVE, "a blue ship on a stormy sea, moonlight", "forest, blurry"]


def validate(job, role, index):
    i, cached = divmod(index, 2)
    expected = dict(index=index, hits=2 * cached, seed=1234 + i, prompt_index=i % 2, cfg_batch=2)
    exact("request and condition cache", {k: job[k] for k in expected}, expected)
    plan = dict(job["precision"])
    bench.check_sage_native(plan, [job])
    exact("depth", plan["dit_blocks"], 28)
    exact("combined CUDA features", job.get("sage_memory"), role == "candidate")
    if role == "candidate":
        exact("compact storage policy", plan.pop("text_weight_cache", None), COMPACT)
    elif role != "baseline" or "text_weight_cache" in plan:
        raise ValueError("Expected default retention")
    for key in (*TIMES, "init_s"):
        v = job[key]
        if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
            raise ValueError(f"Invalid {key}")
    if job["request_rgb_s"] <= 0 or not 0 < job["live"] <= job["peak"]:
        raise ValueError("Invalid timing or tracked memory")
    return plan


def run(args):
    out = args.out.resolve()
    models = args.models.resolve(strict=True)
    if out.is_relative_to(models.parent.parent):
        raise ValueError("Keep captures outside Forge")
    files = [str(models / f) for f in bench.FILES]
    exact("standard model files", [bench.sha256(Path(f)) for f in files], list(WEIGHTS))
    exes = {role: str(getattr(args, role).resolve(strict=True)) for role in ROLES}
    hashes = {role: bench.sha256(Path(exe)) for role, exe in exes.items()}
    if len(set(hashes.values())) != 2:
        raise ValueError("Use distinct binaries")
    gpu = bench.gpu_sample(capability=True)
    exact("SM89", gpu["compute_cap"], "8.9")
    c = dict(engines=list(reversed(ROLES)) if args.candidate_first else list(ROLES), cold=3, warmup=3, hot=10,
             gpu=gpu, files=files, sha256=list(WEIGHTS), exe=exes, exe_sha256=hashes, prompts=PROMPTS,
             width=512, height=512, sampler="dpmpp-2m", scheduler="normal", steps=12, cfg=4, shift=1,
             rng="CPU", first_seed=1234)
    out.mkdir(parents=True, exist_ok=False)
    bench.write(out / "config.json", c)
    rows, processes, hashes = [], [], {}
    identity = None
    for role, launch, rounds in bench.runs(c):
        folder = out / f"{role}-{launch}"
        folder.mkdir()
        print(folder.name, flush=True)
        cmd = [exes[role], *files, str(folder / "images"), *PROMPTS, str(rounds)]
        bench.monitor(folder, cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu["uuid"]))
        proc = json.loads((folder / "process.json").read_bytes())
        if proc["warnings"] or not proc["peak_gpu_device_mib"] or not proc["peak_process_rss_mib"]:
            raise ValueError("Incomplete system counters")
        processes.append(dict(role=role, launch=launch, **proc))
        jobs = [json.loads(s, object_pairs_hook=unique) for s in (folder / "stdout.log").read_bytes().splitlines()]
        exact("image count", len(jobs), 2 * rounds)
        for index, job in enumerate(jobs):
            plan = validate(job, role, index)
            if identity is None:
                identity = plan
            exact("execution plan except verified retention policy", plan, identity)
            i = index // 2
            with Image.open(folder / "images" / f"{index}.png") as png:
                exact("dimensions", list(png.size), [512, 512])
                rgb = hashlib.sha256(png.convert("RGB").tobytes()).hexdigest()
            if not i:
                exact("independent standard first RGB", rgb, FIRST)
            exact("same-seed paired RGB", rgb, hashes.setdefault(i, rgb))
            rows.append(dict(role=role, launch=launch, phase="cold" if not i else "warmup" if i <= 3 else "hot",
                             rgb_sha256=rgb, **{k: v for k, v in job.items() if k != "precision"}))
    summary = []
    for row in rows:
        row["request_png_s"] = row["request_rgb_s"] + row["png_s"]
    for role in ROLES:
        for phase, count in (("cold", 3), ("warmup", 3), ("hot", 10)):
            for hits in (0, 2):
                samples = [s for s in rows if (s["role"], s["phase"], s["hits"]) == (role, phase, hits)]
                exact("sample count", len(samples), count)
                for key in (*TIMES, "request_png_s"):
                    summary.append(dict(role=role, phase=phase, hits=hits, metric=key,
                                        **bench.statistics_row([s[key] for s in samples])))
    bench.table(out / "requests.csv", rows)
    bench.table(out / "processes.csv", processes)
    bench.table(out / "summary.csv", summary)
    bench.write(out / "audit.json", dict(pairs=len(rows)//2, strict_comparison=False, plan=identity,
                note="Native baseline vs compact BF16 text, cached Lt and fused VAE. First seed checked against Forge. Remaining RGB checks are native pairs."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("models", "out", *ROLES):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--candidate-first", action="store_true")
    run(parser.parse_args())
