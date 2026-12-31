"""Compare three native 512 x 512 runs with the original Forge exports."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

SOLVERS = {"euler": "uniform", "euler-a": "simple", "dpmpp-2m": "normal"}


def report(args):
    for solver, scheduler in SOLVERS.items():
        group = dict(sampler=solver, scheduler=scheduler)
        filename = "forge.json" if solver == "euler" else f"forge-{solver}.json"
        ref = json.loads((args.forge / filename).read_text("utf-8"))
        jobs = ref["images"]
        if [j["seed"] for j in jobs] != [1234, 1235, 1236, 1235, 1236]:
            raise ValueError("Unexpected Forge benchmark sequence")
        for i, job in enumerate(jobs):
            batch = 2 if i < 3 else 1
            if job["cfg_batches"] != [batch] * (24 // batch) or job["shift"] != 1:
                raise ValueError("Unexpected Forge CFG configuration")
            t = job["stages_s"]
            yield dict(**group, engine="Forge CFG" + str(batch), seed=job["seed"],
                       phase="cold" if not i else "warm", text_s=t["text"], denoise_s=t["denoise"],
                       vae_s=t["vae"], image_s=job["processing_seconds"], it_s=12 / t["denoise"],
                       peak_mib=job["peak_allocated"] / 2**20,
                       rss_mib=ref["peak_working_set"] / 2**20 if ref["peak_working_set"] else "")
        if solver != "euler" and args.comfy:
            document = json.loads((args.comfy / f"comfy-{solver}.json").read_text("utf-8"))
            samples = document["images"]
            if len(samples) != 3:
                raise ValueError("Expected one cold and two warm ComfyUI runs")
            for i, job in enumerate(samples):
                for field in ("seed", "timesteps", "sigmas", "cfg_batches"):
                    if job[field] != jobs[i][field]:
                        raise ValueError(f"ComfyUI differs from Forge in {field}")
                t = job["stages_s"]
                yield dict(**group, engine="ComfyUI", seed=job["seed"],
                           phase="cold" if not i else "warm", text_s=t["text"], denoise_s=t["denoise"],
                           vae_s=t["vae"], image_s=job["processing_seconds"], it_s=12 / t["denoise"],
                           peak_mib=job["peak_allocated"] / 2**20,
                           rss_mib=document["peak_working_set"] / 2**20)
        for label, directory, backend in args.native:
            p = Path(directory) / solver / backend
            rss = int(p.with_suffix(".rss").read_text()) / 2**20
            results = p.with_suffix(".jsonl").read_text("utf-8-sig").splitlines()
            if len(results) != 3:
                raise ValueError(f"Expected three seeds in {p}")
            for i, s in enumerate(results):
                job = json.loads(s)
                if job["backend"] != backend or job["seed"] != 1234 + i:
                    raise ValueError(f"Inconsistent backend or seed in {p}")
                yield dict(**group, engine=label, seed=job["seed"], phase="cold" if not i else "warm",
                           rss_mib=rss, **{k: job[k] for k in ("text_s", "denoise_s", "vae_s",
                                                               "image_s", "it_s", "peak_mib")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", nargs=3, action="append", required=True,
                        metavar=("NAME", "ROOT", "BACKEND"))
    parser.add_argument("--forge", type=Path, default=Path("docs/benchmark"))
    parser.add_argument("--comfy", type=Path, help="Directory containing comfy-*.json exports")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = list(report(args))
    with args.output.open("w", encoding="utf-8", newline="") as file:
        dst = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        dst.writeheader()
        dst.writerows(rows)
    for solver in SOLVERS:
        for engine in dict.fromkeys(r["engine"] for r in rows if r["sampler"] == solver):
            jobs = [r for r in rows if r["engine"] == engine
                    and r["sampler"] == solver and r["phase"] == "warm"]
            dt = mean(r["denoise_s"] for r in jobs)
            print(solver, engine, f"{dt:.5f} s, {12 / dt:.3f} it/s, "
                  f"{mean(r['image_s'] for r in jobs):.5f} s/image")


if __name__ == "__main__":
    main()
