"""Internal worker for precision_bench.py, launched in a private Forge copy."""
import time

STARTED = time.time_ns()

import argparse
from functools import wraps
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from forge_bench import SOLVERS
from forge_lora import apply_loras
from forge_precision import load


def request_rgb(p, process_images):
    # Forge returns cache[1] itself on a hit. Keep the actual objects alive so
    # even an allocator reusing a freed address cannot be mistaken for a hit.
    previous = p.cached_c[1], p.cached_uc[1]
    start = time.perf_counter()
    result = process_images(p)
    elapsed = time.perf_counter() - start
    if len(result.images) != 1 or result.images[0].mode != "RGB":
        raise ValueError("Expected one host RGB image at Forge request return")
    hits = sum(old is not None and old is value for old, value in zip(previous, (p.c, p.uc)))
    return result, elapsed, hits


def worker(args):
    c = json.loads(args.config.read_text("utf-8"))
    model, _, report = load(args.forge, args.out, c["forge_precision"], files=c["files"])
    import torch
    import k_diffusion.sampling as sampling
    from PIL.PngImagePlugin import PngInfo
    from modules import processing, rng, shared

    lora_s = apply_loras(args.forge, model, c["lora"])
    unet = model.forge_objects.unet.model
    shared.opts.data.update(batch_cond_uncond=not c["serial_cfg"], randn_source=c["rng"])
    steps, shift, cfg = c["steps"], c["shift"], c["cfg"]
    batch = 1 if c["serial_cfg"] or cfg == 1 else 2
    sampler, scheduler, function = SOLVERS[args.solver]
    function = function or "sample_euler"
    original = getattr(sampling, function)

    def shifted(t):
        return shift * t / (1 + (shift - 1) * t)

    def uniform(n):
        return shifted(torch.arange(n, -1, -1, dtype=torch.float32) / n)

    if scheduler == "Simple":
        indices = [1000 - int(i * (1000.0 / steps)) for i in range(steps)]
        expected = shifted(torch.tensor(indices, dtype=torch.float32) / 1000)
    elif scheduler == "Normal":
        low = shifted(torch.tensor(0.001, dtype=torch.float32))
        expected = shifted(torch.linspace(1.0, low, steps, dtype=torch.float32))
    else:
        expected = uniform(steps)[:-1]
    grid = torch.cat((expected, expected.new_zeros(1)))
    draws, times, grids, starts, stages = [], [], [], [], {}
    fixed = None
    if c["noise"]:
        fixed = torch.frombuffer(bytearray(Path(c["noise"]).read_bytes()), dtype=torch.float32)
        if not torch.isfinite(fixed).all():
            raise ValueError("Non-finite injected noise")
    original_next = rng.ImageRNG.next

    def next_noise(generator):
        if generator.is_first and fixed is not None:
            # Match the Rust --noise path. Neither side advances the RNG
            # before the first ancestral increment in this benchmark.
            generator.is_first = False
            x = fixed.reshape(1, *generator.shape).to(shared.device)
        else:
            x = original_next(generator)
        draws.append(x.detach())
        return x

    rng.ImageRNG.next = next_noise

    @wraps(original)
    def observed(model, x, sigmas, *params, **kwargs):
        grids.append(sigmas.detach())
        return original(model, x, sigmas, *params, **kwargs)

    setattr(sampling, function, observed)

    def mark():
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def observe_dit(module, params, kwargs):
        if not (len(times) % (1 if batch == 2 or cfg == 1 else 2)):
            starts.append(mark())
        times.append((params[1] if len(params) > 1 else kwargs["timesteps"]).detach())

    unet.diffusion_model.register_forward_pre_hook(observe_dit, with_kwargs=True)

    def measured(key, func):
        @wraps(func)
        def run(*params, **kwargs):
            start = mark()
            result = func(*params, **kwargs)
            if key in stages:
                raise RuntimeError(f"Unexpected repeated stage {key}")
            stages[key] = start, mark()
            return result
        return run

    processing.decode_latent_batch = measured("vae", processing.decode_latent_batch)
    report.update(started_unix_ns=STARTED, lora_s=lora_s, function=function, rng=c["rng"],
                  sigmas=grid.tolist(), images=[])
    paired = c.get("paired_requests", False)
    if paired:
        rgb_dir = args.out / "rgb"
        rgb_dir.mkdir()
        report["persistent_cond_cache"] = shared.opts.persistent_cond_cache
        report["webui_argv"] = list(sys.argv)
    for i in range(args.count):
        for values in (draws, grids, times, starts, stages):
            values.clear()
        seed = c["seed"] + i
        begin = time.perf_counter()
        p = processing.StableDiffusionProcessingTxt2Img(
            prompt=c["prompt"], negative_prompt=c["negative"], sampler_name=sampler,
            scheduler=scheduler, seed=seed, steps=steps, width=c["width"], height=c["height"],
            cfg_scale=cfg, distilled_cfg_scale=shift, batch_size=1, n_iter=1,
            do_not_save_samples=True, do_not_save_grid=True,
        )
        if args.solver == "euler":
            p.sampler_noise_scheduler_override = uniform
        p.setup_conds = measured("text", p.setup_conds)
        p.sample = measured("denoise", p.sample)
        shared.state.begin()
        try:
            if paired:
                result, request_s, hits = request_rgb(p, processing.process_images)
            else:
                result = processing.process_images(p)
            image = result.images[0]
        finally:
            # A wrapper around a bound method closes over p. Break both cycles
            # after each request so the next image doesn't inherit its tensors.
            del p.sample, p.setup_conds
            p.close()
            shared.state.end()
        torch.cuda.synchronize()
        end = time.perf_counter()
        save = i == 0 or c.get("save_images", False)
        if save:
            info = PngInfo()
            info.add_text("parameters", result.infotexts[0])
            name = "first.png" if i == 0 else f"first-{i + 1:04}.png"
            image.save(args.out / name, pnginfo=info)
        saved = time.perf_counter()
        if (image.size != (c["width"], c["height"]) or result.seed != seed or result.cfg_scale != cfg
                or result.sampler_name != sampler or unet.predictor.shift != shift
                or len(grids) != 1 or not torch.equal(grids[0].cpu(), grid)
                or len(starts) != steps or any(t.numel() != batch for t in times)
                or not torch.equal(torch.stack(times).cpu().reshape(steps, -1),
                                   expected[:, None].expand(-1, 1 if cfg == 1 else 2))
                or len(draws) != (steps if args.solver == "euler-a" else 1)):
            raise RuntimeError(f"Unexpected Forge parameters, RNG draws, CFG batches or sigmas for {seed}")
        if image.convert("L").getextrema()[0] == image.convert("L").getextrema()[1]:
            raise RuntimeError(f"Constant Forge output for seed {seed}")
        starts.append(stages["denoise"][1])
        denoise_s = stages["denoise"][0].elapsed_time(stages["denoise"][1]) / 1000
        row = dict(seed=seed, backend="forge", device_name=report["gpu"],
                   inference_s=end - begin, png_s=saved - end if save else None,
                   it_s=steps / denoise_s, peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                   reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                   cfg_batches=[t.numel() for t in times], infotext=result.infotexts[0],
                   steps_s=[a.elapsed_time(b) / 1000 for a, b in zip(starts, starts[1:])],
                   rgb_sha256=hashlib.sha256(image.convert("RGB").tobytes()).hexdigest(),
                   noise_sha256=[hashlib.sha256(t.cpu().contiguous().numpy().tobytes()).hexdigest()
                                 for t in draws],
                   **{f"{k}_s": a.elapsed_time(b) / 1000 for k, (a, b) in stages.items()})
        if c["noise"] and row["noise_sha256"][0] != c["sha256"][c["noise"]]:
            raise RuntimeError("Injected Forge noise digest differs")
        if paired:
            row.update(request_rgb_s=request_s, condition_cache_hits=hits)
            with (rgb_dir / f"{i}.rgb").open("xb") as file:
                file.write(image.tobytes())
        report["images"].append(row)
        print(json.dumps(row, allow_nan=False))
        del result, p, image
    Path("results.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--forge", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--solver", choices=SOLVERS, required=True)
    parser.add_argument("--config", type=Path, required=True)
    worker(parser.parse_args())
