"""Export real Anima velocities and replay them through Forge on CUDA and CPU."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import reference as ref


def coefficients(sampler, grid):
    """Mirror scalar expressions for diagnostics. Forge itself computes the steps."""
    rows = []
    for i, (s, t) in enumerate(zip(grid, grid[1:-1])):
        if sampler == "euler-a":
            down = t * (1 + (t / s - 1))
            ratio = down / s
            scale = (1 - t) / (1 - down)
            up = (t**2 - down**2 * (1 - t) ** 2 / (1 - down) ** 2) ** 0.5
            row = dict(down=down, ratio=ratio, scale=scale, up=up)
        else:
            now, nxt = -s.log(), -t.log()
            h = nxt - now
            a = (-nxt).exp() / (-now).exp()
            b = -(-h).expm1()
            k = 1 / (2 * ((now - (-grid[i - 1].log())) / h)) if i else s.new_zeros(())
            row = dict(now=now, next=nxt, h=h, a=a, b=b, k=k)
        rows.append({key: value.item() for key, value in row.items()})
    return rows


def replay(args, model, trace, initial, device):
    """Read the actual dump back from disk. No subsequent network evaluations."""

    def load(key):
        data = np.fromfile(args.output / f"{key}.bin", "<f4").reshape(initial.shape)
        return torch.from_numpy(data).to(device)

    velocities = iter(load(f"velocity{i}") for i in range(1, args.steps + 1))
    increments = iter(load(f"draw{i}") for i in range(1, args.steps))
    folder = args.output / device
    folder.mkdir()
    repeat = ref.Trace(folder, True)
    ref.integrate(
        args, model.predictor, load("noise"), lambda x, t: next(velocities), lambda: next(increments), repeat
    )
    if repeat.sigmas != trace.sigmas:
        raise ValueError(f"{device} replay changed the schedule")
    if device == "cuda":
        for i in range(1, args.steps + 1):
            key = f"step{i}.bin"
            if (folder / key).read_bytes() != (args.output / key).read_bytes():
                raise ValueError(f"CUDA replay differs from live network after step {i}")
    grid = torch.tensor(trace.sigmas, dtype=torch.float32, device=device)
    return coefficients(args.sampler, grid)


def export(args, model, positive, negative):
    args.output.mkdir()
    trace = ref.Trace(args.output, True)
    shape = (1, 16, 1, args.height // 8, args.width // 8)
    rng = torch.Generator().manual_seed(args.seed)
    initial = torch.randn(shape, generator=rng).cuda()
    trace.save("noise", initial)
    evaluations = draws = 0

    def draw():
        nonlocal draws
        draws += 1
        value = torch.randn(shape, generator=rng).cuda()
        trace.save(f"draw{draws}", value)
        return value

    def velocity(x, sigma):
        nonlocal evaluations
        evaluations += 1
        timestep = model.predictor.timestep(sigma)
        pos = model.dit(x, timestep, positive)
        neg = model.dit(x, timestep, negative)
        value = neg + args.cfg * (pos - neg)
        trace.save(f"velocity{evaluations}", value)
        return value

    ref.integrate(args, model.predictor, initial, velocity, draw, trace)
    if evaluations != args.steps or draws != (args.steps - 1 if args.sampler == "euler-a" else 0):
        raise ValueError("Unexpected number of velocity evaluations or ancestral draws")
    trace.save("sigmas", torch.tensor(trace.sigmas, dtype=torch.float32))
    scalars = {device: replay(args, model, trace, initial, device) for device in ("cuda", "cpu")}
    report = dict(
        args=vars(args),
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        sources=ref.SOURCES,
        shape=shape,
        sigmas=trace.sigmas,
        coefficients=scalars,
        sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.output.glob("*.bin"))},
    )
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2, default=str), "utf-8")
    print(f"{args.sampler}: {evaluations} live CFG velocities, {draws} draws, bitwise CUDA replay", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forge", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/solver-replay"))
    opts = parser.parse_args()
    if opts.output.resolve().is_relative_to(opts.forge.resolve().parent):
        parser.error("Keep exports outside the reference installation")
    opts.output.mkdir(parents=True, exist_ok=True)
    cases = [("euler-a", "simple"), ("dpmpp-2m", "normal")]
    if any((opts.output / name).exists() for name, _ in cases):
        parser.error("Choose a fresh output directory for each capture")
    root = opts.forge / "models"
    args = SimpleNamespace(
        forge=opts.forge,
        model=root / "Stable-diffusion/anima-base-v1.0.safetensors",
        text_encoder=root / "text_encoder/qwen_3_06b_base.safetensors",
        vae=root / "VAE/qwen_image_vae.safetensors",
        prompt=ref.DEFAULT_PROMPT,
        negative="low quality, blurry, worst quality",
        seed=1234,
        cfg=4.0,
        shift=3.0,
        width=384,
        height=256,
        steps=8,
        latent=None,
        step_inputs=None,
    )
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = ref.load_models(args)
    trace = ref.Trace(opts.output, False)
    pos = ref.encode(model, args.prompt, trace)
    neg = ref.encode(model, args.negative, trace, "neg_")
    for sampler, scheduler in cases:
        case = SimpleNamespace(**vars(args), sampler=sampler, scheduler=scheduler, output=opts.output / sampler)
        export(case, model, pos, neg)


if __name__ == "__main__":
    main()
