"""Offline developer benchmark of Forge Neo's own process_images. No web server."""

import argparse
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


PROMPT = "masterpiece, best quality, scenery, a small red cabin beside a lake, mountains, pine trees, blue sky, clouds, sunlight, reflection"
NEGATIVE = "low quality, blurry, worst quality"
SOLVERS = {
    "euler": ("Euler", "Automatic", None),
    "euler-a": ("Euler a", "Simple", "sample_euler_ancestral_RF"),
    "dpmpp-2m": ("DPM++ 2M", "Normal", "sample_dpmpp_2m"),
}
FILES = (
    "Stable-diffusion/anima-base-v1.0.safetensors",
    "text_encoder/qwen_3_06b_base.safetensors",
    "VAE/qwen_image_vae.safetensors",
)
FLAGS = [
    "--disable-all-extensions",
    "--skip-prepare-environment",
    "--skip-version-check",
    "--no-hashing",
    "--no-prompt-history",
    "--disable-console-progressbars",
    "--fp16-unet",
    "--fp16-vae",
    "--fp16-text-enc",
    "--use-pytorch-cross-attention",
]


def worker_command(forge, out, count, split, solver, *, worker_script=None, extra_args=()):
    command = [sys.executable, "-I", "-B", "-u", str(Path(worker_script or __file__).resolve()),
               "--forge", str(forge), "--out", str(out), "--count", str(count), "--solver", solver, "--worker"]
    if split:
        command.append("--split-cfg")
    return [*command, *extra_args]


def isolate(forge, out, count, split, solver, *, worker_script=None, extra_args=(), runner=subprocess.run):
    if out.is_relative_to(forge.parent):
        raise ValueError("Use a separate benchmark directory outside the Forge installation")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        root = Path(tmp)
        # A fresh private script_path AND data_path. No config, external extensions,
        # checkpoints or user scripts copied. Forge may unpack tokenizers at import.
        for name in ["backend", "modules", "modules_forge", "html", "javascript"]:
            shutil.copytree(forge / name, root / name, ignore=shutil.ignore_patterns("__pycache__", ".git"))
        for name in ["webui.py", "launch.py", "script.js", "style.css"]:
            shutil.copyfile(forge / name, root / name)
        for name in ["extensions", "extensions-builtin", "scripts", "localizations", "presets"]:
            (root / name).mkdir()
        env = os.environ.copy()
        env.update(
            COMMANDLINE_ARGS="",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            DO_NOT_TRACK="1",
            GRADIO_ANALYTICS_ENABLED="False",
            PIP_NO_INDEX="1",
            TMP=tmp,
            TEMP=tmp,
            TMPDIR=tmp,
            HF_HOME=tmp,
            XDG_CACHE_HOME=tmp,
            TORCH_HOME=tmp,
            CUDA_CACHE_PATH=tmp,
            MPLCONFIGDIR=tmp,
        )
        command = worker_command(forge, out, count, split, solver, worker_script=worker_script, extra_args=extra_args)
        start = time.perf_counter()
        runner(command, cwd=tmp, env=env, check=True)
        elapsed = time.perf_counter() - start
        report = json.loads((root / "results.json").read_text("utf-8"))
        report["process_seconds"] = elapsed
        data = json.dumps(report, ensure_ascii=False, indent=2)
        (out / "results.json").write_text(data + "\n", encoding="utf-8")
        print(data)


def guard(forge):
    protected = [str(forge.parent).casefold() + os.sep, str(Path(sys.executable).parent).casefold() + os.sep]

    def check(event, args):
        if event in ("socket.connect", "socket.bind") and isinstance(args[1], tuple):
            if args[1][0] not in ("127.0.0.1", "::1"):  # asyncio local socketpair
                raise PermissionError(f"Blocked internet access via {event}")
            return
        elif event == "socket.getaddrinfo" and args[0] not in ("127.0.0.1", "::1", "localhost", None):
            raise PermissionError("Blocked external DNS")
        elif event == "open" and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
            paths = args[:1]
        elif event in ("os.mkdir", "os.remove", "os.rmdir", "os.rename", "os.chmod", "os.utime", "os.truncate"):
            paths = args[:2] if event == "os.rename" else args[:1]
        else:
            return
        for path in paths:
            if not isinstance(path, int) and os.path.abspath(os.fsdecode(path)).casefold().startswith(
                tuple(protected)
            ):
                raise PermissionError(f"Refusing to modify source installation at {path}")

    sys.addaudithook(check)


def worker(forge, out, count, split, solver):
    start = time.perf_counter()
    root = Path.cwd()
    if root.parent != out or not root.name.startswith("tmp") or root.is_relative_to(forge.parent):
        raise RuntimeError("Worker must run inside an isolated copy")
    guard(forge)
    sys.path.insert(0, str(root))
    sys.argv = ["webui.py", "--data-dir", str(root), *FLAGS]
    import webui  # noqa: F401  import runs the original initialization, no server
    import psutil
    import torch
    from PIL.PngImagePlugin import PngInfo
    from modules import processing, sd_models, shared
    from modules_forge.main_entry import refresh_model_loading_parameters

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    checkpoint, encoder, vae = [str(forge / "models" / name) for name in FILES]
    info = sd_models.CheckpointInfo(checkpoint)
    info.register()
    shared.opts.data.update(
        sd_model_checkpoint=info.title,
        forge_additional_modules=[encoder, vae],
        live_previews_enable=False,
        randn_source="CPU",
        return_grid=False,
    )
    refresh_model_loading_parameters()
    torch.cuda.synchronize()
    init = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    processing.manage_model_and_prompt_cache(processing.StableDiffusionProcessingTxt2Img())
    model = shared.sd_model
    torch.cuda.synchronize()
    loaded = time.perf_counter()
    dit = model.forge_objects.unet.model.diffusion_model
    predictor = model.forge_objects.unet.model.predictor
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "python": sys.version,
        "cuda": torch.version.cuda,
        "flags": FLAGS,
        "models": list(FILES),
        "engine": type(model).__name__,
        "initialize_seconds": init - start,
        "load_seconds": loaded - init,
        "rng": shared.opts.randn_source,
        "images": [],
        "precision": {},
        "non_fp16": [],
    }
    times = []
    sampler_name, scheduler, function = SOLVERS[solver]
    grids = []
    if function is not None:
        # Verify the concrete k_diffusion entry point, including the RF
        # dispatch for ancestral Euler. Forward all arguments unchanged.
        import k_diffusion.sampling as sampling

        original_sampler = getattr(sampling, function)

        @wraps(original_sampler)
        def observe_grid(model, x, sigmas, *args, **kwargs):
            grids.append(sigmas.detach())
            return original_sampler(model, x, sigmas, *args, **kwargs)

        setattr(sampling, function, observe_grid)
        report.update(solver=solver, sampler_function=function, scheduler=scheduler)

    def observe(module, args, kwargs):
        t = args[1] if len(args) > 1 else kwargs["timesteps"]
        times.append(t.detach())

    dit.register_forward_pre_hook(observe, with_kwargs=True)
    for key, component in [
        ("dit", dit),
        ("text", model.forge_objects.clip.cond_stage_model),
        ("vae", model.forge_objects.vae.first_stage_model),
    ]:
        report["precision"][key] = {}
        for name, p in component.named_parameters():
            dtype = str(p.dtype)
            report["precision"][key][dtype] = report["precision"][key].get(dtype, 0) + p.numel()
            if p.dtype != torch.float16:
                report["non_fp16"].append([key, name, dtype, list(p.shape)])

    stages = {}

    def measured(name, original):
        @wraps(original)
        def record(*args, **kwargs):
            before = torch.cuda.Event(enable_timing=True)
            after = torch.cuda.Event(enable_timing=True)
            before.record()
            result = original(*args, **kwargs)
            after.record()
            stages[name] = (before, after)
            return result

        return record

    processing.decode_latent_batch = measured("vae", processing.decode_latent_batch)

    def uniform(steps):
        return torch.arange(steps, -1, -1, dtype=torch.float32) / steps

    def expected_grid(steps):
        # Independent shift-1 formulas from anima-sampler/src/solver.rs.
        # Never inject these values for Simple or Normal.
        if scheduler == "Simple":
            indices = [1000 - int(i * (1000.0 / steps)) for i in range(steps)]
            levels = torch.tensor(indices, dtype=torch.float32) / 1000
        elif scheduler == "Normal":
            levels = torch.linspace(1.0, 0.001, steps, dtype=torch.float32)
        else:
            return uniform(steps)
        return torch.cat((levels, levels.new_zeros(1)))

    for i in range(count + (count - 1 if split else 0)):
        times.clear()
        grids.clear()
        stages.clear()
        if i == count:
            torch.cuda.reset_peak_memory_stats()
        shared.opts.data["batch_cond_uncond"] = i < count
        batch = 2 if i < count else 1
        seed = 1234 + (i if i < count else i - count + 1)
        begin = time.perf_counter()
        p = processing.StableDiffusionProcessingTxt2Img(
            prompt=PROMPT,
            negative_prompt=NEGATIVE,
            sampler_name=sampler_name,
            scheduler=scheduler,
            seed=seed,
            steps=12,
            width=512,
            height=512,
            cfg_scale=4.0,
            distilled_cfg_scale=1.0,
            batch_size=1,
            n_iter=1,
            do_not_save_samples=True,
            do_not_save_grid=True,
        )
        if solver == "euler":
            p.sampler_noise_scheduler_override = uniform
        p.setup_conds = measured("text", p.setup_conds)
        p.sample = measured("denoise", p.sample)
        shared.state.begin()
        try:
            result = processing.process_images(p)
            image = result.images[0]
        finally:
            p.close()
            shared.state.end()
        torch.cuda.synchronize()
        end = time.perf_counter()
        if i == 0:
            info = PngInfo()
            suffix = ", Flow schedule override: Uniform" if solver == "euler" else ""
            info.add_text("parameters", result.infotexts[0] + suffix)
            image.save(out / "forge.png", pnginfo=info)
        saved = time.perf_counter()
        if image.size != (512, 512) or image.convert("L").getextrema()[0] == image.convert("L").getextrema()[1]:
            raise RuntimeError("Invalid image")
        observed = [t.flatten()[0].item() for t in times]
        expected = expected_grid(12)
        if function is not None and (len(grids) != 1 or not torch.equal(grids[0].cpu(), expected)):
            raise RuntimeError(f"Unexpected {function} grid: {[g.tolist() for g in grids]}")
        report["images"].append(
            {
                "seed": seed,
                "processing_seconds": end - begin,
                "png_seconds": saved - end if i == 0 else 0,
                "infotext": result.infotexts[0],
                "timesteps": observed,
                **({"sigmas": grids[0].tolist()} if function is not None else {}),
                "cfg_batches": [t.numel() for t in times],
                "stages_s": {k: a.elapsed_time(b) / 1000 for k, (a, b) in stages.items()},
                "rgb_sha256": hashlib.sha256(image.convert("RGB").tobytes()).hexdigest(),
                "shift": predictor.shift,
                "peak_allocated": torch.cuda.max_memory_allocated(),
                "peak_reserved": torch.cuda.max_memory_reserved(),
            }
        )
        print(report["images"][-1])
        if (
            set(stages) != {"text", "denoise", "vae"}
            or predictor.shift != 1.0
            or result.seed != seed
            or result.cfg_scale != 4.0
            or result.sampler_name != sampler_name
            or len(times) != 24 // batch
            or any(t.numel() != batch for t in times)
            or not torch.equal(torch.stack(times).cpu().reshape(12, 2), expected[:-1, None].expand(-1, 2))
        ):
            raise RuntimeError("Unexpected Anima schedule or CFG batches")
        if i + 1 == count:
            report["first_series_seconds"] = saved - start
            report["initial_peak_working_set"] = getattr(psutil.Process().memory_info(), "peak_wset", None)
            (out / "batched.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    mem = psutil.Process().memory_info()
    report["peak_working_set"] = getattr(mem, "peak_wset", None)
    (root / "results.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forge", type=Path, required=True, help="directory containing Forge Neo webui.py")
    parser.add_argument("--out", type=Path, default=Path("artifacts/forge-bench"))
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--solver", choices=SOLVERS, default="euler",
                        help="euler/Uniform (default), euler-a/Simple, or dpmpp-2m/Normal")
    parser.add_argument("--split-cfg", action="store_true", help="repeat warm images with serial CFG")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    for name in FILES:
        if not (args.forge / "models" / name).is_file():
            parser.error(f"missing model {name}")
    (worker if args.worker else isolate)(
        args.forge.resolve(), args.out.resolve(), args.count, args.split_cfg, args.solver
    )
