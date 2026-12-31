"""Developer-only headless benchmark of the installed ComfyUI node implementations."""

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from forge_bench import FILES, NEGATIVE, PROMPT, guard

SOLVERS = {
    "euler-a": ("euler_ancestral", "simple", "sample_euler_ancestral_RF"),
    "dpmpp-2m": ("dpmpp_2m", "normal", "sample_dpmpp_2m"),
}
FLAGS = [
    "--offline", "--disable-all-custom-nodes", "--disable-cuda-malloc",
    "--disable-dynamic-vram", "--preview-method", "none", "--fp16-unet",
    "--fp16-vae", "--fp16-text-enc", "--use-pytorch-cross-attention",
]


def launch(args):
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        root = Path(tmp)
        for name in ["comfy", "app", "comfy_api", "comfy_config", "comfy_execution",
                     "comfy_extras", "utils", "api_server", "middleware"]:
            shutil.copytree(args.comfy / name, root / name,
                            ignore=shutil.ignore_patterns("__pycache__", ".git"))
        for name in ["nodes", "node_helpers", "folder_paths", "comfyui_version",
                     "execution", "server", "protocol", "latent_preview"]:
            path = args.comfy / (name + ".py")
            shutil.copyfile(path, root / path.name)
        for name in ["user", "input", "output", "models", "temp", "custom_nodes"]:
            (root / name).mkdir()
        env = os.environ.copy()
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                   DO_NOT_TRACK="1", PIP_NO_INDEX="1", TMP=tmp, TEMP=tmp, TMPDIR=tmp,
                   HF_HOME=tmp, XDG_CACHE_HOME=tmp, TORCH_HOME=tmp, CUDA_CACHE_PATH=tmp,
                   MPLCONFIGDIR=tmp, TRITON_CACHE_DIR=tmp, TORCHINDUCTOR_CACHE_DIR=tmp)
        command = [sys.executable, "-I", "-B", "-u", str(Path(__file__).resolve()),
                   "--comfy", str(args.comfy), "--models", str(args.models),
                   "--out", str(args.out), "--solver", args.solver, "--count", str(args.count),
                   "--worker"]
        start = time.perf_counter()
        subprocess.run(command, cwd=tmp, env=env, check=True)
        elapsed = time.perf_counter() - start
        report = json.loads((root / "results.json").read_text("utf-8"))
        report["process_seconds"] = elapsed
        data = json.dumps(report, ensure_ascii=False, indent=2)
        (args.out / "results.json").write_text(data + "\n", encoding="utf-8")
        print(data)


def worker(args):
    start = time.perf_counter()
    root = Path.cwd()
    if root.parent != args.out or not root.name.startswith("tmp"):
        raise RuntimeError("Worker must run inside an isolated copy")
    guard(args.comfy)
    guard(args.models)
    sys.path.insert(0, str(root))
    sys.argv = ["nodes.py", "--base-directory", str(root), *FLAGS]
    import comfy.options
    comfy.options.enable_args_parsing()
    import nodes
    import comfyui_version
    import comfy.k_diffusion.sampling as sampling
    import comfy.utils
    import folder_paths
    from comfy_extras.nodes_model_advanced import ModelSamplingAuraFlow
    from comfy_extras.nodes_sd3 import EmptySD3LatentImage
    import numpy as np
    from PIL import Image
    import psutil
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    comfy.utils.PROGRESS_BAR_ENABLED = False
    names = []
    for group, filename in zip(["diffusion_models", "text_encoders", "vae"], FILES):
        path = args.models / filename
        folder_paths.add_model_folder_path(group, str(path.parent), is_default=True)
        if Path(folder_paths.get_full_path_or_raise(group, path.name)).resolve() != path:
            raise RuntimeError(f"Model path mismatch for {group}")
        names.append(path.name)
    torch.cuda.synchronize()
    init = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        model, = nodes.UNETLoader().load_unet(names[0], "default")
        clip, = nodes.CLIPLoader().load_clip(names[1])
        vae, = nodes.VAELoader().load_vae(names[2])
        original_shift = model.get_model_object("model_sampling").shift
        model, = ModelSamplingAuraFlow().patch_aura(model, shift=1.0)
        torch.cuda.synchronize()
        loaded = time.perf_counter()
        flow = model.get_model_object("model_sampling")
        if flow.shift != 1.0 or flow.multiplier != 1.0 or type(model.model).__name__ != "Anima":
            raise RuntimeError("Expected an Anima model with shift=1 and multiplier=1")
        sampler, scheduler, function = SOLVERS[args.solver]
        report = {
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "python": sys.version, "cuda": torch.version.cuda,
            "comfyui": comfyui_version.__version__,
            "flags": FLAGS, "models": list(FILES),
            "engine": type(model.model).__name__,
            "tokenizer": type(clip.tokenizer).__name__,
            "original_shift": original_shift, "shift": flow.shift, "multiplier": flow.multiplier,
            "sampler": sampler, "scheduler": scheduler, "sampler_function": function,
            "prompt": PROMPT, "negative": NEGATIVE, "steps": 12, "cfg": 4.0,
            "width": 512, "height": 512, "batch_size": 1,
            "initialize_seconds": init - start, "load_seconds": loaded - init,
            "images": [], "precision": {},
        }
        dit = model.model.diffusion_model
        for key, component in [("dit", dit), ("text", clip.cond_stage_model),
                               ("vae", vae.first_stage_model)]:
            precision = {}
            for p in component.parameters():
                dtype = str(p.dtype)
                precision[dtype] = precision.get(dtype, 0) + p.numel()
            report["precision"][key] = precision

        grids, times, inputs = [], [], []
        original = getattr(sampling, function)

        @wraps(original)
        def observe_grid(model, x, sigmas, *a, **kw):
            grids.append(sigmas.detach())
            return original(model, x, sigmas, *a, **kw)

        def observe(module, a, kw):
            t = a[1] if len(a) > 1 else kw["timesteps"]
            x = a[0] if a else kw["x"]
            times.append(t.detach())
            inputs.append((str(x.device), str(x.dtype)))

        setattr(sampling, function, observe_grid)
        dit.register_forward_pre_hook(observe, with_kwargs=True)
        if scheduler == "simple":
            levels = torch.tensor([1000 - int(i * (1000 / 12)) for i in range(12)]) / 1000
        else:
            levels = torch.linspace(1., .001, 12)
        expected = torch.cat((levels, levels.new_zeros(1)))

        for i in range(args.count):
            seed = 1234 + i
            times.clear()
            inputs.clear()
            grids.clear()
            events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            torch.cuda.synchronize()
            begin = time.perf_counter()
            events[0].record()
            if i == 0:  # Match ComfyUI's cached CLIP and empty latent nodes.
                positive, = nodes.CLIPTextEncode().encode(clip, PROMPT)
                negative, = nodes.CLIPTextEncode().encode(clip, NEGATIVE)
                latent = EmptySD3LatentImage.execute(512, 512, 1)[0]
            events[1].record()
            samples, = nodes.KSampler().sample(model, seed, 12, 4.0, sampler, scheduler,
                                                positive, negative, latent)
            events[2].record()
            images, = nodes.VAEDecode().decode(vae, samples)
            events[3].record()
            torch.cuda.synchronize()
            end = time.perf_counter()
            if i == 0:
                result = nodes.SaveImage().save_images(images, "comfy", extra_pnginfo={
                    "parameters": {**{k: report[k] for k in ("prompt", "negative", "sampler",
                                   "scheduler", "shift", "cfg", "steps", "models")}, "seed": seed}})
            saved = time.perf_counter()
            pixels = images[0].cpu().numpy()
            rgb = np.clip(255.0 * pixels, 0, 255).astype(np.uint8)
            if tuple(images.shape) != (1, 512, 512, 3) or not np.isfinite(pixels).all() or not np.ptp(rgb):
                raise RuntimeError("Invalid image")
            if i == 0:
                png = root / "output" / result["ui"]["images"][0]["filename"]
                with Image.open(png) as image:
                    if not np.array_equal(np.asarray(image), rgb):
                        raise RuntimeError("Saved image differs from RGB output")
                shutil.copyfile(png, args.out / "comfy.png")
            if len(grids) != 1 or not torch.equal(grids[0].cpu(), expected):
                raise RuntimeError(f"Unexpected {function} grid: {[g.tolist() for g in grids]}")
            if (len(times) != 12 or any(t.numel() != 2 for t in times)
                    or not all(dev.startswith("cuda") for dev, _ in inputs)
                    or not torch.equal(torch.cat(times).cpu().reshape(12, 2), expected[:-1, None].expand(-1, 2))):
                raise RuntimeError(f"Unexpected DiT timesteps or device: {times}, {inputs}")
            entry = {
                "seed": seed, "processing_seconds": end - begin, "png_seconds": saved - end if i == 0 else 0,
                "conditioning_cached": i > 0, "sigmas": grids[0].tolist(),
                "timesteps": [t.flatten()[0].item() for t in times], "cfg_batches": [t.numel() for t in times],
                "dit_inputs": sorted(set(inputs)),
                "stages_s": {k: events[j].elapsed_time(events[j + 1]) / 1000
                             for j, k in enumerate(("text", "denoise", "vae"))},
                "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                "peak_allocated": torch.cuda.max_memory_allocated(),
                "peak_reserved": torch.cuda.max_memory_reserved(),
            }
            report["images"].append(entry)
            print(entry)
            del images, samples
        report["first_series_seconds"] = saved - start
        report["peak_working_set"] = getattr(psutil.Process().memory_info(), "peak_wset", None)
        (root / "results.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy", type=Path, required=True, help="directory containing ComfyUI nodes.py")
    parser.add_argument("--models", type=Path, required=True, help="Forge Neo models directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--solver", choices=SOLVERS, required=True)
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.comfy = args.comfy.resolve()
    args.models = args.models.resolve()
    args.out = args.out.resolve()
    if args.count < 1:
        parser.error("--count must be positive")
    if args.out.is_relative_to(args.comfy.parent) or args.out.is_relative_to(args.models.parent):
        parser.error("--out must be outside the source installations")
    for name in FILES:
        if not (args.models / name).is_file():
            parser.error(f"missing model {name}")
    (worker if args.worker else launch)(args)
