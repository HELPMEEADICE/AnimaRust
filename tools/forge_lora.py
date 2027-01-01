"""Shared LoRA setup for isolated, trusted Forge workers."""
from pathlib import Path
import shutil
import sys
import time


def apply_loras(forge, model, loras):
    """Use the installed Anima layer mapping, including the text branch."""
    if not loras:
        return None
    import torch
    from backend.args import dynamic_args
    from modules import shared

    private = Path.cwd() / "private_lora"
    shutil.copytree(forge / "extensions-builtin/sd_forge_lora", private,
                    ignore=shutil.ignore_patterns("__pycache__", ".git"))
    # Extensions are disabled during initialization. The built-in loader
    # expects this option and creates its discovery directory when imported.
    shared.cmd_opts.lora_dir = str(private / "empty")
    shared.cmd_opts.lora_dirs = []
    sys.path.insert(0, str(private))
    import networks

    torch.cuda.synchronize()
    start = time.perf_counter()
    objects = model.forge_objects.shallow_copy()
    for path, weight in loras:
        unet, clip = networks.load_lora_for_models(
            objects.unet, objects.clip, networks.load_torch_file(path), weight, weight,
            filename=path, online_mode=dynamic_args.online_lora,
        )
        if unet is objects.unet and clip is objects.clip:
            raise RuntimeError(f"Forge did not patch any model for {path}")
        objects.unet, objects.clip = unet, clip
    model.forge_objects_after_applying_lora = objects.shallow_copy()
    model.forge_objects = objects
    torch.cuda.synchronize()
    return time.perf_counter() - start
