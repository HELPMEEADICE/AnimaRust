"""Capture Forge process_images at its native rounding boundaries in an isolated worker."""

import argparse
from collections import Counter
from contextlib import nullcontext
from functools import wraps
import hashlib
import inspect
import json
import math
from pathlib import Path
import sys
import time

# -I deliberately excludes the script directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from forge_bench import FLAGS, FILES, NEGATIVE, PROMPT, SOLVERS, guard, isolate
from forge_lora import apply_loras


def write(path, payload):
    path.write_text(json.dumps(payload, default=str, ensure_ascii=False, indent=2) + "\n", "utf-8")


def raw_tensor(folder, name, x):
    import numpy as np
    import torch

    if sys.byteorder != "little" or x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"Unexpected tensor format for {name}: {x.dtype}")
    cpu = x.detach().cpu().contiguous()
    if not np.isfinite(cpu.float().numpy()).all():
        raise ValueError(f"Non-finite DiT tensor {name}")
    data = cpu.view(torch.uint8).numpy().tobytes()
    with (folder / (name + ".bin")).open("xb") as f:
        f.write(data)
    return dict(dtype=str(x.dtype).removeprefix("torch."), shape=list(x.shape),
                source_stride=list(x.stride()), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def raw_manifest(diag, folder, manifest):
    data = (json.dumps(manifest, indent=2) + "\n").encode()
    with (folder / "manifest.json").open("xb") as f:
        f.write(data)
    return dict(manifest=(folder / "manifest.json").relative_to(diag.parent).as_posix(),
                sha256=hashlib.sha256(data).hexdigest())


class BlockInputs:
    """Observe one complete CFG block without reconstructing intermediates."""

    stages = ("self_attn", "cross_attn", "mlp")
    block = "dit.blocks.0"

    def __init__(self, diag, *, step=1, index=0, folder=None):
        if sys.byteorder != "little":
            raise ValueError("--block-inputs requires little-endian raw tensors")
        self.diag = diag
        self.step, self.index = step, index
        self.block = f"dit.blocks.{index}"
        self.root = folder if folder is not None else diag / "block"
        self.root.mkdir()
        self.active = False
        self.pending = None
        self.values = {}
        self.inputs = {"dit.x_embedder": "x_embedder.in", "dit.t_embedder.1": "t_embedder.1.in"}
        self.outputs = {"dit": "dit.out", self.block: f"block{index}"}
        for path in ("x_embedder.proj.0", "x_embedder", "t_embedder.0", "t_embedder.1.linear_1",
                     "t_embedder.1.activation", "t_embedder.1.linear_2", "t_embedding_norm"):
            self.outputs["dit." + path] = path
        for stage in self.stages:
            norm = self.block + ".layer_norm_" + stage
            self.inputs[norm] = stage + ".residual"
            self.outputs[norm] = stage + ".norm"
            self.outputs[self.block + "." + stage] = stage + ".out"
            for index in range(3):
                path = f"{self.block}.adaln_modulation_{stage}.{index}"
                self.outputs[path] = f"{stage}.modulation.{index}"
            if stage == "mlp":
                self.inputs[self.block + ".mlp.layer1"] = "mlp.layer1.in"
                for layer in ("layer1", "activation", "layer2"):
                    self.outputs[self.block + ".mlp." + layer] = "mlp." + layer
            else:
                for layer in ("q_proj", "k_proj", "v_proj", "output_proj"):
                    name = stage + "." + layer
                    self.inputs[self.block + "." + name] = name + ".in"
                    self.outputs[self.block + "." + name] = name
        # Self Q and K use a fused RMS/RoPE call, bypassing the norm modules.
        # Their actual returned values come from the existing compute_qkv tap.
        for key in "qkv":
            self.outputs[f"{self.block}.cross_attn.{key}_norm"] = "cross_attn." + key

    def retain(self, name, tensor):
        if name in self.values:
            raise ValueError(f"Duplicate block tensor {name}")
        if tensor.shape[0] != (1 if name == "rope_emb" else 2):
            raise ValueError(f"Unexpected batch for {name}: {tensor.shape}")
        # Only keep references during sampling. In this Forge path all observed
        # modulation, gate and residual operations are out-of-place.
        self.values[name] = tensor

    def begin(self, branch, args, kwargs):
        if sorted(branch) != [0, 1] or self.values:
            raise ValueError("--block-inputs requires a single merged first-step CFG batch")
        self.cfg = list(branch)
        self.active = True
        for i, key in enumerate(("x", "timesteps", "context")):
            self.retain(("latent", "t", "context")[i], args[i] if i < len(args) else kwargs[key])

    def enter(self, path, args, kwargs):
        if path == self.block:
            self.retain("global", kwargs["adaln_lora_B_T_3D"])
            self.retain("rope_emb", kwargs["rope_emb_L_1_1_D"])
        if path in self.inputs:
            self.retain(self.inputs[path], args[0])

    def leave(self, path, result):
        if path in self.outputs:
            self.retain(self.outputs[path], result)
        if path == "dit":
            self.active = False
        # Match each functional operation to the module just completed.
        # This disambiguates Ada and gate addcmul even for a single token.
        for stage in self.stages:
            if path == self.block + ".adaln_modulation_" + stage:
                self.pending = stage, "modulation"
            elif path == self.block + ".layer_norm_" + stage:
                self.pending = stage, "scale"
            elif path == self.block + "." + stage:
                self.pending = stage, "gate"

    def dispatch(self, op, args, result):
        if self.pending is None:
            return
        stage, kind = self.pending
        if op == "aten.add.Tensor" and kind == "modulation":
            self.retain(stage + ".modulation", result)
        elif op == "aten.add.Tensor" and kind == "scale":
            self.retain(stage + ".scale", args[0])
            self.pending = stage, "ada"
            return
        elif op == "aten.addcmul.default" and kind == "ada":
            self.retain(stage + ".shift", args[0])
            self.retain(stage + ".scale_plus_one", args[2])
            self.retain(stage + ".ada", result)
        elif op == "aten.addcmul.default" and kind == "gate":
            self.retain(stage + ".gate", args[1])
            self.retain(stage + ".after_gate", result)
        else:
            return
        self.pending = None

    def finish(self, report):
        required = {"latent", "context", "t", "global", "rope_emb", "self_attn.q",
                    "self_attn.k", "self_attn.v", *self.inputs.values(), *self.outputs.values()}
        for stage in self.stages:
            required.update(stage + "." + name for name in
                            ("modulation", "shift", "scale", "scale_plus_one", "ada", "gate", "after_gate"))
        if self.active or self.pending or set(self.values) != required:
            raise ValueError(f"Incomplete first-step block capture: {required ^ set(self.values)}")
        tensors = {name: raw_tensor(self.root, name, x) for name, x in self.values.items()}
        for left, right in (("self_attn.after_gate", "cross_attn.residual"),
                            ("cross_attn.after_gate", "mlp.residual"), ("mlp.after_gate", f"block{self.index}"),
                            ("global", "t_embedder.1.linear_2")):
            if tensors[left]["sha256"] != tensors[right]["sha256"]:
                raise ValueError(f"Discontinuous block capture: {left} and {right}")
        manifest = dict(step=self.step, cfg=self.cfg, profile=report["profile"], attention=report["attention"]["dit"],
                        storage="little-endian contiguous, original dtype", tensors=tensors)
        if self.root != self.diag / "block":
            manifest["index"] = self.index
        self.values.clear()
        return raw_manifest(self.diag, self.root, manifest)


class DitTrace:
    """Full merged-CFG outputs for every denoising step, plus optional selected block taps."""

    def __init__(self, diag, depth, steps, inspect_blocks, report):
        if any(not (1 <= s <= steps and 0 <= i < depth) for s, i in inspect_blocks):
            raise ValueError(f"Expected steps 1..{steps} and blocks 0..{depth - 1}")
        self.diag = diag
        self.root = diag / "dit"
        self.root.mkdir()
        self.depth, self.steps, self.report = depth, steps, report
        self.inspect = inspect_blocks
        self.outputs = {"dit.x_embedder": "x_embedder", "dit.t_embedding_norm": "t_embedding_norm",
                        "dit.t_embedder.1.linear_2": "global", "dit.final_layer": "final_layer", "dit": "pred"}
        self.outputs.update({f"dit.blocks.{i}": f"block{i}" for i in range(depth)})
        self.folder = None
        self.details = {}
        self.records = []

    def save(self, name, value):
        if name in self.tensors or value.shape[0] != 2:
            raise ValueError(f"Duplicate or split CFG tensor {name} in step {self.step}")
        self.tensors[name] = raw_tensor(self.folder, name, value)

    def begin(self, branch, args, kwargs):
        if self.folder or sorted(branch) != [0, 1] or len(self.records) >= self.steps:
            raise ValueError("--trace-dit requires exactly one merged CFG batch per step")
        self.step = len(self.records) + 1
        self.cfg = list(branch)
        self.folder = self.root / f"step{self.step}"
        self.folder.mkdir()
        self.tensors = {}
        for i, name in enumerate(("x", "timesteps", "context")):
            self.save(("latent", "t", "context")[i], args[i] if i < len(args) else kwargs[name])
        for step, index in self.inspect:
            if step == self.step:
                detail = BlockInputs(self.diag, step=step, index=index, folder=self.folder / f"block{index}")
                detail.begin(branch, args, kwargs)
                self.details[index] = detail

    def leave(self, path, result):
        for detail in self.details.values():
            detail.leave(path, result)
        if path in self.outputs:
            self.save(self.outputs[path], result)
        if path != "dit":
            return
        if set(self.tensors) != {"latent", "t", "context", *self.outputs.values()}:
            raise ValueError(f"Incomplete DiT trace in step {self.step}")
        details = {f"block{i}": d.finish(self.report) for i, d in self.details.items()}
        manifest = dict(step=self.step, cfg=self.cfg, tensors=self.tensors, details=details)
        self.records.append(raw_manifest(self.diag, self.folder, manifest))
        self.details.clear()
        self.folder = None

    def finish(self):
        if self.folder or len(self.records) != self.steps:
            raise ValueError("Incomplete DiT step trace")
        manifest = dict(depth=self.depth, steps=self.records, profile=self.report["profile"],
                        attention=self.report["attention"]["dit"], inspect=self.inspect,
                        storage="little-endian contiguous, original dtype")
        return raw_manifest(self.diag, self.root, manifest)


def inspect_position(value):
    parts = value.split(":")
    if len(parts) != 2 or not all(part.isdecimal() for part in parts):
        raise argparse.ArgumentTypeError("Expected STEP:BLOCK, e.g. 3:27")
    return tuple(map(int, parts))


def load(forge, out, profile, files=FILES):
    start = time.perf_counter()
    root = Path.cwd()
    if root.parent != out or not root.name.startswith("tmp") or root.is_relative_to(forge.parent):
        raise RuntimeError("Worker must run inside an isolated copy")
    guard(forge)
    sys.path.insert(0, str(root))
    flags = FLAGS if profile == "fp16" else [f for f in FLAGS if not f.startswith(("--fp16-", "--use-"))]
    sys.argv = ["webui.py", "--data-dir", str(root), *flags]
    import webui  # noqa: F401  use unmodified initialization
    import torch
    from modules import processing, sd_models, shared
    from modules_forge.main_entry import refresh_model_loading_parameters
    from backend import attention
    from backend.nn.llm import llama

    mm = torch.backends.cuda.matmul
    if profile == "fp16":
        mm.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        mm.allow_fp16_reduced_precision_reduction = False
    elif profile != "default":
        raise ValueError(profile)
    paths = [forge / "models" / f for f in files]
    checkpoint, encoder, vae = map(str, paths)
    info = sd_models.CheckpointInfo(checkpoint)
    info.register()
    shared.opts.data.update(sd_model_checkpoint=info.title, forge_additional_modules=[encoder, vae],
                            live_previews_enable=False, randn_source="CPU", return_grid=False)
    refresh_model_loading_parameters()
    torch.cuda.synchronize()
    init = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    processing.manage_model_and_prompt_cache(processing.StableDiffusionProcessingTxt2Img())
    model = shared.sd_model
    torch.cuda.synchronize()
    loaded = time.perf_counter()
    components = dict(dit=model.forge_objects.unet.model.diffusion_model,
                      text=model.forge_objects.clip.cond_stage_model,
                      vae=model.forge_objects.vae.first_stage_model)
    precision = {}
    packed = {}
    for name, component in components.items():
        counts = Counter()
        layouts = Counter()
        for p in component.parameters():
            counts[str(p.dtype)] += p.numel()
            if hasattr(p, "_qdata"):
                layouts[str(p._layout_cls)] += 1
            elif getattr(p, "gguf_cls", None) is not None:
                layouts[p.gguf_cls.__name__] += 1
        precision[name] = dict(counts)
        packed[name] = dict(layouts)
    metadata = dict(
        gpu=torch.cuda.get_device_name(), sm=torch.cuda.get_device_capability(),
        torch=str(torch.__version__), python=sys.version, cuda=torch.version.cuda,
        engine=type(model).__name__, rng=shared.opts.randn_source, profile=profile,
        flags=flags, models=list(map(str, paths)), initialize_seconds=init - start,
        load_seconds=loaded - init, precision=precision, packed_parameters=packed,
        allow_tf32=mm.allow_tf32, cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        allow_fp16_accumulation=mm.allow_fp16_accumulation,
        allow_fp16_reduced_precision_reduction=mm.allow_fp16_reduced_precision_reduction,
        allow_bf16_reduced_precision_reduction=mm.allow_bf16_reduced_precision_reduction,
        allow_fp16_bf16_reduction_math_sdp=torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed(),
        attention=dict(dit=attention.attention_function.__name__,
                       qwen=llama.attention_function.__name__,
                       vae=attention.attention_function_vae.__name__),
    )
    return model, components, metadata


def worker(a):
    model, components, report = load(a.forge, a.out, a.profile, (a.model, *FILES[1:]))
    import numpy as np
    import torch
    from check_forge_precision import predictor_details, verify_schedule
    from torch.utils._python_dispatch import TorchDispatchMode
    from modules import processing, shared
    from backend.nn.llm import llama
    from backend.patcher import base as patcher
    from backend.args import dynamic_args
    import k_diffusion.sampling as sampling

    out = a.out
    diag = out / "diag"
    diag.mkdir()
    write(out / "environment.json", report)
    print(report)
    shapes, extras, dtypes = {}, {}, {}
    layers, calls, kernels = {}, Counter(), {}
    step, branch, prefix = 0, [], ""
    stack = []
    block_inputs = BlockInputs(diag) if a.block_inputs else None
    trace = DitTrace(diag, len(components["dit"].blocks), a.steps, a.inspect_dit, report) if a.trace_dit else None
    sage = None
    if a.sage:
        from backend import attention
        from probe_sage import SageCapture

        sage = SageCapture(diag, report)

        def sage_scope():
            return (stack[-1] if stack and step == 1 and 0 in branch else None, branch)

    merged = Counter()
    loras = [(str(Path(name).resolve()), float(scale)) for name, scale in
             (s.rsplit(":", 1) for s in a.lora)]
    if loras:
        def lora_digests():
            result = []
            for path, _ in loras:
                with open(path, "rb") as f:
                    result.append(hashlib.file_digest(f, "sha256").hexdigest())
            return result

        report.update(lora_sha256=lora_digests(), lora_targets=[], lora_weights={})
        apply_loras(a.forge, model, loras)
        report["online_lora"] = dynamic_args.online_lora
        merge = patcher.merge_lora_to_weight

        @wraps(merge)
        def observe_merge(patches, weight, key, computation_dtype=torch.float32):
            report["lora_targets"].append(str(key))
            stack.append("lora")
            try:
                updated = merge(patches, weight, key, computation_dtype=computation_dtype)
            finally:
                stack.pop()
            merged[f"{weight.dtype} + {computation_dtype} -> {updated.dtype}"] += 1
            return updated

        patcher.merge_lora_to_weight = observe_merge
    te = model.text_processing_engine_qwen
    dit = components["dit"]
    vae = components["vae"]
    sampler_name, scheduler, fn = SOLVERS[a.solver]
    fn = fn or "sample_euler"
    grid, times, batches = [], [], []

    def save(name, x, *, extra=False):
        catalog = extras if extra else shapes
        if name in catalog:
            return
        data = x.detach().float().cpu().contiguous().numpy().astype("<f4", copy=False)
        if not np.isfinite(data).all():
            raise ValueError(f"Non-finite {name}")
        catalog[name] = list(data.shape)
        dtypes[name] = str(x.dtype)
        data.tofile((diag if extra else out) / (name + ".bin"))

    def describe(x):
        if torch.is_tensor(x):
            return [str(x.dtype).removeprefix("torch."), *x.shape]
        if isinstance(x, dict):
            return {k: describe(v) for k, v in x.items() if torch.is_tensor(v)}
        if isinstance(x, (tuple, list)):
            return [describe(t) for t in x if torch.is_tensor(t)]
        return None

    class Calls(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if sage and sage.active is not None:
                sage.dispatch(str(func), args, result)
            if block_inputs and block_inputs.active and stack and stack[-1] == block_inputs.block:
                block_inputs.dispatch(str(func), args, result)
            if trace and trace.details and stack:
                for detail in trace.details.values():
                    if stack[-1] == detail.block:
                        detail.dispatch(str(func), args, result)
            if a.dispatch and (step <= 1 or step >= a.steps):
                op = str(func)
                if a.trace_text and stack and stack[-1] == "lora" and op == "aten.mm.default":
                    left, right = args
                    key = f"{left.shape[0]}-{left.shape[1]}-{right.shape[1]}"
                    samples = report.setdefault("lora_mm", {})
                    if key not in samples:
                        # Sample original operands and the unscaled FP32 result
                        # without substituting data anywhere in the forward pass.
                        samples[key] = dict(device=str(result.device), tensors={
                            item: raw_tensor(diag, f"merge-{key}-{item}", tensor)
                            for item, tensor in (("up", left), ("down", right), ("mm", result))})
                if any(w in op for w in ("mm.", "addmm", "linear.", "conv2d", "conv3d", "layer_norm", "rms_norm", "convolution",
                                         "attention", "softmax", "silu", "gelu", "addcmul", "rope",
                                         "int8", "fp8", "quant", "scaled_mm", "int_mm",
                                         "rsqrt", "vector_norm", "mean.", "add.", "mul.", "sub.", "div.")):
                    path = stack[-1] if stack else "outside"
                    calls[(path, op, json.dumps(describe(args)), json.dumps(describe(result)))] += 1
            return result

    original_cond = model.get_learned_conditioning

    @wraps(original_cond)
    def condition(prompt, *args, **kwargs):
        nonlocal prefix
        prefix = "neg_" if prompt.is_negative_prompt else ""
        result = original_cond(prompt, *args, **kwargs)
        save(prefix + "cond", result[0])
        return result

    model.get_learned_conditioning = condition
    tokenize = te.qwen_tokenizer.tokenize_with_weights

    @wraps(tokenize)
    def qtokens(*args, **kwargs):
        result = tokenize(*args, **kwargs)
        save(prefix + "qwen_ids", torch.tensor([[pair[0] for pair in result[0]]]))
        return result

    te.qwen_tokenizer.tokenize_with_weights = qtokens
    preprocess = te._preprocess

    @wraps(preprocess)
    def observe_text(text, ids, weights):
        save(prefix + "text", text)
        save(prefix + "t5_ids", ids)
        save(prefix + "weights", weights, extra=True)
        return preprocess(text, ids, weights)

    te._preprocess = observe_text
    qwen_attention = llama.attention_function

    @wraps(qwen_attention)
    def qwen(q, k, v, *args, **kwargs):
        for key, t in zip("qkv", (q, k, v)):
            save(prefix + "qwen." + key, t.transpose(1, 2), extra=True)
        r = qwen_attention(q, k, v, *args, **kwargs)
        save(prefix + "qwen.sdpa", r, extra=True)
        return r

    llama.attention_function = qwen
    original = getattr(sampling, fn)

    # For some fractional shifts, FP32 evaluation of sigma(1) is one or
    # more ULPs away from 1. Preserve the RNG draw before noise_scaling.
    if a.shift != 1.0:
        predictor = model.forge_objects.unet.model.predictor
        scale_noise = predictor.noise_scaling

        @wraps(scale_noise)
        def observe_noise(sigma, noise, *args, **kwargs):
            if sigma.item() != 1.0:
                save("noise", noise)
            return scale_noise(sigma, noise, *args, **kwargs)

        predictor.noise_scaling = observe_noise

    @wraps(original)
    def sample(net, x, sigmas, *args, **kwargs):
        predictor = model.forge_objects.unet.model.predictor
        report["predictor"] = predictor_details(predictor.shift, predictor.multiplier, predictor.sigmas)
        grid.extend(sigmas.tolist())
        if grid[0] != 1.0:
            save("initial_latent", x, extra=True)
        else:
            save("noise", x)
        # The RF ancestral wrapper forwards its callback positionally.
        bound = inspect.signature(original).bind(net, x, sigmas, *args, **kwargs)
        callback = bound.arguments.get("callback")
        if a.solver == "euler-a":
            noise_sampler = bound.arguments.get("noise_sampler") or sampling.default_noise_sampler(x)

            def increment(*args, **kwargs):
                value = noise_sampler(*args, **kwargs)
                save(f"increment{step}", value, extra=True)
                return value

            bound.arguments["noise_sampler"] = increment

        def observe(info):
            i = info["i"]
            if i:
                save(f"step{i}", info["x"])
            if not i:
                save("denoised", info["denoised"], extra=True)
            if callback:
                return callback(info)

        bound.arguments["callback"] = observe
        y = original(*bound.args, **bound.kwargs)
        save(f"step{a.steps}", y)
        return y

    setattr(sampling, fn, sample)

    def before_dit(m, args, kwargs):
        nonlocal step, branch
        branch = kwargs["transformer_options"]["cond_or_uncond"]
        batches.append(list(branch))
        if block_inputs and len(batches) == 1:
            block_inputs.begin(branch, args, kwargs)
        if trace:
            trace.begin(branch, args, kwargs)
        t = args[1] if len(args) > 1 else kwargs["timesteps"]
        times.append(t.tolist())
        if 0 in branch:
            step += 1

    dit.register_forward_pre_hook(before_dit, with_kwargs=True)

    def after_dit(m, args, output):
        for i, kind in enumerate(branch):
            save("neg_pred" if kind else "pred", output[i:i + 1])

    dit.register_forward_hook(after_dit)
    attn = dit.blocks[0].self_attn
    qkv = attn.compute_qkv

    def capture_qkv(*args, **kwargs):
        result = qkv(*args, **kwargs)
        if step == 1 and 0 in branch:
            i = branch.index(0)
            save("rope", result[0][i:i + 1])
            for key, t in zip("qkv", result):
                if block_inputs and block_inputs.active:
                    block_inputs.retain("self_attn." + key, t)
                save(key, t[i:i + 1], extra=True)
        return result

    attn.compute_qkv = capture_qkv

    def inspect_qkv(index, original_qkv):
        @wraps(original_qkv)
        def observed(*args, **kwargs):
            result = original_qkv(*args, **kwargs)
            if index in trace.details:
                for key, t in zip("qkv", result, strict=True):
                    trace.details[index].retain("self_attn." + key, t)
            return result
        return observed

    if trace:
        for index in {i for _, i in a.inspect_dit}:
            module = dit.blocks[index].self_attn
            module.compute_qkv = inspect_qkv(index, module.compute_qkv)

    def observe_layer(path):
        def enter(m, args, kwargs):
            stack.append(path)
            if block_inputs and block_inputs.active:
                block_inputs.enter(path, args, kwargs)
            if trace and trace.details:
                for detail in trace.details.values():
                    detail.enter(path, args, kwargs)
            if path not in layers:
                w = getattr(m, "weight", None)
                layers[path] = dict(type=type(m).__qualname__, inputs=describe(args),
                                    kwargs=describe(kwargs), weight=describe(w))
                if (a.trace_text and path.startswith("text.qwen3_06b.model.layers.")
                        and path.endswith("_proj") and torch.is_tensor(w)):
                    report.setdefault("text_weights", {})[path] = raw_tensor(diag, path + ".native", w)
                if (loras and a.block_inputs and path.startswith("dit.blocks.0.")
                        and path.endswith(("_proj", "mlp.layer1", "mlp.layer2"))):
                    # Observe the actual weights after all patches and the final cast.
                    report["lora_weights"][path] = raw_tensor(diag, path + ".weight", w)
                if hasattr(w, "_qdata"):
                    layers[path].update(packed=describe(w._qdata), layout=str(w._layout_cls))
                if getattr(w, "gguf_cls", None) is not None:
                    layers[path]["gguf"] = w.gguf_cls.__name__
            if path.startswith("dit.blocks.0.") and step == 1 and 0 in branch:
                if path.endswith(("self_attn.q_proj", "self_attn.output_proj", "cross_attn.q_proj",
                                  "cross_attn.output_proj", "mlp.layer1")):
                    i = branch.index(0)
                    save(path + ".in", args[0][i:i + 1], extra=True)
            if path == "dit.final_layer.linear" and step == 1 and 0 in branch:
                i = branch.index(0)
                save(path + ".in", args[0][i:i + 1], extra=True)
            if path == "vae.conv2":
                save("vae.input", args[0], extra=True)
            if path in ("text.qwen3_06b.model.layers.0.self_attn.q_proj", "text.qwen3_06b.llm_adapter.blocks.0.self_attn.q_proj"):
                save(prefix + path + ".in", args[0], extra=True)
                save(prefix + path + ".weight", m.weight, extra=True)

        def leave(m, args, result):
            layers[path].setdefault("outputs", describe(result))
            if stack.pop() != path:
                raise RuntimeError(path)
            if block_inputs and block_inputs.active:
                block_inputs.leave(path, result)
            if trace and trace.folder:
                trace.leave(path, result)
            if path.startswith("dit.") and step == 1 and 0 in branch:
                i = branch.index(0)
                if path.startswith("dit.blocks.") and path.count(".") == 2:
                    save("block" + path.split(".")[-1], result[i:i + 1])
                elif path == "dit.blocks.0.self_attn":
                    save("attn", result[i:i + 1])
                if torch.is_tensor(result) and path.startswith(("dit.blocks.0.", "dit.t_", "dit.x_embedder",
                                                                "dit.final_layer")):
                    save(path, result[i:i + 1], extra=True)
            if (a.trace_text and path.startswith("text.qwen3_06b.model.layers.")) or path.startswith(("text.qwen3_06b.model.layers.0", "text.qwen3_06b.llm_adapter.blocks.0",
                                "text.qwen3_06b.model.embed_tokens", "text.qwen3_06b.llm_adapter.embed")):
                t = result[0] if isinstance(result, tuple) else result
                if torch.is_tensor(t):
                    save(prefix + path, t, extra=True)
            if path == "vae.decoder":
                save("vae", result[0][0, :, 0].permute(1, 2, 0))

        return enter, leave

    for label, component in components.items():
        for name, m in component.named_modules():
            path = f"{label}.{name}".rstrip(".")
            enter, leave = observe_layer(path)
            m.register_forward_pre_hook(enter, with_kwargs=True)
            m.register_forward_hook(leave)

    def capture_profile(label, func):
        @wraps(func)
        def profiled(*args, **kwargs):
            if label in kernels:
                return func(*args, **kwargs)
            activity = torch.profiler.ProfilerActivity.CUDA
            with torch.profiler.profile(activities=[activity]) as prof:
                result = func(*args, **kwargs)
            kernels[label] = dict(Counter(e.name for e in prof.events() if e.device_type.name == "CUDA"))
            write(diag / "kernels.json", kernels)
            return result
        return profiled

    if a.kernels:
        selected = dict(qwen=components["text"].qwen3_06b.model.layers[0],
                        adapter=components["text"].qwen3_06b.llm_adapter.blocks[0],
                        dit=dit.blocks[0], vae=vae.decoder)
        # Quantized files can retain unquantized first/last transformer blocks.
        for i, block in enumerate(dit.blocks):
            w = block.self_attn.q_proj.weight
            if hasattr(w, "_qdata") or getattr(w, "gguf_cls", None) is not None:
                if i:
                    selected[f"dit.blocks.{i}"] = block
                break
        for key, m in selected.items():
            m.forward = capture_profile(key, m.forward)
    shared.opts.data["batch_cond_uncond"] = not a.serial
    p = processing.StableDiffusionProcessingTxt2Img(
        prompt=a.prompt, negative_prompt=a.negative, sampler_name=sampler_name, scheduler=scheduler,
        seed=a.seed, steps=a.steps, width=a.width, height=a.height, cfg_scale=4.0, distilled_cfg_scale=a.shift,
        batch_size=1, n_iter=1, do_not_save_samples=True, do_not_save_grid=True,
    )
    if a.solver == "euler":
        def uniform(n):
            times = torch.arange(n, -1, -1, dtype=torch.float32, device="cpu") / n
            return model.forge_objects.unet.model.predictor.sigma(times)

        p.sampler_noise_scheduler_override = uniform
    shared.state.begin()
    try:
        with (Calls() if a.dispatch or sage or block_inputs or a.inspect_dit else nullcontext(),
              sage.hook(attention, sage_scope) if sage else nullcontext()):
            result = processing.process_images(p)
    finally:
        p.close()
        shared.state.end()
    image = result.images[0].convert("RGB")
    image.save(out / "result.png")
    save("rgb", torch.from_numpy(np.array(image)))
    write(diag / "layers.json", layers)
    write(diag / "calls.json", [dict(path=p, op=o, inputs=json.loads(i), outputs=json.loads(y), count=n)
                                for (p, o, i, y), n in calls.items()])
    write(diag / "tensors.json", dict(shapes=extras, dtypes=dtypes))
    if sage:
        report["sage"] = sage.finish()
    if block_inputs:
        report["block_inputs"] = block_inputs.finish(report)
    if trace:
        report["trace_dit"] = trace.finish()
    if loras and not merged:
        raise RuntimeError("LoRA configured but no merged weight was observed")
    expected = {"noise", "pred", "neg_pred", "attn", "rope", "vae", "rgb"}
    expected.update(tag + name for name in ("text", "qwen_ids", "t5_ids", "cond") for tag in ("", "neg_"))
    expected.update(f"block{i}" for i in range(len(dit.blocks)))
    expected.update(f"step{i+1}" for i in range(a.steps))
    if set(shapes) != expected:
        raise RuntimeError(f"Trace mismatch: {set(shapes) ^ expected}")
    if (step != a.steps or len(grid) != a.steps + 1 or result.seed != a.seed or result.cfg_scale != 4.
            or model.forge_objects.unet.model.predictor.shift != a.shift or image.size != (a.width, a.height)):
        raise RuntimeError("Unexpected generation parameters")
    if a.serial and any(len(branches) != 1 for branches in batches):
        raise RuntimeError("Expected serial CFG branches")
    if a.solver == "euler-a" and any(f"increment{i}" not in extras for i in range(1, a.steps)):
        raise RuntimeError("Missing ancestral noise draws")
    params = dict(forge=a.forge, model=report["models"][0], text_encoder=report["models"][1],
                  vae=report["models"][2], prompt=a.prompt, negative=a.negative, lora=a.lora, seed=a.seed,
                  cfg=4., shift=a.shift, width=a.width, height=a.height, steps=a.steps, rng="cpu", sampler=a.solver,
                  scheduler="uniform" if a.solver == "euler" else scheduler.lower(), profile=a.profile,
                  serial=a.serial, dispatch=a.dispatch, kernels=a.kernels)
    sources = {f: hashlib.sha256((a.forge / f).read_bytes()).hexdigest() for f in (
        "backend/nn/anima.py", "backend/nn/llm/llama.py", "backend/nn/wan_vae.py",
        "backend/text_processing/anima_engine.py", "backend/attention.py", "backend/operations.py",
        "backend/memory_management.py", "backend/sampling/sampling_function.py",
        "modules_forge/packages/k_diffusion/sampling.py", "backend/modules/k_model.py",
        "backend/modules/k_prediction.py", "modules/sd_samplers_kdiffusion.py", "modules/sd_schedulers.py",
        "backend/operations_gguf.py", "backend/operations_mixed_precision.py",
        "backend/patcher/base.py", "backend/patcher/lora.py", "modules/processing.py",
        "modules_forge/packages/comfy/weight_adapter/lora.py")}
    if loras:
        if lora_digests() != report["lora_sha256"]:
            raise RuntimeError("LoRA data changed during capture")
        source = "extensions-builtin/sd_forge_lora/networks.py"
        sources[source] = hashlib.sha256((a.forge / source).read_bytes()).hexdigest()
    report.update(args=params, sources=sources, sigmas=grid, timesteps=times, cfg_batches=batches,
                  sampler_function=fn, infotext=result.infotexts[0], shapes=shapes, lora_merges=dict(merged),
                  rgb_sha256=hashlib.sha256(image.tobytes()).hexdigest())
    verify_schedule(report, expected_shift=a.shift)
    write(out / "manifest.json", report)
    write(Path("results.json"), report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forge", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--lora", action="append", default=[], metavar="PATH:WEIGHT")
    parser.add_argument("--solver", choices=SOLVERS, default="dpmpp-2m")
    parser.add_argument("--profile", choices=("default", "fp16"), default="default")
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--negative", default=NEGATIVE)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--shift", type=float, default=1.0)
    parser.add_argument("--dispatch", action="store_true")
    parser.add_argument("--sage", action="store_true", help="Capture first self/cross SM89 SageAttention tensors")
    parser.add_argument("--trace-text", action="store_true", help="Capture every Qwen layer and final projection weights")
    parser.add_argument("--block-inputs", action="store_true",
                        help="Capture both merged CFG branches at first-step DiT block 0 in native dtypes")
    parser.add_argument("--trace-dit", action="store_true", help="Save both CFG branches at every step and block")
    parser.add_argument("--inspect-dit", type=inspect_position, action="append", default=[], metavar="STEP:BLOCK",
                        help="With --trace-dit, also inspect this 1-based step and 0-based block. Repeatable.")
    parser.add_argument("--kernels", action="store_true")
    parser.add_argument("--serial", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--count", type=int, choices=[1], default=1, help=argparse.SUPPRESS)
    a = parser.parse_args()
    if a.sage and (a.profile != "default" or not sys.dont_write_bytecode):
        parser.error("--sage requires python -I -B and --profile default")
    if a.block_inputs and (a.serial or not sys.flags.isolated or not sys.dont_write_bytecode):
        parser.error("--block-inputs requires python -I -B and merged CFG without --serial")
    if a.trace_dit and (a.serial or not sys.flags.isolated or not sys.dont_write_bytecode):
        parser.error("--trace-dit requires python -I -B and merged CFG without --serial")
    if a.inspect_dit and (not a.trace_dit or len(set(a.inspect_dit)) != len(a.inspect_dit)
                          or any(not (1 <= s <= a.steps and 0 <= i < 40) for s, i in a.inspect_dit)):
        parser.error("Use distinct --inspect-dit STEP:BLOCK positions within --trace-dit bounds")
    if not math.isfinite(a.shift) or a.shift <= 0:
        parser.error("Shift must be positive and finite")
    a.forge, a.out = a.forge.resolve(), a.out.resolve()
    a.model = (a.model or a.forge / "models" / FILES[0]).resolve()
    if a.worker:
        return worker(a)
    if a.out.exists() or a.out.is_relative_to(a.forge.parent):
        parser.error("Use a fresh directory outside Forge")
    if min(a.width, a.height, a.steps) < 1 or a.width % 16 or a.height % 16:
        parser.error("Positive steps and image dimensions divisible by 16 required")
    args = [item for key in ("model", "profile", "prompt", "negative", "seed", "width", "height", "steps", "shift")
            for item in ("--" + key, str(getattr(a, key)))]
    args += ["--" + key for key in ("dispatch", "kernels", "serial", "sage") if getattr(a, key)]
    if a.block_inputs:
        args.append("--block-inputs")
    if a.trace_text:
        args.append("--trace-text")
    if a.trace_dit:
        args.append("--trace-dit")
        for s, i in a.inspect_dit:
            args += ["--inspect-dit", f"{s}:{i}"]
    for item in a.lora:
        path, strength = item.rsplit(":", 1)
        path = Path(path).resolve()
        if not path.is_file() or path.suffix.lower() != ".safetensors" or not math.isfinite(float(strength)):
            parser.error("LoRA requires a local SafeTensors file and a finite strength")
        args += ["--lora", f"{path}:{strength}"]
    isolate(a.forge, a.out, 1, False, a.solver, worker_script=__file__, extra_args=args)


if __name__ == "__main__":
    main()
