"""CPU fixtures for Sage validation. No CLI or GPU launches."""

from argparse import Namespace
from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sage_matrix as sage


class SageMatrixTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.ref = self.root / "refs" / "fixture"
        (self.ref / "diag").mkdir(parents=True)
        forge = self.root / "installation" / "forge"
        self.exe = self.root / "fixture.exe"
        self.exe.write_bytes(b"fixture")
        self.args = Namespace(references=[self.ref], exe=self.exe, inputs=self.exe, verify_only=False, attention="sage",
                              out=self.root / "results", benchmark_config=self.root / "config.json")
        sources = {}
        for key in ("backend/attention.py", "backend/nn/anima.py", "backend/nn/llm/llama.py",
                    "backend/nn/wan_vae.py", "modules_forge/packages/k_diffusion/sampling.py"):
            path = forge / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"source")
            sources[key] = sage.sha256(path)
        models = [str(self.root / name) for name in ("dit", "text", "vae")]
        for model in models:
            Path(model).write_bytes(b"weights")
        self.benchmark = dict(files=models, sha256={m: sage.sha256(Path(m)) for m in models})
        sage.write(self.args.benchmark_config, self.benchmark)
        components = ("dit", "text", "vae")
        self.env = dict(profile="default", sm=[8, 9], gpu="Test", engine="Anima", rng="CPU", models=models,
                        flags=[f for f in sage.forge_bench.FLAGS if not f.startswith(("--fp16-", "--use-"))],
                        attention=dict(dit="attention_sage", qwen="attention_pytorch", vae="pytorch_attention_vae"),
                        precision={k: {"torch.bfloat16": 10} for k in components},
                        packed_parameters={k: {} for k in components})
        self.meta = dict(self.env, sources=sources, cfg_batches=[[1, 0]] * 2,
                         sampler_function="sample_euler_ancestral_RF",
                         args=dict(forge=str(forge), model=models[0], text_encoder=models[1], vae=models[2],
                                   prompt="lake", negative="rain", seed=7, steps=2, width=512, height=512,
                                   sampler="euler-a", scheduler="simple", cfg=4., shift=1., serial=False,
                                   profile="default", rng="cpu", lora=[]),
                         infotext="lake\nNegative prompt: rain\nSteps: 2, Sampler: Euler a, Schedule type: Simple, "
                                  "CFG scale: 4.0, Seed: 7, Size: 512x512, RNG: CPU, Shift: 1.0, Version: test",
                         shapes={"qwen_ids": [1], "step1": [1], "step2": [1]})
        self.plan = dict(mode="auto", sage=True, accelerated_bf16=True, dit="bf16", source_text_weights=True,
                         text="fp32-dense", residual="bf16", sampler="fp32", quantized=False, condition_rows=512,
                         resolution=[512, 512], fallback=None, attention="SageAttention SM89 INT8 E4M3FN",
                         gemm="cuBLASLt BF16 FP32", vae="BF16 FP32", vae_attention="BF16 FP32")
        self.stats = dict(precision=self.plan, seed=7, device_name="Test", memory="High", cfg_batch=2,
                          backend="cuda", steps_s=[1., 1.])
        sage.write(self.ref / "environment.json", self.env)
        sage.write(self.ref / "manifest.json", self.meta)
        sage.write(self.ref / "results.json", dict(self.meta, process_seconds=3.))
        dit = ["bfloat16", 2, 16, 1, 64, 64]
        sage.write(self.ref / "diag/layers.json", {
            "dit": dict(inputs=[dit, ["float32", 2]], outputs=dit, kwargs=dict(context=["bfloat16", 2, 1, 512, 1024])),
            "vae.decoder": dict(inputs=[["bfloat16", 1, 16, 1, 64, 64]], outputs=[["bfloat16", 1, 3, 1, 512, 512]])
        })
        (self.ref / "result.png").write_bytes(b"fixture")
        for stage in self.meta["shapes"]:
            (self.ref / f"{stage}.bin").write_bytes(struct.pack("<f", 3))

    def test_only_seed_and_original_settings(self):
        argv = sage.command(self.exe, self.ref, self.meta)
        for key in sage.matrix.FIELDS:
            self.assertEqual(argv[argv.index("--" + key.replace("_", "-")) + 1], str(self.meta["args"][key]))
        for key, value in dict(backend="cuda", memory="high", precision="auto", attention="sage").items():
            self.assertEqual(argv[argv.index("--" + key) + 1], value)
        for key in ("--reference", "--noise", "--lora", "--nv-rng", "--serial-cfg"):
            self.assertNotIn(key, argv)
        for attention in ("auto", "sage"):
            args = sage.command(self.exe, self.ref, self.meta, attention)
            self.assertEqual(args.count("--attention"), 1)
            self.assertEqual(args[args.index("--attention") + 1], attention)
        with self.assertRaisesRegex(ValueError, "attention"):
            sage.command(self.exe, self.ref, self.meta, "fp16")
        for bad in (dict(width=768), dict(cfg=1), dict(serial=True), dict(profile="fp16"), dict(steps=3),
                    dict(noise="fixed.bin"), dict(scheduler="normal"), dict(lora=["a:1"]), dict(negative="bad")):
            with patch.dict(self.meta["args"], bad), self.subTest(bad=bad), self.assertRaises(ValueError):
                sage.command(self.exe, self.ref, self.meta)
        for bad in (dict(sm=[8, 6]), dict(profile="fp16"), dict(step_inputs_sha256="injected"),
                    dict(sampler_function="sample_euler"), dict(precision=dict(dit={"torch.float16": 1}))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                sage.command(self.exe, self.ref, dict(self.meta, **bad))

    def test_changed_reference_or_weights_rejected(self):
        sage.source_checks(self.ref, self.meta)
        self.assertEqual(sage.model_checks(self.meta, self.benchmark, {}), self.benchmark["sha256"])
        with self.assertRaisesRegex(ValueError, "worker results"):
            sage.source_checks(self.ref, dict(self.meta, sm=[7, 5]))
        Path(self.meta["models"][0]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed model"):
            sage.model_checks(self.meta, self.benchmark, {})
        (Path(self.meta["args"]["forge"]) / "backend/attention.py").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Different Forge source"):
            sage.source_checks(self.ref, self.meta)

    def lora_case(self, depth=28):
        # Keep all ten names, ordered adapters and all blocks. Only the matrix
        # sizes are reduced, allowing real file hashing and BF16 loading on CPU.
        self.assertEqual(len(sage.PROJECTIONS), 10)
        small = patch.object(sage, "PROJECTIONS", {name: [3, 4] for name in sage.PROJECTIONS})
        small.start()
        self.addCleanup(small.stop)
        pairs, digests, dispatch = [], [], []
        for rank, dtype, strength in ((1, "F16", 0.6), (2, "BF16", -0.35)):
            path = self.root / f"style{rank}.safetensors"
            header = {}
            end = 0
            for i in range(28):
                for name in sage.PROJECTIONS:
                    stem = f"lora_unet_blocks_{i}_{name.replace('.', '_')}"
                    for suffix, shape, size in (("lora_down.weight", [rank, 4], rank * 8),
                                                ("lora_up.weight", [3, rank], rank * 6), ("alpha", [], 2)):
                        header[f"{stem}.{suffix}"] = dict(dtype=dtype, shape=shape, data_offsets=[end, end+size])
                        end += size
            data = json.dumps(header).encode()
            path.write_bytes(struct.pack("<Q", len(data)) + data + b"\x00\x3c" * (end // 2))
            pairs.append([str(path), strength])
            digests.append(sage.sha256(path))
            dispatch.append(dict(path="lora", op="aten.mm.default", inputs=[["float32", 3, rank], ["float32", rank, 4]],
                                 outputs=["float32", 3, 4], count=10 * depth))
        dispatch.append(dict(path="lora", op="aten.mul.Tensor", inputs=[["float32", 3, 4]],
                             outputs=["float32", 3, 4], count=20 * depth))
        (self.ref / "diag/calls.json").write_text(json.dumps(dispatch), encoding="utf-8")
        weights = {}
        for name in sage.PROJECTIONS:
            key = f"dit.blocks.0.{name}"
            path = self.ref / "diag" / (key + ".weight.bin")
            path.write_bytes(b"\x80\x3f" * 12)
            weights[key] = dict(shape=[3, 4], dtype="bfloat16", source_stride=[4, 1],
                                bytes=24, sha256=sage.sha256(path))
        self.benchmark["lora"] = pairs
        self.benchmark["sha256"].update({p: digest for (p, _), digest in zip(pairs, digests)})
        targets = [f"diffusion_model.blocks.{i}.{name}.weight" for i in range(depth) for name in sage.PROJECTIONS]
        self.meta.update(online_lora=False, lora_sha256=digests, lora_targets=targets,
                         lora_merges={sage.MERGE_DTYPE: 10 * depth}, lora_weights=weights, block_inputs={})
        self.meta["args"].update(lora=[f"{name}:{value}" for name, value in pairs], dispatch=True)
        self.plan["dit_blocks"] = depth
        self.stats.update(loras=[dict(path=name, strength=struct.unpack("<f", struct.pack("<f", value))[0])
                                 for name, value in pairs], merge_lora=True, merged_matrices=10 * depth)
        return dispatch

    def test_offline_lora_order_and_cli_reports(self):
        self.lora_case(40)
        sage.model_checks(self.meta, self.benchmark, {})
        argv = sage.command(self.exe, self.ref, self.meta, "auto")
        self.assertEqual(argv.count("--merge-lora"), 1)
        self.assertEqual([argv[i+1] for i, key in enumerate(argv) if key == "--lora"], self.meta["args"]["lora"])
        sage.check_cli(self.stats, self.meta, 40)
        adapters = self.stats["loras"]
        for wrong in (dict(merge_lora=1), dict(merge_lora=False), dict(merged_matrices=800),
                      dict(merged_matrices=400.0), dict(merged_matrices=280), dict(loras=[]),
                      dict(loras=adapters[::-1]), dict(loras=[adapters[0], dict(adapters[1], strength=0.35)])):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                sage.check_cli(dict(self.stats, **wrong), self.meta, 40)
        for key in ("merge_lora", "merged_matrices", "loras"):
            with self.assertRaises(ValueError):
                sage.check_cli({k: v for k, v in self.stats.items() if k != key}, self.meta, 40)
        for wrong in (dict(online_lora=0), dict(online_lora=True), dict(args=dict(self.meta["args"], dispatch=False))):
            with self.assertRaisesRegex(ValueError, "offline LoRA"):
                sage.command(self.exe, self.ref, dict(self.meta, **wrong))

    def test_lora_hash_checks_order_and_changed_inputs(self):
        self.lora_case()
        pairs, digests = self.benchmark["lora"], self.meta["lora_sha256"]
        for wrong in (digests[::-1], digests[:1], [digests[0], "0" * 64]):
            with self.assertRaisesRegex(ValueError, "ordered LoRA SHA-256"):
                sage.model_checks(dict(self.meta, lora_sha256=wrong), None, {})
        for config in (dict(self.benchmark, lora=pairs[::-1]),
                       dict(self.benchmark, lora=[pairs[0], [pairs[1][0], 0.3]]),
                       dict(self.benchmark, sha256={**self.benchmark["sha256"], pairs[0][0]: "1" * 64})):
            with self.assertRaisesRegex(ValueError, "benchmark LoRA"):
                sage.model_checks(self.meta, config, {})
        cache = {}
        sage.model_checks(self.meta, self.benchmark, cache)
        path = Path(pairs[1][0])
        path.write_bytes(path.read_bytes()[:-1] + b"X")
        with self.assertRaisesRegex(ValueError, "ordered LoRA SHA-256"):
            sage.model_checks(self.meta, self.benchmark, cache)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "Invalid offline LoRA"):
            sage.command(self.exe, self.ref, self.meta)

    def test_lora_targets_with_two_adapters_and_expanded_40_blocks(self):
        calls = self.lora_case(40)
        checked = sage.lora_checks(self.ref, self.meta, 40)
        self.assertEqual((checked["merged_matrices"], checked["fp32_mm"]), (400, 800))
        self.assertEqual([x["source_blocks"] for x in checked["adapters"]], [28, 28])
        self.assertEqual([x["dtypes"] for x in checked["adapters"]], [["F16"], ["BF16"]])
        targets = self.meta["lora_targets"]
        self.assertEqual(checked, sage.lora_checks(self.ref, dict(self.meta, lora_targets=targets[::-1]), 40))
        for wrong in (dict(lora_targets=targets[:280]), dict(lora_targets=[targets[0], *targets[:-1]]),
                      dict(lora_merges={sage.MERGE_DTYPE: 800}), dict(lora_merges={sage.MERGE_DTYPE: 400.0}),
                      dict(lora_merges={"torch.bfloat16 + torch.float32 -> torch.bfloat16": 400})):
            with self.assertRaises(ValueError):
                sage.lora_checks(self.ref, dict(self.meta, **wrong), 40)
        for rows in (calls[:2], [*calls, calls[0]], [dict(calls[0], count=280), *calls[1:]],
                     [dict(calls[0], outputs=["float16", 3, 4]), *calls[1:]]):
            (self.ref / "diag/calls.json").write_text(json.dumps(rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "FP32 dispatch"):
                sage.lora_checks(self.ref, self.meta, 40)

    def test_lora_files_and_final_weights(self):
        self.lora_case()
        checked = sage.lora_checks(self.ref, self.meta, 28)
        self.assertEqual((checked["merged_matrices"], checked["fp32_mm"]), (280, 560))
        weights = self.meta["lora_weights"]
        first = next(iter(weights))
        for key, value in (("dtype", "float16"), ("bytes", 20), ("shape", [4, 3]), ("source_stride", [1, 3]),
                           ("sha256", "0" * 64)):
            with patch.dict(weights[first], {key: value}), self.assertRaises(ValueError):
                sage.lora_checks(self.ref, self.meta, 28)
        path = self.ref / "diag" / (first + ".weight.bin")
        path.write_bytes(b"\x80\x7f" * 12)
        weights[first]["sha256"] = sage.sha256(path)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            sage.lora_checks(self.ref, self.meta, 28)
        adapter = Path(self.benchmark["lora"][0][0])
        raw = adapter.read_bytes()
        for bad in (raw[:-1], raw[:-2] + b"\x00\x7c", raw.replace(b"lora_down", b"bad_parts", 1),
                    raw.replace(b"[1, 4]", b"[2, 2]", 1), raw.replace(b"F16", b"I16", 1)):
            adapter.write_bytes(bad)
            with self.assertRaises(ValueError):
                sage.lora_factors(adapter, 28)
        bf16 = Path(self.benchmark["lora"][1][0])
        bf16.write_bytes(bf16.read_bytes()[:-2] + b"\xc0\x7f")
        with self.assertRaisesRegex(ValueError, "non-finite LoRA factor"):
            sage.lora_factors(bf16, 28)

    def test_lora_source_hash_and_weights_are_part_of_the_reference(self):
        self.lora_case()
        forge = Path(self.meta["args"]["forge"])
        for key in sage.LORA_SOURCES:
            path = forge / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"source")
            self.meta["sources"][key] = sage.sha256(path)
        (self.ref / "results.json").write_text(json.dumps(dict(self.meta, process_seconds=3.)), encoding="utf-8")
        path = self.ref / "diag/layers.json"
        layers = json.loads(path.read_bytes())
        for i in range(28):
            layers[f"dit.blocks.{i}"] = dict(outputs=["bfloat16", 2, 1, 32, 32, 2048])
            for name in sage.PROJECTIONS:
                layers[f"dit.blocks.{i}.{name}"] = dict(weight=["bfloat16", 3, 4])
        path.write_text(json.dumps(layers), encoding="utf-8")
        sage.source_checks(self.ref, self.meta, 28)
        before = sage.fingerprints(self.ref, self.meta)
        self.assertIn("diag/calls.json", before)
        weight = "diag/dit.blocks.0.self_attn.q_proj.weight.bin"
        (self.ref / weight).write_bytes(b"changed")
        self.assertNotEqual(before[weight], sage.fingerprints(self.ref, self.meta)[weight])
        layers["dit.blocks.27.mlp.layer2"]["weight"][0] = "float16"
        path.write_text(json.dumps(layers), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "merged dit.blocks.27"):
            sage.source_checks(self.ref, self.meta, 28)
        (forge / "backend/patcher/lora.py").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Different Forge source"):
            sage.source_checks(self.ref, self.meta, 28)

    def test_reject_device_plan_or_memory_mismatch(self):
        sage.check_cli(self.stats, self.meta, 28)
        for bad in (dict(memory="Low"), dict(device_name="Other"), dict(cfg_batch=1), dict(backend="vulkan"),
                    dict(precision=dict(self.plan, condition_rows=256)),
                    dict(precision=dict(self.plan, sage=1)), dict(precision=dict(self.plan, fallback="FP16")),
                    dict(precision=dict(self.plan, sage=False)), dict(precision=dict(self.plan, vae="fp16"))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                sage.check_cli(dict(self.stats, **bad), self.meta, 28)

    def test_safetensors_directory(self):
        path = self.root / "fixture.safetensors"

        def write(header, data=b"ab"):
            path.write_bytes(struct.pack("<Q", len(header)) + header + data)

        field = b'"net.blocks.0.example":{"shape":[1],"dtype":"BF16","data_offsets":[0,2]}'
        good = b"{" + field + b"}"
        write(good)
        self.assertEqual(sage.bf16_shapes(path), {"net.blocks.0.example": [1]})
        for header in (b"{" + field + b"," + field + b"}", good.replace(b"BF16", b"F16"),
                       good.replace(b"[1]", b"[2]"), good.replace(b"[0,2]", b"[1,3]"),
                       b"{" + field + b"," + field.replace(b"example", b"other") + b"}"):
            with self.subTest(header=header), self.assertRaises(ValueError):
                write(header)
                sage.bf16_shapes(path)
        for data in (b"a", b"abc"):
            with self.subTest(data=data), self.assertRaises(ValueError):
                write(good, data)
                sage.bf16_shapes(path)

    @staticmethod
    def weights(depth):
        shared, block = sage.dit_weights()
        dit = {"net." + name: shape for name, shape in shared.items()}
        dit.update({f"net.blocks.{i}.{k}": v for i in range(depth) for k, v in block.items()})
        dit["net.llm_adapter.example"] = [134_663_680]
        if depth == 40:
            dit.update({"net.pos_embedder.seq": [256], "net.pos_embedder.dim_temporal_range": [22],
                        "net.pos_embedder.dim_spatial_range": [21]})
        return dit, {"text": [596_049_920]}, {"vae": [126_892_531]}

    @staticmethod
    def counts(depth):
        values = dict(dit={28: 1_956_405_248, 40: 2_786_883_584}[depth], text=730_713_600, vae=126_892_531)
        return {component: {"torch.bfloat16": count} for component, count in values.items()}

    def test_depth_matches_actual_directory_not_trace_or_filename(self):
        for depth in (28, 40):
            meta = dict(self.meta, precision=self.counts(depth))
            with patch.object(sage, "bf16_shapes", side_effect=self.weights(depth)):
                self.assertEqual(sage.model_depth(meta), depth)
            for component in ("dit", "text", "vae"):
                for wrong in (1, float(meta["precision"][component]["torch.bfloat16"])):
                    counts = self.counts(depth)
                    counts[component]["torch.bfloat16"] = wrong
                    with (self.subTest(depth=depth, component=component, wrong=wrong),
                          patch.object(sage, "bf16_shapes", side_effect=self.weights(depth)),
                          self.assertRaisesRegex(ValueError, "component counts")):
                        sage.model_depth(dict(meta, precision=counts))
        with (patch.object(sage, "bf16_shapes", side_effect=self.weights(28)),
              self.assertRaisesRegex(ValueError, "component counts")):
            sage.model_depth(meta)

    def test_reject_missing_aliased_or_changed_block_weights(self):
        meta = dict(self.meta, precision=self.counts(40))
        dit, text, vae = self.weights(40)
        key = "net.blocks.39.self_attn.q_norm.weight"
        for invalid in (self.weights(39)[0], self.weights(41)[0], self.weights(52)[0],
                        {k: v for k, v in dit.items() if k != key},
                        {k.replace("blocks.19.", "blocks.40."): v for k, v in dit.items()},
                        {k.replace("blocks.19.", "blocks.019."): v for k, v in dit.items()},
                        {**dit, key.removeprefix("net."): dit[key]},
                        {**dit, key: [1, 128]}, {**dit, "net.pos_embedder.seq": [255]}):
            with (patch.object(sage, "bf16_shapes", side_effect=[invalid, text, vae]),
                  self.assertRaises(ValueError)):
                sage.model_depth(meta)

    @staticmethod
    def shapes(depth):
        latent = [1, 16, 1, 64, 64]
        shapes = dict(noise=latent, pred=latent, neg_pred=latent, step1=latent, step2=latent,
                      attn=[1, 1024, 2048], rope=[1, 1024, 16, 128], rgb=[512, 512, 3], vae=[512, 512, 3])
        for prefix in ("", "neg_"):
            shapes.update({prefix + "qwen_ids": [1, 3], prefix + "t5_ids": [1, 4],
                           prefix + "text": [1, 3, 1024], prefix + "cond": [1, 512, 1024]})
        shapes.update({f"block{i}": [1, 1, 32, 32, 2048] for i in range(depth)})
        return shapes

    def test_full_root_inventory_and_geometry(self):
        for depth in (28, 40):
            shapes = self.shapes(depth)
            sage.stage_shapes(dict(self.meta, shapes=shapes), depth)
            for key in shapes:
                broken = dict(shapes)
                broken["substitute"] = broken.pop(key)
                with self.subTest(depth=depth, key=key), self.assertRaises(ValueError):
                    sage.stage_shapes(dict(self.meta, shapes=broken), depth)
        for wrong in (self.shapes(28), {**shapes, "block39": [1]}, {**shapes, "step3": shapes["step2"]}):
            with self.assertRaises(ValueError):
                sage.stage_shapes(dict(self.meta, shapes=wrong), 40)

    def large_meta(self, w, h):
        paths = [str(Path(self.meta["args"]["forge"]) / "models" / f) for f in sage.forge_bench.FILES]
        a = dict(self.meta["args"], width=w, height=h, steps=12, sampler="dpmpp-2m", scheduler="normal",
                 dispatch=True, model=paths[0], text_encoder=paths[1], vae=paths[2])
        info = (f"lake\nNegative prompt: rain\nSteps: 12, Sampler: DPM++ 2M, Schedule type: Normal, "
                f"CFG scale: 4.0, Seed: 7, Size: {w}x{h}, RNG: CPU, Shift: 1.0, Version: test")
        latent = [1, 16, 1, h // 8, w // 8]
        shapes = self.shapes(28)
        shapes.update(noise=latent, pred=latent, neg_pred=latent, attn=[1, w*h//256, 2048],
                      rope=[1, w*h//256, 16, 128], vae=[h, w, 3], rgb=[h, w, 3])
        shapes.update({f"block{i}": [1, 1, h//16, w//16, 2048] for i in range(28)})
        shapes.update({f"step{i+1}": latent for i in range(12)})
        return dict(self.meta, args=a, precision=self.counts(28), models=paths, infotext=info,
                    sampler_function="sample_dpmpp_2m", shapes=shapes, cfg_batches=[[1, 0]] * 12)

    @staticmethod
    def dispatch_rows(n):
        rows = []
        for i in range(28):
            for stage, m in (("self_attn", n), ("cross_attn", 512)):
                padded = (m + 63) // 64 * 64
                inputs = [["int8", 2, 16, n, 128], ["int8", 2, 16, m, 128],
                          ["float8_e4m3fn", 2, 16, 128, padded], ["bfloat16", 2, 16, n, 128],
                          ["float32", 2, 16, (n+127)//128*32], ["float32", 2, 16, padded//16],
                          ["float32", 2, 16, 128]]
                rows.append(dict(path=f"dit.blocks.{i}.{stage}", op=sage.probe_sage.KERNEL, count=2,
                                 inputs=inputs, outputs=["float32", 0]))
        return rows

    def test_large_geometries_require_explicit_sage_and_full_plan(self):
        for w, h, n in ((768, 768, 2304), (1024, 1024, 4096), (832, 1216, 3952), (1216, 832, 3952)):
            meta = self.large_meta(w, h)
            with self.assertRaisesRegex(ValueError, "512x512"):
                sage.command(self.exe, self.ref, meta)
            argv = sage.command(self.exe, self.ref, meta, large=True)
            auto = sage.command(self.exe, self.ref, meta, "auto", large=True, large_auto=True)
            self.assertEqual(auto[auto.index("--attention") + 1], "auto")
            with self.assertRaises(ValueError):
                sage.command(self.exe, self.ref, meta, "sage", large=True, large_auto=True)
            for flag, value in (("--width", str(w)), ("--height", str(h)), ("--attention", "sage")):
                self.assertEqual(argv[argv.index(flag) + 1], value)
            sage.stage_shapes(meta, 28)
            self.assertEqual(len(meta["shapes"]), 55)
            data = self.ref / "diag/calls.json"
            data.write_text(json.dumps(self.dispatch_rows(n)), encoding="utf-8")
            audit = sage.large_dispatch(self.ref, meta, 28)
            self.assertEqual((audit["calls"], audit["queries"]), (112, n))
            plan = dict(self.plan, dit_blocks=28, resolution=[w, h])
            stats = dict(self.stats, precision=plan, steps_s=[1.] * 12)
            sage.check_cli(stats, meta, 28, large=True)
            with self.assertRaises(ValueError):
                sage.check_cli(stats, meta, 28)
            for change in (dict(sage=False), dict(resolution=[512, 512]), dict(memory="Low"),
                           dict(dit_blocks=40), dict(vae="fp16"), dict(fallback="other"), dict(quantized=True),
                           dict(condition_rows=n), dict(attention="FP16"), dict(gemm="cuBLASLite")):
                bad = (dict(stats, **change) if "memory" in change else
                       dict(stats, precision=dict(plan, **change)))
                with self.subTest(change=change, size=(w, h)), self.assertRaises(ValueError):
                    sage.check_cli(bad, meta, 28, large=True)

    def test_large_rejects_wrong_workload_and_missing_or_unpadded_dispatch(self):
        meta = self.large_meta(832, 1216)
        with self.assertRaises(ValueError):
            sage.command(self.exe, self.ref, meta, "auto", large=True)
        for w, h in ((512, 512), (768, 1024), (1024, 1008)):
            with self.assertRaises(ValueError):
                sage.command(self.exe, self.ref, self.large_meta(w, h), large=True)
        for change in (dict(dispatch=False), dict(steps=20), dict(sampler="euler"), dict(cfg=3),
                       dict(scheduler="uniform"), dict(shift=3.), dict(lora=["adapter"])):
            with patch.dict(meta["args"], change), self.assertRaises(ValueError):
                sage.command(self.exe, self.ref, meta, large=True)
        with self.assertRaisesRegex(ValueError, "standard Forge model"):
            sage.command(self.exe, self.ref, dict(meta, models=self.meta["models"]), large=True)
        flipped = self.large_meta(1216, 832)
        for key in ("step12", "noise", "block27", "rgb", "vae"):
            with patch.dict(meta["shapes"], {key: flipped["shapes"][key]}), self.assertRaises(ValueError):
                sage.stage_shapes(meta, 28)
        stats = dict(self.stats, steps_s=[1.] * 12, precision=dict(self.plan, dit_blocks=28, resolution=[1216, 832]))
        with self.assertRaisesRegex(ValueError, "resolution"):
            sage.check_cli(stats, meta, 28, large=True)
        rows = self.dispatch_rows(3952)
        wrong = self.dispatch_rows(3952)[0]
        wrong["inputs"][2][-1] = 3952  # V must be padded to 3968.
        for bad in (rows[:-1], rows + [rows[0]], [wrong, *rows[1:]],
                    [dict(rows[0], count=1), *rows[1:]], [dict(rows[0], op="sdpa"), *rows[1:]]):
            (self.ref / "diag/calls.json").write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SM89 dispatch"):
                sage.large_dispatch(self.ref, meta, 28)

    def test_large_reference_only_validates_55_nodes_and_real_layer_geometry(self):
        meta = self.large_meta(832, 1216)
        for f in meta["models"]:
            Path(f).parent.mkdir(parents=True, exist_ok=True)
            Path(f).write_bytes(b"fixture")
        env = {name: meta[name] for name in self.env}
        for name, data in (("environment.json", env), ("manifest.json", meta),
                           ("results.json", dict(meta, process_seconds=3.)),
                           ("diag/calls.json", self.dispatch_rows(3952))):
            (self.ref / name).write_text(json.dumps(data), encoding="utf-8")
        for name in meta["shapes"]:
            (self.ref / (name + ".bin")).touch()
        path = self.ref / "diag/layers.json"
        layers = json.loads(path.read_bytes())
        latent = ["bfloat16", 2, 16, 1, 152, 104]
        layers["dit"].update(inputs=[latent, ["float32", 2]], outputs=latent)
        layers["vae.decoder"].update(inputs=[["bfloat16", 1, 16, 1, 152, 104]],
                                     outputs=[["bfloat16", 1, 3, 1, 1216, 832]])
        layers.update({f"dit.blocks.{i}": dict(outputs=["bfloat16", 2, 1, 76, 52, 2048]) for i in range(28)})
        path.write_text(json.dumps(layers), encoding="utf-8")
        self.args.large, self.args.verify_only, self.args.benchmark_config = True, True, None
        for bad in (dict(attention="auto"), dict(dit_blocks=40)):
            with patch.dict(vars(self.args), bad), self.assertRaises(ValueError):
                sage.run(self.args)
        with (patch.object(sage, "bf16_shapes", side_effect=self.weights(28)),
              patch.object(sage.matrix, "verify", return_value={"nodes": 55}),
              patch.object(sage.matrix, "execute") as child, redirect_stdout(StringIO())):
            self.assertEqual(sage.run(self.args), 0)
            child.assert_not_called()
        report = json.loads((self.args.out / "report.json").read_bytes())
        self.assertTrue(report["config"]["large"])
        self.assertEqual(report["dit_blocks"], 28)
        checks = report["jobs"][0]["checks"]
        self.assertEqual(checks["nodes"], 55)
        self.assertEqual(checks["dispatch"]["sha256"], checks["files_sha256"]["diag/calls.json"])
        layers["vae.decoder"]["outputs"][0][-2:] = [832, 1216]
        path.write_text(json.dumps(layers), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "VAE output"):
            sage.source_checks(self.ref, meta, 28)

    def test_40_block_preflight_checks_worker_layers_count_and_files(self):
        # The tensor reader and model payloads are separate checks. Only test the
        # inventories here, without creating multi-gigabyte mock model files.
        meta = dict(self.meta, shapes=self.shapes(40), precision=self.counts(40))
        for file, data in (("environment.json", dict(self.env, precision=meta["precision"])),
                           ("results.json", dict(meta, process_seconds=3.)), ("manifest.json", meta)):
            (self.ref / file).write_text(json.dumps(data), encoding="utf-8")
        for name in meta["shapes"]:
            (self.ref / (name + ".bin")).touch()
        path = self.ref / "diag/layers.json"
        layers = json.loads(path.read_bytes())
        layers.update({f"dit.blocks.{i}": {"outputs": ["bfloat16", 2, 1, 32, 32, 2048]} for i in range(40)})
        path.write_text(json.dumps(layers), encoding="utf-8")

        def preflight(count):
            with (patch.object(sage, "bf16_shapes", side_effect=self.weights(40)),
                  patch.object(sage.matrix, "verify", return_value={"nodes": count})):
                return sage.preflight(self.ref, meta, self.benchmark, {})

        result = preflight(57)
        self.assertEqual(result["dit_blocks"], 40)
        self.assertEqual(result["nodes"], 15 + 40 + self.meta["args"]["steps"])
        for wrong in (45, 56, 57.0, 58):
            with self.subTest(nodes=wrong), self.assertRaisesRegex(ValueError, "node count"):
                preflight(wrong)
        (self.ref / "block39.bin").rename(self.ref / "block40.bin")
        with self.assertRaisesRegex(ValueError, "root stage files"):
            preflight(57)
        layers["dit.blocks.40"] = layers.pop("dit.blocks.39")
        path.write_text(json.dumps(layers), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Forge block layers"):
            preflight(57)

    def test_cli_depth_and_legacy_reporting(self):
        for depth in (28, 40):
            plan = dict(self.plan, dit_blocks=depth)
            sage.check_cli(dict(self.stats, precision=plan), self.meta, depth)
            for wrong in (None, True, 40 if depth == 28 else 28, float(depth), str(depth)):
                with self.subTest(depth=depth, wrong=wrong), self.assertRaisesRegex(ValueError, "dit_blocks"):
                    sage.check_cli(dict(self.stats, precision=dict(plan, dit_blocks=wrong)), self.meta, depth)
        sage.check_cli(self.stats, self.meta, 28)
        with self.assertRaisesRegex(ValueError, "dit_blocks"):
            sage.check_cli(self.stats, self.meta, 40)
        with self.assertRaisesRegex(ValueError, "step timings"):
            sage.check_cli(dict(self.stats, steps_s=[1.]), self.meta, 28)

    def mock_checks(self, ref, meta, benchmark, cache):
        return dict(dit_blocks=28, nodes=len(meta["shapes"]), files_sha256=sage.fingerprints(ref, meta))

    def test_pinned_and_inferred_runs_reject_mixed_depths(self):
        self.args.verify_only = True
        other = self.root / "other"
        shutil.copytree(self.ref, other)
        self.args.references = [self.ref, other]

        def checks(ref, *args):
            value = self.mock_checks(ref, *args)
            value["dit_blocks"] = 40 if ref == other else 28
            return value

        for depth, passed in ((None, [True, False]), (40, [False, True]), (28, [True, False])):
            self.args.dit_blocks = depth
            self.args.out = self.root / f"out-{depth}"
            with (patch.object(sage, "preflight", checks), patch.object(sage.matrix, "execute") as child,
                  redirect_stdout(StringIO())):
                self.assertEqual(sage.run(self.args), 1)
                child.assert_not_called()
            report = json.loads((self.args.out / "report.json").read_bytes())
            self.assertEqual(report["dit_blocks"], depth or 28)
            self.assertEqual([j["passed"] for j in report["jobs"]], passed)
            self.assertEqual([j["dit_blocks"] for j in report["jobs"]], [28, 40])

    def test_reference_only_never_starts_cli(self):
        self.args.verify_only = True
        with (patch.object(sage, "preflight", self.mock_checks),
              patch.object(sage.matrix.subprocess, "run") as child, redirect_stdout(StringIO())):
            self.assertEqual(sage.run(self.args), 0)
            child.assert_not_called()
        self.assertFalse(json.loads((self.args.out / "report.json").read_bytes())["free_sampling"])
        self.args.out = self.ref / "invalid"
        with self.assertRaises(ValueError):
            sage.run(self.args)

    def test_auto_never_accepts_a_fallback_even_with_matching_tensors(self):
        self.args.attention = "auto"

        def execute(argv, folder, *args):
            self.assertEqual(argv[argv.index("--attention") + 1], "auto")
            trace = folder / "trace"
            trace.mkdir()
            for key in self.meta["shapes"]:
                shutil.copyfile(self.ref / f"{key}.bin", trace / f"{key}.bin")
            return dict(self.stats, precision=dict(self.plan, sage=False, fallback="hardware")), []

        with (patch.object(sage, "preflight", self.mock_checks), patch.object(sage.matrix, "execute", execute),
              patch.object(sage.matrix, "check_draws", return_value={}), redirect_stdout(StringIO())):
            self.assertEqual(sage.run(self.args), 1)
        report = json.loads((self.args.out / "report.json").read_bytes())
        self.assertEqual(report["config"]["attention"], "auto")
        job = report["jobs"][0]
        self.assertFalse(job["passed"])
        self.assertEqual(job["exact"], 3)
        self.assertIn("active Sage", job["errors"][0])

    def test_keep_failed_and_missing_nodes_and_continue_to_next_case(self):
        bad = self.root / "refs" / "bad"
        shutil.copytree(self.ref, bad)
        self.args.references = [self.root / "missing", bad, self.ref]

        def execute(argv, folder, meta, device, cfg_batch):
            trace = folder / "trace"
            trace.mkdir()
            fail = folder.name.endswith("-bad")
            for key in self.meta["shapes"]:
                if fail and key == "step1":
                    continue
                value = 4. if fail and key == "qwen_ids" else 3.
                (trace / f"{key}.bin").write_bytes(struct.pack("<f", value))
            return dict(self.stats, memory="Low" if fail else "High"), []

        with (patch.object(sage, "preflight", self.mock_checks), patch.object(sage.matrix, "execute", execute),
              patch.object(sage.matrix, "check_draws", return_value={}), redirect_stdout(StringIO())):
            self.assertEqual(sage.run(self.args), 1)
            with self.assertRaises(FileExistsError):
                sage.run(self.args)
        report = json.loads((self.args.out / "report.json").read_bytes())
        self.assertFalse(report["passed"])
        self.assertFalse(report["strict_precision_match"])
        self.assertEqual([j["passed"] for j in report["jobs"]], [False, False, True])
        failure = report["jobs"][1]
        self.assertEqual(failure["failed"], ["qwen_ids", "step1"])
        self.assertIn("High memory", failure["errors"][0])
        self.assertEqual(report["jobs"][2]["exact"], 3)
        with (self.args.out / "metrics.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 7)
        self.assertEqual(rows[3]["stage"], "step2")
        self.assertEqual(rows[3]["stage_passed"], "True")
        self.assertEqual(rows[3]["passed"], "False")


if __name__ == "__main__":
    unittest.main()
