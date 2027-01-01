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

    def test_reject_device_plan_or_memory_mismatch(self):
        sage.check_cli(self.stats, self.meta)
        for bad in (dict(memory="Low"), dict(device_name="Other"), dict(cfg_batch=1), dict(backend="vulkan"),
                    dict(precision=dict(self.plan, condition_rows=256)),
                    dict(precision=dict(self.plan, sage=1)), dict(precision=dict(self.plan, fallback="FP16")),
                    dict(precision=dict(self.plan, sage=False)), dict(precision=dict(self.plan, vae="fp16"))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                sage.check_cli(dict(self.stats, **bad), self.meta)

    def mock_checks(self, ref, meta, benchmark, cache):
        return dict(nodes=len(meta["shapes"]), files_sha256=sage.fingerprints(ref, meta))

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
