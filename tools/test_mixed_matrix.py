"""CPU-only fixtures for the free-running Forge matrix and its failure paths."""

from argparse import Namespace
import csv
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mixed_matrix as matrix


class MixedMatrix(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.ref = self.root / "references" / "fixture"
        self.ref.mkdir(parents=True)
        self.out = self.root / "results"
        self.exe = self.root / "fixture"
        self.exe.write_bytes(b"fixture")
        self.meta = dict(
            profile="fp16", engine="Anima", rng="CPU", models=["a", "b", "c"],
            precision={}, attention={}, sigmas=[1., .5, 0.], cfg_batches=[[1, 0]] * 2,
            args=dict(model="a", text_encoder="b", vae="c", prompt="(lake:1.1)", negative="cloud",
                      seed=7, steps=2, width=16, height=16, sampler="euler-a", scheduler="simple",
                      cfg=4, shift=1, profile="fp16", rng="cpu", lora=[]),
            infotext="(lake:1.1)\nNegative prompt: cloud\nSteps: 2, Seed: 7, Size: 16x16",
            shapes={"qwen_ids": [1], "step1": [1], "step2": [1]})

    def launch(self):
        return matrix.launch(self.exe, "cuda", self.out, self.meta)

    def test_convrot_rejects_unmatched_route_or_capture(self):
        m = self.meta
        m.update(profile="default", sm=[8, 9], packed_parameters={"dit": {"TensorWiseINT8Layout": 640}},
                 attention={"dit": "attention_sage"}, shapes={f"block{i}": [1] for i in range(40)})
        m["args"].update(profile="default", width=512, height=512)
        cmd, batch = self.launch()
        self.assertEqual(matrix.convrot_command(cmd, m, batch), cmd + ["--attention", "sage-int8"])
        for bad, count in ((cmd, 1), (cmd + ["--attention", "fp16"], 2)):
            with self.assertRaises(ValueError):
                matrix.convrot_command(bad, m, count)
        m["shapes"].pop("block38")
        with self.assertRaises(ValueError):
            matrix.convrot_command(cmd, m, batch)

    def test_case_groups(self):
        self.assertEqual(matrix.expand(["core", "fp16", "quant"]), matrix.expand(["all"]))
        self.assertEqual(matrix.expand(["fp16-serial", "custom"]), ["fp16-serial", "custom"])
        with self.assertRaises(ValueError):
            matrix.expand(["../old"])

    def test_exact_inputs_and_merged_lora(self):
        command, batch = self.launch()
        self.assertEqual(batch, 2)
        self.assertEqual(command[command.index("--attention") + 1], "fp16")
        for key in matrix.FIELDS:
            self.assertEqual(command[command.index("--" + key.replace("_", "-")) + 1], str(self.meta["args"][key]))
        for forbidden in ("--noise", "--reference", "--serial-cfg", "--lora", "--nv-rng", str(self.ref)):
            self.assertNotIn(forbidden, command)
        self.meta.update(cfg_batches=[[0], [1]] * 2, online_lora=False, lora_merges={"half": 280})
        specs = [str(self.exe) + ":0.6", str(self.exe) + ":-0.4"]
        self.meta["args"]["lora"] = specs
        command, batch = self.launch()
        self.assertEqual(batch, 1)
        self.assertIn("--serial-cfg", command)
        self.assertIn("--merge-lora", command)
        self.assertEqual([command[i + 1] for i, key in enumerate(command) if key == "--lora"], specs)

    def test_route_follows_profile_and_checks_active_cli(self):
        with (patch.dict(self.meta, profile="default"), patch.dict(self.meta["args"], profile="default")):
            self.assertNotIn("--attention", self.launch()[0])
        plan = dict(mode="auto", dit="fp16", sage=False, accelerated_bf16=False,
                    attention="FP16 cooperative, online FP32 softmax", fallback=None)
        for i, change in enumerate(({}, dict(sage=True), dict(dit="bf16"), dict(sage=None),
                                    dict(accelerated_bf16=True), dict(fallback="disabled"),
                                    dict(attention="FP32 online"))):
            folder = self.root / str(i)
            folder.mkdir()
            argv, batch = matrix.launch(self.exe, "vulkan", folder, self.meta)
            self.assertEqual(argv[argv.index("--attention") + 1], "fp16")
            stats = dict(backend="vulkan", cfg_batch=2, steps_s=[.1, .1], seed=7, precision=plan | change)

            def run(command, *, stdout, **kwargs):
                stdout.write(json.dumps(stats).encode())
                return Namespace(returncode=0)

            with patch.object(matrix.subprocess, "run", run):
                _, errors = matrix.execute(argv, folder, self.meta, "vulkan", batch)
            self.assertEqual(bool(errors), bool(change))

    def test_large_epilogue_experiment_is_explicit_and_requires_both_signals(self):
        self.meta["args"].update(width=768, height=768)
        argv, batch = matrix.launch(self.exe, "vulkan", self.out, self.meta)
        ambient = {"ANIMA_VK_ROUND_GEMM": "0", matrix.VK_LARGE: "1", "PATH": "tool"}
        self.assertEqual(matrix.worker_environment(ambient, argv), {"PATH": "tool"})
        with self.assertRaises(ValueError):
            matrix.worker_environment(ambient, self.launch()[0], vk_large_epilogues=True)
        self.out.mkdir()
        for flag, marker, count in [(False, True, 56), (True, False, 56), (True, True, 0), (True, True, 56)]:
            folder = self.out / f"{flag}-{marker}-{count}"
            folder.mkdir()

            def worker(cmd, *, stdout, stderr, env):
                self.assertEqual(env[matrix.VK_LARGE], "1")
                self.assertNotIn("ANIMA_VK_ROUND_GEMM", env)
                if marker:
                    stderr.write(matrix.VK_LARGE_MARKER.encode() + b"\n")
                stdout.write(json.dumps(dict(backend="vulkan", seed=7, cfg_batch=batch, steps_s=[1., 1.],
                    precision=dict(mode="auto", vulkan_large_epilogues=flag, vulkan_large_epilogues_enabled=flag,
                                   vulkan_large_epilogue_dispatches=[
                                       dict(kernel="round128", mnk=[4608, 2048, 2048], count=336),
                                       dict(kernel="gelu128", mnk=[4608, 8192, 2048], count=count)]))).encode())
                return Namespace(returncode=0)

            with (patch.dict(matrix.os.environ, ambient),
                  patch.object(matrix, "check_fp16_native"), patch.object(matrix.subprocess, "run", worker)):
                _, errors = matrix.execute(argv, folder, self.meta, "vulkan", batch, vk_large_epilogues=True)
            self.assertEqual(not errors, bool(flag and marker and count))

    def test_bad_manifest_rejected(self):
        for key, replacement in [("seed", 71), ("prompt", "lake"), ("negative", "sky"),
                                 ("model", "other"), ("noise", "noise.bin"), ("serial", True)]:
            with patch.dict(self.meta["args"], {key: replacement}), self.assertRaises(ValueError):
                self.launch()
        self.meta["cfg_batches"].pop()
        with self.assertRaisesRegex(ValueError, "CFG"):
            self.launch()

    def test_ancestral_draws_and_grid(self):
        (self.ref / "diag").mkdir()
        (self.ref / "noise.bin").write_bytes(bytes(256))
        (self.ref / "diag/increment1.bin").write_bytes(bytes([1]) * 256)
        raw = struct.pack("<3f", *self.meta["sigmas"]) + bytes(256) + bytes([1]) * 256
        with patch.object(matrix.subprocess, "check_output", return_value=raw):
            self.assertEqual(matrix.check_draws(self.exe, self.ref, self.meta)["draws"], 2)
            (self.ref / "diag/increment1.bin").write_bytes(bytes(256))
            with self.assertRaisesRegex(ValueError, "draw 1"):
                matrix.check_draws(self.exe, self.ref, self.meta)
            self.meta["sigmas"][1] = .6
            with self.assertRaisesRegex(ValueError, "sigma"):
                matrix.check_draws(self.exe, self.ref, self.meta)

    def test_errors_keep_following_nodes_and_backends(self):
        matrix.write(self.ref / "manifest.json", self.meta)
        for key in self.meta["shapes"]:
            (self.ref / f"{key}.bin").write_bytes(struct.pack("<f", 3))
        args = Namespace(out=self.out, references=self.ref.parent, exe=self.exe, inputs=self.exe,
                         devices=["cuda", "vulkan"])

        def fixture(command, folder, meta, device, cfg_batch):
            trace = folder / "trace"
            trace.mkdir()
            for key in meta["shapes"]:
                value = 3.
                if device == "cuda":
                    value = {"qwen_ids": 4., "step1": float("nan")}.get(key, value)
                (trace / f"{key}.bin").write_bytes(struct.pack("<f", value))
            return {}, []

        with (patch.object(matrix, "verify", return_value={"nodes": 3}),
              patch.object(matrix, "check_draws", return_value={}),
              patch.object(matrix, "execute", fixture)):
            self.assertEqual(matrix.run(args, ["missing", "fixture"]), 1)
            with self.assertRaises(FileExistsError):
                matrix.run(args, ["fixture"])
        jobs = [json.loads(line) for line in (self.out / "summary.jsonl").read_bytes().splitlines()]
        self.assertEqual([job["passed"] for job in jobs], [False, False, False, True])
        self.assertEqual(jobs[2]["first_failure"], "qwen_ids")
        self.assertEqual(jobs[2]["failed"], ["qwen_ids", "step1"])
        with (self.out / "metrics.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 8)
        self.assertEqual(rows[4]["exact"], "True")
        self.assertEqual(len((self.out / "metrics.jsonl").read_bytes().splitlines()), len(rows))


if __name__ == "__main__":
    unittest.main()
