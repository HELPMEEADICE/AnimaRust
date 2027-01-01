"""CPU tests of the BF16 Wan decoder trace and diagnostic controls."""

from contextlib import redirect_stderr
import hashlib
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trace_sage_vae as trace


class TraceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def test_bf16_rounding_and_signed_zero(self):
        values = [0., -0., 1. + 2**-8, 1. + 3*2**-8]
        words = trace.bf16(values)
        self.assertEqual(words.tolist(), [0, 0x8000, 0x3f80, 0x3f82])
        self.assertEqual(trace.compare(words[:1], words[1:2])["differing"], 1)
        self.assertEqual(trace.widen(words)[-1], 1. + 2**-6)
        with self.assertRaises(ValueError):
            trace.compare(words, words[:3])

    def test_norm_reduction_counterexample(self):
        # The first four squares sum to (1 + 2^-8)^2. Further squares
        # each contribute half an FP32 ulp. Lane 16 of warp32 combines
        # three of these before adding to the partial sum in lane 0.
        for c in (96, 192, 384):
            x = np.zeros((1, 1, c), "<f4")
            x[0, 0, :4] = [1, 2**-4, 2**-4, 2**-8]
            x[0, 0, 16:96:16] = 2**-12
            candidates = trace.norm_candidates(trace.bf16(x))
            self.assertEqual(candidates["aten_4x4"].item(), 0x3f80)
            self.assertEqual(candidates["warp32"].item(), 0x3f81)

    def test_frames_only(self):
        x = np.zeros((1, 2, 1, 3, 4), "<u2")
        self.assertEqual(trace.hwc(x).shape, (3, 4, 2))
        for bad in (x.astype("f2"), x[:, :, :0], x.repeat(2, axis=2),
                    x.repeat(2, axis=0), np.full_like(x, 0xff80), np.full(x.shape, np.nan, "<f4")):
            with self.assertRaises(ValueError):
                trace.hwc(bad)

    def test_convolution_orders_preserve_inner_products(self):
        import torch

        for channels in (16, 384):
            a = torch.arange(18 * channels).reshape(2, -1)
            b = torch.arange(27 * channels).reshape(3, -1) % 19
            variants = dict(trace.convolution_orders(b, channels))
            self.assertEqual(len(variants), 2 if channels == 16 else 6)
            for key, operand in trace.convolution_orders(a, channels):
                self.assertTrue(torch.equal(a @ b.T, operand @ variants[key].T))
                self.assertFalse(torch.equal(operand, a))
            with self.assertRaises(ValueError):
                list(trace.convolution_orders(a[:, :-1], channels))

    def test_hwc_hash_and_strip_selection(self):
        import torch

        rec = trace.Recorder(self.root, ["residual.call2"])
        x = torch.arange(12, dtype=torch.float32).reshape(1, 2, 3, 2).transpose(2, 3)
        rec.save("residual", x, "test")
        rec.save("residual", x.bfloat16(), "test")
        native = x.numpy().tobytes()
        expected = trace.bf16(x.numpy()[0].transpose(1, 2, 0)).tobytes()
        self.assertEqual(rec.nodes["residual"]["source_sha256"], hashlib.sha256(native).hexdigest())
        self.assertEqual(rec.nodes["residual.call2"]["sha256"], hashlib.sha256(expected).hexdigest())
        self.assertEqual(rec.nodes["residual.call2"]["shape"], [2, 3, 2])
        self.assertFalse((self.root / "residual.bin").exists())
        self.assertEqual((self.root / "residual.call2.bin").read_bytes(), expected)
        with self.assertRaises(FileExistsError):
            trace.Recorder(self.root, ["*"]).save("residual.call2", x, "test")
        with self.assertRaises(ValueError):
            rec.finish()

    def test_host_norm_observation_is_non_invasive(self):
        import torch
        from torch import nn

        class Norm(nn.Module):
            def __init__(self):
                super().__init__()
                self.gamma = nn.Parameter(torch.ones(384, 1, 1, 1))

            def forward(self, x):
                return nn.functional.normalize(x, dim=1) * 384**.5 * self.gamma.to(x) + 0

        vae = nn.Module()
        vae.decoder = nn.Module()
        vae.decoder.middle = nn.ModuleList([nn.Module()])
        seq = nn.Sequential(Norm(), nn.SiLU()).bfloat16()
        vae.decoder.middle[0].residual = seq
        x = torch.linspace(-2, 2, 384 * 6).reshape(1, 384, 1, 2, 3).bfloat16()
        x[..., 0, 0] = 0
        rec = trace.Recorder(self.root, [])
        with torch.inference_mode():
            rec.save("decoder.conv1", x, "test")
            expected = seq(x)
            with rec.observe(vae):
                actual = seq(x)
            self.assertTrue(torch.equal(actual.view(torch.uint16), expected.view(torch.uint16)))
            seq(x)  # hooks were removed
        self.assertFalse(rec.stack)
        self.assertEqual(rec.counts[trace.NORM], 1)
        self.assertEqual(rec.norm[trace.NORM + ".norm"][0, 0, 0], 0)
        self.assertGreater(rec.norm[trace.NORM + ".clamp"][0, 0, 0], 0)
        checks = trace.analyze_norm(rec.norm, rec.gamma)
        for key in ("divide", "fp32_scale", "gamma"):
            self.assertEqual(checks[key]["differing"], 0)
        self.assertGreater(checks["bf16_scale"]["differing"], 0)

    def test_locked_source_and_output(self):
        ref = self.root / "reference"
        (ref / "diag").mkdir(parents=True)
        forge = self.root / "installation/forge"
        files = [str(forge / "models" / path) for path in trace.FILES]
        args = dict(forge=str(forge), model=files[0], text_encoder=files[1], vae=files[2],
                    width=512, height=512, steps=12, sampler="dpmpp-2m", scheduler="normal", seed=1234)
        sources = {}
        for name in trace.SOURCES:
            path = forge / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
            sources[name] = trace.sha256(path)
        meta = dict(args=args, profile="default", engine="Anima", sm=[8, 9], models=files,
                    attention=dict(vae="pytorch_attention_vae"), precision=dict(vae={"torch.bfloat16": 126892531}),
                    shapes=dict(step12=trace.LATENT, vae=[512, 512, 3]), sources=sources)
        (ref / "manifest.json").write_text(json.dumps(meta), "utf-8")
        diag = dict(shapes={"vae.input": trace.LATENT}, dtypes={"step12": "torch.float32",
                    "vae.input": "torch.bfloat16", "vae": "torch.bfloat16"})
        (ref / "diag/tensors.json").write_text(json.dumps(diag), "utf-8")
        hashes = {}
        for name in trace.DIGESTS:
            path = Path(files[2]) if name == "weights" else ref / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
            hashes[name] = trace.sha256(path)
        with patch.object(trace, "DIGESTS", hashes), patch.object(trace, "isolate") as run:
            self.assertEqual(trace.verify_source(ref, forge)[0], meta)
            for out in (ref / "nested", forge / "new", self.root):
                with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                    trace.main([str(ref), "--out", str(out)])
            run.assert_not_called()
            trace.main([str(ref), "--out", str(self.root / "new"), "--save", "decoder.*"])
            self.assertEqual(run.call_args.kwargs["extra_args"], [str(ref), "--save=decoder.*"])
            for path in (ref / "step12.bin", ref / "diag/vae.input.bin", ref / "vae.bin",
                         Path(files[2]), forge / trace.SOURCES[0]):
                saved = path.read_bytes()
                path.write_bytes(b"tampered")
                with self.subTest(path=path), self.assertRaises(ValueError):
                    trace.verify_source(ref, forge)
                path.write_bytes(saved)


if __name__ == "__main__":
    unittest.main()
