"""CPU-only fixture tests of decoder comparison and its failure conditions."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_mixed_vae as vae


class DecoderComparison(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.candidate = self.root / "fixture"
        self.candidate.mkdir()
        self.settings = argparse.Namespace(reference=self.root, precision="auto", warmup=3, hot=10, profile=False)
        self.limits = json.loads((vae.HERE / "fp16-flow.json").read_text("utf-8"))
        z = np.arange(128, dtype="<f4").reshape(1, 16, 1, 2, 4)
        rgb = np.arange(16 * 32 * 3).astype("uint8").reshape(16, 32, 3)
        y = rgb.astype("<f4") / 127.5 - 1
        z.tofile(self.root / "step2.bin")
        z.tofile(self.candidate / "latent.bin")
        for folder in (self.root, self.candidate):
            rgb.astype("<f4").tofile(folder / "rgb.bin")
            y.tofile(folder / "vae.bin")
        Image.fromarray(rgb).save(self.candidate / "result.png")
        vae.write(self.root / "manifest.json", dict(
            args=dict(height=16, width=32, steps=2, model="fixture"),
            shapes=dict(step2=list(z.shape), vae=list(y.shape), rgb=list(rgb.shape))))
        _, latent = vae.inputs(self.root)
        self.config = dict(height=16, width=32, latent_sha256=vae.sha256(latent))
        phases = ["first"] + ["warmup"] * 3 + ["hot"] * 10
        self.results = dict(backend="fixture", device="fixture", width=32, height=16, precision={"mode": "auto"},
                            samples=[dict(index=i, phase=p, repeat_exact=True, peak_bytes=1024,
                                          seconds=.5 if p == "hot" else 2.5) for i, p in enumerate(phases)])

    def check(self):
        vae.write(self.candidate / "results.json", self.results)
        with patch("builtins.print"):
            return vae.check(self.settings, "fixture", self.candidate, self.config, self.limits)

    def test_fixed_input_and_disjoint_hot_phase(self):
        result, rows = self.check()
        self.assertEqual((len(rows), result["hot_s"]["n"], result["hot_s"]["mean"]), (14, 10, .5))
        self.assertEqual(result["errors"], [])
        self.assertFalse(result["full_trace"])

    def test_wrong_latent_rejected(self):
        (self.candidate / "latent.bin").write_bytes(bytes(512))
        with self.assertRaisesRegex(ValueError, "latent"):
            self.check()

    def test_missing_hot_iteration_rejected(self):
        self.results["samples"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.check()

    def test_bad_pixels_and_nonrepeatability_are_reported(self):
        self.results["samples"][-1]["repeat_exact"] = False
        Image.new("RGB", (32, 16)).save(self.candidate / "result.png")
        result, _ = self.check()
        self.assertTrue(any("psnr_db" in err for err in result["errors"]))
        self.assertTrue(any("PNG" in err for err in result["errors"]))
        self.assertTrue(any("Repeated" in err for err in result["errors"]))


if __name__ == "__main__":
    unittest.main()
