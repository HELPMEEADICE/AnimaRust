"""CPU-only tests of the Wan convolution bias diagnostic."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_vae_bias as probe


class BiasProbe(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.forge = self.root / "installation/forge"
        self.reference = self.root / "trace"
        (self.reference / "diag").mkdir(parents=True)
        self.forge.mkdir(parents=True)
        self.vae = self.forge / "test.safetensors"
        self.manifest = dict(profile="fp16", args=dict(forge=str(self.forge), vae=str(self.vae),
                                                     width=512, height=512, steps=12, sampler="dpmpp-2m"))
        (self.reference / "manifest.json").write_text(json.dumps(self.manifest), "utf-8")
        hashes = {}
        for name in probe.DIGESTS:
            path = self.vae if name == "weights" else self.reference / name
            path.write_bytes(name.encode())
            hashes[name] = hashlib.sha256(name.encode()).hexdigest()
        replacement = patch.object(probe, "DIGESTS", hashes)
        replacement.start()
        self.addCleanup(replacement.stop)

    def test_bias_rounding_and_gemm_control(self):
        # Halfway at 1.0 rounds to 1.0 before adding another half-ulp.
        acc = np.array([[1. + 2**-11, -1. - 2**-11]], dtype="f4")
        bias = np.array([2**-11, -(2**-11)], dtype="f2")
        no_bias = acc.astype("f2")
        early = no_bias + bias
        late = (acc + bias.astype("f4")).astype("f2")
        result = probe.analyze(early, early, no_bias, early, acc, bias, early, late)
        self.assertEqual(result["conv2d_no_bias_then_half_add"]["differing"], 0)
        self.assertEqual(result["gemm_round_then_bias"]["differing"], 0)
        self.assertEqual(result["gemm_bias_then_round"]["differing"], 2)
        self.assertEqual(result["between_orders"]["max_abs"], 2**-10)
        with self.assertRaisesRegex(ValueError, "rounding mismatch"):
            probe.analyze(early, early, no_bias, early, acc, bias, late, early)

    def test_bitwise_zero_and_invalid_comparisons(self):
        value = np.zeros(4, dtype="f2")
        self.assertEqual(probe.compare(value, -value)["differing"], 4)
        for invalid in (value.astype("f4"), value[:3], np.full_like(value, np.nan)):
            with self.assertRaises(ValueError):
                probe.compare(value, invalid)

    def test_original_trace_integrity(self):
        self.assertEqual(probe.verify(self.reference, self.forge), self.manifest["args"])
        with self.assertRaises(ValueError):
            probe.verify(self.reference, self.root)
        for path in (self.reference / "step12.bin", self.vae):
            original = path.read_bytes()
            path.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                probe.verify(self.reference, self.forge)
            path.write_bytes(original)

    def test_managed_worker_and_output_protection(self):
        out = self.root / "report"

        def fake_isolate(forge, folder, count, split, solver, *, worker_script, extra_args):
            self.assertEqual((forge, folder, count, split, solver),
                             (self.forge, out, 1, False, "dpmpp-2m"))
            self.assertEqual(Path(worker_script).resolve(), Path(probe.__file__).resolve())
            self.assertEqual(extra_args, [str(self.reference)])
            fake = dict(layers={"conv2": dict(conv2d_replay=dict(differing=0))})
            probe.write(folder / "results.json", fake)

        argv = [str(self.reference), "--forge", str(self.forge), "--out"]
        with patch.object(probe, "isolate", side_effect=fake_isolate) as isolated:
            probe.main([*argv, str(out)])
            for forbidden in (out, self.reference / "unexpected", self.forge / "unexpected"):
                with patch("sys.stderr"), self.assertRaises(SystemExit):
                    probe.main([*argv, str(forbidden)])
            isolated.assert_called_once()


if __name__ == "__main__":
    unittest.main()
