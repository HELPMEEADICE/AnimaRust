"""Offline tests for SageAttention capture, with no GPU or model imports."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forge_precision
import probe_sage as sage


class SageProbe(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.info = dict(sm=(8, 9), attention={"dit": "attention_sage"})

    def test_isolation_flags(self):
        args = ["forge_precision.py", "--forge", str(self.root / "fake/forge"),
                "--out", str(self.root / "unused"), "--sage"]
        with patch.object(sys, "argv", args), patch.object(forge_precision, "isolate") as run:
            forge_precision.main()
            self.assertIn("--sage", run.call_args.kwargs["extra_args"])
        self.assertFalse((self.root / "unused").exists())

    def test_wrong_device_and_partial_trace(self):
        with patch.dict(self.info, sm=(8, 6)), self.assertRaisesRegex(ValueError, "SM89"):
            sage.SageCapture(self.root, self.info)
        capture = sage.SageCapture(self.root, self.info)
        with self.assertRaises(FileExistsError):
            sage.SageCapture(self.root, self.info)
        with self.assertRaisesRegex(ValueError, "Missing"):
            capture.finish()

    def test_restore_on_exception(self):
        capture = sage.SageCapture(self.root, self.info)

        def original(*args, **kwargs):
            raise RuntimeError("simulated fallback")

        attention = SimpleNamespace(sageattn=original)
        with (self.assertRaisesRegex(RuntimeError, "fallback"),
              capture.hook(attention, lambda: ("dit.blocks.0.self_attn", [1, 0]))):
            attention.sageattn(None, None, None)
        self.assertIs(attention.sageattn, original)
        self.assertIsNone(capture.active)

    def test_padded_shapes(self):
        specs = sage.specs(2, 129, 65)
        self.assertEqual(specs["q_scale"], ("float32", [2, 16, 64]))
        self.assertEqual(specs["k_scale"], ("float32", [2, 16, 8]))
        self.assertEqual(specs["v_fp8"], ("float8_e4m3fn", [2, 16, 128, 128]))
        self.assertEqual(specs["out"], ("bfloat16", [2, 16, 129, 128]))

    def test_raw_bits_stride_and_hash(self):
        raw = torch.tensor([[0x80, 0x40, 0x01], [0x02, 0xbc, 0x7e]], dtype=torch.uint8)
        data = raw.view(torch.float8_e4m3fn).T
        spec = ("float8_e4m3fn", [3, 2])
        info = sage.save_tensor(self.root, "v", data, spec)
        self.assertEqual(info["source_stride"], [1, 3])
        self.assertEqual(sage.load_tensor(self.root, "v", info, spec).tobytes(), raw.T.numpy().tobytes())
        with self.assertRaises(FileExistsError):
            sage.save_tensor(self.root, "v", data, spec)
        (self.root / "v.bin").write_bytes(bytes(6))
        with self.assertRaisesRegex(ValueError, "hash"):
            sage.load_tensor(self.root, "v", info, spec)

    def test_bf16_round_to_even_and_signed_zero(self):
        x = np.array([0x3f808000, 0x3f818000, 0x80000000], dtype="<u4").view("<f4")
        expected = np.array([0x3f800000, 0x3f820000, 0x80000000], dtype="<u4").view("<f4")
        sage.require_exact("bf16", sage.bf16(x), expected)
        with self.assertRaisesRegex(ValueError, "bytes"):
            sage.require_exact("signed zero", sage.bf16(x), np.abs(expected))


if __name__ == "__main__":
    unittest.main()
