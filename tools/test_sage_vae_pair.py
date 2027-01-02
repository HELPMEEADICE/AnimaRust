"""Offline tests for native decoder timing and independent output checks."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sage_vae_pair as pair


def sample():
    return dict(request=dict(width=832, height=1216), fixed_latent=True, cfg_batch=0,
                precision=dict(mode="auto", sage=True, dit_blocks=28, quantized=False,
                               fallback=None, resolution=[832, 1216], vae="BF16 FP32",
                               vae_attention="BF16 FP32"),
                seconds_including_traces=dict(text=0.0, denoise=0.0, decode=1.0))


class DecodeTests(unittest.TestCase):
    def test_counts(self):
        info = sample()
        self.assertEqual(pair.timings(info, 1, info["request"]), [1.0])
        info["fixed_decode_seconds"] = [1.0] + [0.12] * 13
        self.assertEqual(len(pair.timings(info, 14, info["request"])), 14)
        for values in ([1.0] * 13, [0.1] * 14, [1.0] * 13 + [float("nan")],
                       [1.0] * 13 + [True], [1.0] * 13 + [0.0]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                pair.timings(dict(info, fixed_decode_seconds=values), 14, info["request"])

    def test_wrong_route(self):
        info = sample()
        for key, value in (("sage", False), ("resolution", [1216, 832]), ("vae", "FP16 FP32"),
                           ("vae_attention", "FP32"), ("dit_blocks", 40), ("fallback", "default")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                pair.timings(dict(info, precision=dict(info["precision"], **{key: value})),
                             1, info["request"])
        with self.assertRaises(ValueError):
            pair.timings(dict(info, fixed_latent=False), 1, info["request"])

    def test_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rgb = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
            rgb.astype("<f4").tofile(root / "rgb.bin")
            (root / "vae.bin").write_bytes(bytes(72))
            hashes = {k: pair.bench.sha256(root / k) for k in ("rgb.bin", "vae.bin")}
            Image.fromarray(rgb).save(root / "result.png")
            pair.pixels(root, 3, 2, hashes)
            with self.assertRaises(ValueError):
                pair.pixels(root, 2, 3, hashes)
            Image.fromarray(rgb + 1).save(root / "result.png")
            with self.assertRaises(ValueError):
                pair.pixels(root, 3, 2, hashes)
            (root / "vae.bin").write_bytes(bytes(71))
            with self.assertRaisesRegex(ValueError, "vae.bin"):
                pair.pixels(root, 3, 2, hashes)


if __name__ == "__main__":
    unittest.main()
