"""CPU-only tests for the first-step DiT block capture validator."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_block_inputs as check


def fixture(dtype="bfloat16"):
    specs = check.specs(16, 32, 3, dtype)
    x = {key: np.zeros(shape, "<f4") for key, (_, shape) in specs.items()}
    for name in check.STAGES:
        x[name + ".scale_plus_one"].fill(1)
    return specs, x


class BlockTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_geometry_and_precision(self):
        specs = check.specs(832, 1216, 781, "bfloat16")
        self.assertEqual(len(specs), 81)
        self.assertEqual(specs["self_attn.q"], ("bfloat16", [2, 52*76, 16, 128]))
        self.assertEqual(specs["cross_attn.k"], ("bfloat16", [2, 1, 781, 16, 128]))
        self.assertEqual(specs["mlp.activation"], ("bfloat16", [2, 1, 52, 76, 8192]))
        self.assertEqual(specs["rope_emb"], ("float32", [1, 52*76, 1, 64, 2, 2]))
        self.assertEqual(len(check.legacy_map()), 52)
        half = check.specs(512, 512, 512, "float16")
        for name in ("self_attn.residual", "cross_attn.norm", "mlp.ada", "block0"):
            self.assertEqual(half[name][0], "float32")
        self.assertEqual(half["mlp.layer1.in"][0], "float16")
        with self.assertRaises(ValueError):
            check.specs(520, 512, 512, "bfloat16")

    def test_block_data_integrity(self):
        path = self.root / "example.bin"
        spec = "bfloat16", [2, 1]
        data = bytes.fromhex("803f 0040")
        path.write_bytes(data)
        info = dict(dtype=spec[0], shape=spec[1], source_stride=[1, 1], bytes=4,
                    sha256=hashlib.sha256(data).hexdigest())
        value = check.load(self.root, "example", info, spec)
        self.assertEqual(value.tolist(), [[1.0], [2.0]])
        for key, bad in (("dtype", "float16"), ("shape", [1, 2]), ("source_stride", [2, 1]),
                         ("sha256", "0"*64), ("bytes", 4.0)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check.load(self.root, "example", {**info, key: bad}, spec)
        path.write_bytes(data + b"x")
        with self.assertRaisesRegex(ValueError, "length"):
            check.load(self.root, "example", info, spec)

    def test_non_finite_rehashed(self):
        for dtype, bits in (("bfloat16", "807f"), ("float16", "007c"), ("float32", "0000c07f")):
            raw = bytes.fromhex(bits)
            (self.root / "bad.bin").write_bytes(raw)
            info = dict(dtype=dtype, shape=[1], source_stride=[1], bytes=len(raw),
                        sha256=hashlib.sha256(raw).hexdigest())
            with self.subTest(dtype=dtype), self.assertRaisesRegex(ValueError, "non-finite"):
                check.load(self.root, "bad", info, (dtype, [1]))

    def test_json_rejects_duplicate_tensor(self):
        path = self.root / "manifest.json"
        path.write_text('{"tensors":{"latent": {}, "latent": {}}}', encoding="utf8")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            check.read(path)

    def test_manifest_and_branch_order(self):
        info = dict(manifest="diag/block/manifest.json", sha256="expected")
        meta = dict(block_inputs=info, args=dict(profile="default", serial=False),
                    profile="default", cfg_batches=[[1, 0]], attention={"dit": "attention_sage"})
        block = dict(step=1, cfg=[1, 0], profile="default", attention="attention_sage",
                     storage="little-endian contiguous, original dtype")
        for key, value in (("step", 2), ("cfg", [0, 1]), ("cfg", [True, False]),
                           ("profile", "fp16"), ("attention", "attention_pytorch")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "header"):
                check.header(meta, {**block, key: value}, "expected", {})
        with self.assertRaisesRegex(ValueError, "reference"):
            check.header(meta, block, "wrong", {})
        for cfg in ([0], [0, 0], [1, False]):
            with self.assertRaisesRegex(ValueError, "CFG branches"):
                check.header(dict(meta, cfg_batches=[cfg]), block, "expected", {})

    def test_residual_and_projection_links(self):
        for dtype in ("bfloat16", "float16"):
            expected, x = fixture(dtype)
            check.verify_links(x, expected)
            for key in ("self_attn.q_proj.in", "cross_attn.residual", "mlp.gate",
                        "self_attn.ada", "mlp.after_gate", "cross_attn.v", "block0"):
                x[key].flat[0] = 1
                with self.subTest(dtype=dtype, key=key), self.assertRaisesRegex(ValueError, key):
                    check.verify_links(x, expected)
                x[key].flat[0] = 0

    def test_optional_sage_must_be_complete(self):
        self.assertEqual(check.verify_sage(self.root, {}, {}, False), 0)
        with self.assertRaisesRegex(ValueError, "Missing"):
            check.verify_sage(self.root, {}, {}, True)
        with self.assertRaisesRegex(ValueError, "Missing"):
            check.verify_sage(self.root, {"sage": {}}, {}, False)

    def test_swapped_predictions(self):
        expected, x = fixture()
        diag = self.root / "diag"
        diag.mkdir()
        index = dict(shapes={}, dtypes={})
        layers = {}
        for old, key in check.legacy_map().items():
            val = x[key][1:]
            val.tofile(diag / (old + ".bin"))
            index["shapes"][old] = list(val.shape)
            dt, shape = expected[key]
            index["dtypes"][old] = "torch." + dt
            if old.endswith(".in"):
                layers.setdefault(old[:-3], {})["inputs"] = [[dt, *shape]]
            else:
                layers.setdefault(old, {})["outputs"] = [dt, *shape]
        (diag / "tensors.json").write_text(json.dumps(index), encoding="utf8")
        meta = dict(cfg_batches=[[1, 0]], timesteps=[[0., 0.]], sigmas=[1.], shapes={})
        x["dit.out"][0].fill(-1)
        x["dit.out"][1].fill(1)
        for key, val in (("noise", x["latent"][:1]), ("rope", x["self_attn.q"][1:]),
                         ("attn", x["self_attn.out"][1:]), ("block0", x["block0"][1:]),
                         ("neg_cond", x["context"][0]), ("cond", x["context"][1]),
                         ("pred", x["dit.out"][1:]), ("neg_pred", x["dit.out"][:1])):
            val.tofile(self.root / (key + ".bin"))
            meta["shapes"][key] = list(val.shape)
        self.assertEqual(check.verify_legacy(self.root, meta, layers, x, expected), 52)
        meta["cfg_batches"] = [[0, 1]]
        with self.assertRaisesRegex(ValueError, "pred"):
            check.verify_legacy(self.root, meta, layers, x, expected)


if __name__ == "__main__":
    unittest.main()
