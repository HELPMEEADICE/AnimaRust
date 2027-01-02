"""CPU-only rejection and coverage checks for the ConvRot probe."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convrot_block as probe


class ConvRotTests(unittest.TestCase):
    def setUp(self):
        self.meta = dict(sm=[8, 9], profile="default", cfg_batches=[[1, 0]] * 12,
                         args=dict(dispatch=True, serial=False, width=512, height=512, steps=12,
                                   scheduler="normal", sampler="dpmpp-2m", lora=[]),
                         packed_parameters={"dit": {"TensorWiseINT8Layout": 640}},
                         shapes={f"block{i}": [] for i in range(40)})
        self.layers = {"dit.blocks.0." + key: dict(layout="TensorWiseINT8Layout", packed=["int8"])
                       for key, _, _ in probe.projections()}

    def test_projection_geometry(self):
        shapes = probe.block.specs(512, 512, 512, "bfloat16")
        rows = list(probe.projections())
        self.assertEqual(len(rows), 16)
        self.assertEqual(len(self.layers), 16)
        self.assertEqual(len({dst for _, _, dst in rows}), 16)
        for key, src, dst in rows:
            x, y = shapes[src][1], shapes[dst][1]
            self.assertEqual(x[:-1], y[:-1])
            self.assertEqual(x[0], 2)
            self.assertEqual(x[-1] % 256, 0)
            if key.startswith("adaln_modulation"):
                self.assertEqual(x[:-1], [2, 1])
        self.assertIn(("mlp.layer2", "mlp.activation", "mlp.layer2"), rows)
        probe.validate_header(self.meta, self.layers)

    def test_missing_or_unquantized_projection(self):
        self.layers["dit.blocks.0.mlp.layer2"]["packed"] = ["bfloat16"]
        with self.assertRaisesRegex(ValueError, "storage"):
            probe.validate_header(self.meta, self.layers)
        self.layers.pop("dit.blocks.0.mlp.layer2")
        with self.assertRaises(KeyError):
            probe.validate_header(self.meta, self.layers)

    def test_reject_other_trajectories(self):
        for fields in [dict(cfg_batches=[[0, 1]] * 12), dict(profile="fp16"),
                       dict(packed_parameters={"dit": {}}), dict(sm=[7, 5]),
                       dict(shapes={f"block{i}": [] for i in range(52)})]:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                probe.validate_header({**self.meta, **fields}, self.layers)

    def test_no_per_matrix_selection(self):
        def case(small, valid):
            return dict(mnk=[2 if small else 2048, 256, 2048],
                        checks={k: dict(differing=int(k != valid)) for k in ("wx", "xw", "scales")})
        rows = [case(True, "xw") for _ in range(6)] + [case(False, "wx") for _ in range(10)]
        self.assertEqual(probe.matching_orders(rows), dict(gemv=["xw"], gemm=["wx"]))
        rows[7] = case(False, "scales")
        self.assertEqual(probe.matching_orders(rows)["gemm"], [])
        with self.assertRaises(ValueError):
            probe.matching_orders(rows[:-1])

    def test_fixed_integer_products_are_bound_to_files(self):
        import numpy as np
        spec = next(probe.projections())
        files = {}
        row = dict(name=spec[0], src=spec[1], dst=spec[2], mnk=[2, 256, 2048], files=files,
                   checks={k: dict(elements=512, differing=0) for k in ("xw", "wx", "scales")})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, shape, kind in (("activation", [2, 2048], "int8"), ("scale", [2, 1], "float32"),
                                      ("accumulator", [2, 256], "int32")):
                path = root / (name + ".bin")
                path.write_bytes(np.zeros(shape, kind).tobytes())
                files[name] = dict(shape=shape, dtype="torch." + kind, bytes=path.stat().st_size,
                                   sha256=probe.sha256(path))
            probe.verify_case(root, row, spec)
            (root / "accumulator.bin").write_bytes(b"\x01" + bytes(2047))
            with self.assertRaisesRegex(ValueError, "accumulator metadata"):
                probe.verify_case(root, row, spec)


if __name__ == "__main__":
    unittest.main()
