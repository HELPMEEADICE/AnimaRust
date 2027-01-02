"""CPU checks for the alternating-prompt benchmark."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sage_text_switch as audit


def record(index=0):
    return dict(sage_memory=False, index=index, hits=2 * (index % 2), seed=1234 + index // 2, prompt_index=index // 2 % 2,
                cfg_batch=2, memory="High", init_s=0.3, **dict.fromkeys(audit.TIMES, 1),
                precision=dict(mode="auto", sage=True, accelerated_bf16=True, dit="bf16",
                               source_text_weights=True, text="fp32-dense", residual="bf16",
                               sampler="fp32", quantized=False, resolution=[512, 512],
                               condition_rows=512, fallback=None, dit_blocks=28,
                               attention="SageAttention SM89 INT8 E4M3FN", gemm="cuBLASLt BF16 FP32",
                               vae="BF16 FP32", vae_attention="BF16 FP32"))


class SwitchTests(unittest.TestCase):
    def test_pairs(self):
        for index in range(28):
            row = record(index)
            base = audit.validate(row, "baseline", index)
            row["precision"]["text_weight_cache"] = audit.COMPACT
            with self.assertRaises(ValueError):
                audit.validate(row, "candidate", index)
            row["sage_memory"] = True
            self.assertEqual(audit.validate(row, "candidate", index), base)
            self.assertIn("text_weight_cache", row["precision"])

    def test_unmatched_policy(self):
        row = record()
        with self.assertRaises(ValueError):
            audit.validate(row, "candidate", 0)
        row["precision"]["text_weight_cache"] = audit.COMPACT
        with self.assertRaises(ValueError):
            audit.validate(row, "baseline", 0)

    def test_failed_conditions(self):
        for field, value in [("seed", 1234), ("hits", 2), ("prompt_index", 0), ("memory", "Normal"),
                             ("text_s", float("nan")), ("live", 4), ("request_rgb_s", 0)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.validate(dict(record(2), **{field:value}), "baseline", 2)


if __name__ == "__main__":
    unittest.main()
