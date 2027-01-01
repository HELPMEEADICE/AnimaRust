"""CPU-only checks for Forge shift capture and the independent schedule verifier."""

from contextlib import redirect_stderr
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_forge_precision import predictor_details, verify_schedule
import forge_precision


# From the original Forge 12-step Normal trace in anima-sampler/src/solver.rs.
NORMAL_3 = np.array([
    0x3f800000, 0x3f77c4ad, 0x3f6e67ac, 0x3f63a8d9, 0x3f5733a4, 0x3f48962c,
    0x3f373360, 0x3f222c6f, 0x3f083a44, 0x3eced0f5, 0x3e724452, 0x3c124925, 0,
], dtype="<u4").view("<f4").tolist()


def capture(shift=3., scheduler="normal", levels=NORMAL_3, serial=False):
    n = len(levels) - 1
    t = torch.arange(1, 1001, device="cpu", dtype=torch.float32) / 1000
    predictor = predictor_details(shift, 1., shift * t / (1 + (shift - 1) * t))
    return dict(args=dict(steps=n, scheduler=scheduler, shift=shift), predictor=predictor,
                sigmas=list(levels), cfg_batches=[[0], [1]] * n if serial else [[1, 0]] * n,
                timesteps=[[s] for s in levels[:-1] for _ in range(2)] if serial
                else [[s, s] for s in levels[:-1]])


class ForgeShift(unittest.TestCase):
    def test_shifted_schedulers(self):
        for serial in (True, False):
            verify_schedule(capture(serial=serial), 3.)
            verify_schedule(capture(3., "simple", [1., .75, 0.], serial))
            verify_schedule(capture(.5, "uniform", [1., float(np.float32(1 / 3)), 0.], serial))
        # sigma(1) can itself round away from 1 for fractional shifts.
        verify_schedule(capture(.2, "simple", [1.0000001192092896, 0.]))

    def test_legacy_unit_shift(self):
        meta = capture(1., "simple", [1., .5, 0.])
        del meta["predictor"]
        verify_schedule(meta)
        with self.assertRaisesRegex(ValueError, "requested shift"):
            verify_schedule(meta, 3.)

    def test_invalid_shift(self):
        for shift in (False, True, 0., -3., float("nan"), float("inf"), "3.0"):
            meta = capture()
            meta["args"]["shift"] = shift
            with self.subTest(shift=shift), self.assertRaisesRegex(ValueError, "finite shift"):
                verify_schedule(meta)

    def test_predictor_required_and_exact(self):
        meta = capture()
        self.assertEqual(meta["predictor"]["training_sigmas_sha256"],
                         "984b0c33fdd3723ddf78dad39fc939955a944a789f8e2029d4ca278e67375c85")
        for key, value in (("shift", 1.), ("multiplier", 1000.), ("sigma_min", .001),
                           ("sigma_max", .999), ("training_sigmas_sha256", "0" * 64)):
            with (self.subTest(key=key), patch.dict(meta["predictor"], {key: value}),
                  self.assertRaisesRegex(ValueError, "predictor")):
                verify_schedule(meta)
        del meta["predictor"]
        with self.assertRaisesRegex(ValueError, "predictor"):
            verify_schedule(meta)

    def test_grid_and_both_branches_are_exact(self):
        levels = NORMAL_3.copy()
        levels[-2] = float(np.nextafter(np.float32(levels[-2]), np.float32(1.)))
        with self.assertRaisesRegex(ValueError, "grid"):
            verify_schedule(capture(levels=levels))
        for branch in (0, 1):
            meta = capture()
            meta["timesteps"][3][branch] = 1.
            with self.assertRaisesRegex(ValueError, "timesteps"):
                verify_schedule(meta)
        meta = capture(serial=True)
        meta["cfg_batches"][-1] = [0]
        with self.assertRaisesRegex(ValueError, "timesteps"):
            verify_schedule(meta)

    def test_worker_cli(self):
        args = ["forge_precision.py", "--forge", "fake/install", "--out", "unused/trace"]
        for extra, expected in (([], "1.0"), (["--shift", "3"], "3.0")):
            with patch.object(sys, "argv", args + extra), patch.object(forge_precision, "isolate") as run:
                forge_precision.main()
                flags = run.call_args.kwargs["extra_args"]
                self.assertEqual(flags[flags.index("--shift") + 1], expected)
        for value in ("0", "-1", "nan", "inf"):
            with (patch.object(sys, "argv", args + ["--shift", value]),
                  patch.object(forge_precision, "isolate") as run, redirect_stderr(io.StringIO()),
                  self.assertRaises(SystemExit)):
                forge_precision.main()
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
