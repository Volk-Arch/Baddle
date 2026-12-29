"""A one-axis motor with a periodic optical input. No renderer required."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from memory.zero import ZeroCore
from scripts.grating_return import run_benchmark


def angles_after_sleep(seed, wiring):
    """Only the polarity of the *training* copy changes. The actuator never flips."""
    base = ZeroCore(n=512, k=16, seed=seed)
    pole = base.motor_poles(["hand"])[0]
    grid = np.linspace(0., 2. * np.pi, 16, endpoint=False)
    for _ in range(20):
        for sign in (1, -1):
            base.sleep(0.)
            base.step(base.project(np.cos(grid)), 0.1)
            base.step(base.project(np.cos(grid + 0.25 * sign)), 0.1,
                      motor_copy=pole * (wiring * sign) if wiring else None)
    base.sleep(0.)
    ends = []
    for ref in (-0.4, 0.4):
        b = deepcopy(base)
        familiar = b.project(np.cos(grid + ref))
        for _ in range(40):
            b.step(familiar, 0.1)
        b.sleep(7200.)
        angle = 0.
        for _ in range(40):
            b.step(b.project(np.cos(grid + angle)), 0.1, learn=False, explore=False, windings=("hand",))
            angle = float(np.clip(angle + 0.15 * b.act(["hand"])[0], -1.2, 1.2))
        ends.append(angle)
    return np.array(ends)


class GratingAssayTests(TestCase):
    def test_opposite_familiar_angles_and_training_copy_from_common_start(self):
        target = np.array([-0.4, 0.4])
        absent = []
        for seed in range(4, 8):
            np.testing.assert_allclose(angles_after_sleep(seed, 1), target, atol=0.02)
            self.assertTrue(np.all(angles_after_sleep(seed, -1) * target < 0))
            absent.append(angles_after_sleep(seed, 0))
        self.assertGreater(np.mean(np.abs(np.asarray(absent) - target)), 0.1)

    def test_paired_checkpoints_and_legacy_control(self):
        with patch("scripts.grating_return.Head") as fixture:
            head = fixture.return_value.__enter__.return_value
            head.step.side_effect = lambda command: np.full(6, command)
            result = run_benchmark([4], 15, paired=True)
            plain = run_benchmark([4], 15)
        self.assertEqual(set(plain), {"intact", "open"})
        self.assertEqual(plain["open"], {"n": 2, "closer": 0, "mean_deg": 0.})
        self.assertEqual(set(result["at_seconds"]), {"1.5"})
        for key in ("intact", "explore", "no_adjoint"):
            self.assertEqual(result[key]["n"], 4)
            self.assertEqual(result["at_seconds"]["1.5"][key], result[key])
        # With the adjoint cut the two histories share the same spontaneous
        # motion. One target per polarity gets closer. A disabled motor gives 0.
        self.assertEqual(result["no_adjoint"]["closer"], 2)
