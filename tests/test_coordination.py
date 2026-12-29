from unittest import TestCase

import numpy as np

from scripts.coordination import run, score, strip


class CoordinationTests(TestCase):
    def test_strip_encodes_total_gaze_and_relative_hand_at_constant_power(self):
        centered = strip(.25, .15, .4)
        np.testing.assert_allclose(centered, strip(.15, .25, .4))
        shifted = strip(.25, .15, 0.)
        self.assertAlmostEqual(np.linalg.norm(centered), 1.)
        self.assertAlmostEqual(np.linalg.norm(shifted), 1.)
        self.assertFalse(np.allclose(centered, shifted))

    def test_common_motion_or_head_alone_cannot_pass_as_coordination(self):
        rows = [(.4, .4, (0., .2, .2)), (.4, .4, (.2, .2, 0.)), (.4, .4, (.5, .5, .2))]
        totals = score(rows)
        self.assertEqual(totals["gaze_hand_closer"], 1)
        self.assertEqual(totals["all_three"], 0)

    def test_opposite_targets_reject_simple_joint_mirroring(self):
        totals = score([(.4, -.4, (.2, .2, .4)), (-.4, .4, (-.2, -.2, .4))])
        self.assertEqual(totals["gaze_toward"], 2)
        self.assertEqual(totals["hand_toward"], 1)
        self.assertEqual(totals["all_three"], 1)

    def test_single_joint_copy_reversal_and_matching_rewire(self):
        trials = run(range(4, 6), learn=False)
        for suffix in ("", "_explore"):
            self.assertEqual(trials["opposite" + suffix]["n"], 4)
            reversed_hand = trials["reversed" + suffix]
            for wire in ("intact", "rewired"):
                normal = trials[wire + suffix]
                self.assertEqual(normal["n"], 4)
                self.assertGreater(normal["all_three"], reversed_hand["all_three"])
                self.assertLess(normal["hand_error_rad"], reversed_hand["hand_error_rad"])
