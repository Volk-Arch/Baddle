"""Signed optical retention with identical opening and delayed stimulation."""
from unittest import TestCase

import numpy as np

from scripts.interruption_probe import CASES, branches, experiment, stimulus, summarize


class InterruptionTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = experiment(seeds=1)

    def test_equal_power_and_shared_prefix(self):
        _, light = stimulus(0)
        np.testing.assert_allclose(light @ light.T, np.eye(3), atol=1e-12)
        for wiring in (1, -1):
            for side in (1, -1):
                triple = [r for r in self.study["trials"] if (r["wiring"], r["side"]) == (wiring, side)]
                self.assertEqual(tuple(t["case"] for t in triple), CASES)
                np.testing.assert_allclose([t["observed"] for t in triple], [1., 0., 1.], atol=1e-5)
                for t in triple[1:]:
                    self.assertAlmostEqual(t["predicted"], triple[0]["predicted"], places=5)
                    for k, value in t["trace"]["before"].items():
                        self.assertAlmostEqual(value, triple[0]["trace"]["before"][k], places=5)
                self.assertLess(triple[0]["error"], triple[1]["error"])
                self.assertLess(triple[0]["error"], triple[2]["error"])

    def test_direction_of_residual_reverses_with_wiring(self):
        # A positive signed contribution in both wirings requires opposite
        # raw output changes. The total output is deliberately assessed apart.
        for key in ("visual", "effect", "fresh_effect"):
            s = self.study["summary"]["delayed"][key]
            self.assertEqual(s["both_wirings_positive"], 2)
            self.assertEqual(s["interrupted_gt_complete"], 4)
            self.assertEqual(s["unrelated_gt_complete"], 4)
        for trial in self.study["trials"]:
            for step in trial["trace"].values():
                self.assertAlmostEqual(step["outlet"] - step["without"], step["effect"])
        delayed = [t["trace"]["delayed"] for t in self.study["trials"] if t["case"] == "interrupted"]
        score = self.study["summary"]["delayed"]
        self.assertAlmostEqual(score["effect"]["interrupted_rms"],
                               np.linalg.norm([x["effect"] for x in delayed]) / np.sqrt(len(delayed)))
        self.assertEqual(score["interrupted_sign_reversals"],
                         sum(x["outlet"] * x["without"] < 0 for x in delayed))

    def test_no_prior_or_learned_drive_without_training(self):
        cold = branches(0, 1, cycles=0, passive=True)
        for trial in cold:
            self.assertEqual(trial["predicted"], 0.)
            for step in trial["trace"].values():
                self.assertEqual(step["effect"], 0.)
                self.assertEqual(step["fresh_effect"], 0.)

    def test_no_motor_rewrite_needed_for_delayed_signal(self):
        control = summarize(branches(0, 1, passive=True))
        self.assertEqual(control["delayed"]["effect"]["interrupted_gt_complete"], 2)

    def test_pairs_do_not_depend_on_row_order_and_cannot_be_missing(self):
        rows = self.study["trials"]
        reordered = rows[::2]+rows[1::2]
        self.assertEqual(summarize(reordered), self.study["summary"])
        for damaged in (rows[1:], rows + rows[:1]):
            with self.assertRaises(ValueError):
                summarize(damaged)
