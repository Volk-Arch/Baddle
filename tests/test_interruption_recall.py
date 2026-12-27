"""Reinstatement after a silent reset of the measured activity."""
from unittest import TestCase

import numpy as np

from scripts.interruption_probe import branches as retained
from scripts.interruption_recall import HISTORIES, branches, summarize


class InterruptionRecallTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trials = branches(0, 1)

    def test_identical_pre_reset_history_as_retention_probe(self):
        prior = {(r["side"], r["case"]): r["trace"]["delayed"] for r in retained(0, 1)}
        self.assertEqual(len(self.trials), 2 * len(HISTORIES))
        for row in self.trials:
            if row["case"] != "absent":
                for key, value in prior[row["side"], row["case"]].items():
                    self.assertAlmostEqual(value, row["trace"]["held"][key], places=5)

    def test_no_motor_or_sensory_carry_and_same_cue_can_recall_both_signs(self):
        for row in self.trials:
            trace = row["trace"]
            self.assertFalse(any(trace["reset"].values()))
            self.assertGreater(trace["onset"]["visual"], 0.)
            self.assertGreater(trace["recall"]["visual"], 0.)
            for point in ("held", "onset", "recall"):
                r = trace[point]
                self.assertAlmostEqual(r["outlet"] - r["without"], r["effect"])

    def test_absent_untrained_has_no_directional_recall(self):
        for row in branches(0, -1, cycles=0):
            if row["case"] == "absent":
                for point in ("onset", "recall"):
                    self.assertAlmostEqual(row["trace"][point]["visual"], 0., places=6)
                    self.assertEqual(row["trace"][point]["effect"], 0.)

    def test_all_controls_required_and_pair_differences_use_the_same_contact(self):
        result = summarize(reversed(self.trials))
        for point in ("held", "onset", "recall"):
            for control in ("complete", "absent", "unrelated"):
                def values(case):
                    return np.array([t["trace"][point]["visual"] for t in self.trials if t["case"] == case])
                delta = values("interrupted") - values(control)
                visual = result[point]["visual"]
                self.assertEqual(visual["interrupted_gt"][control], int((delta > 0).sum()))
                self.assertAlmostEqual(visual["interrupted_minus"][control], float(delta.mean()))
        for bad in (self.trials[:-1], self.trials + self.trials[:1]):
            with self.assertRaises(ValueError):
                summarize(bad)
