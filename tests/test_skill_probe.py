"""Instrument controls. All synthetic feedback belongs to the probe only."""
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts import skill_probe as probe


class SkillProbeTests(TestCase):
    def test_seeded_arms_have_the_same_reference_and_interference_schedule(self):
        result = probe.probe(seed=42, interval_s=60, n_units=512, k_bonds=16)
        json.dumps(result, allow_nan=False)
        rest, active, control = (result[k] for k in ("rest", "interference", "unpaired"))
        for arm in (rest, active, control):
            np.testing.assert_array_equal(arm["before"], np.zeros(len(probe.PORTS)))
            self.assertEqual(arm["wake"]["no_input"], 0.)
            self.assertLess(arm["reload_max_error"], .001)
        np.testing.assert_allclose(rest["immediate"]["vector"], active["immediate"]["vector"])
        self.assertGreater(active["immediate"]["amplitude"], active["immediate"]["unseen_rms"])
        self.assertAlmostEqual(active["immediate"]["projection"], 1.)
        self.assertAlmostEqual(active["immediate"]["cosine"], 1.)
        for minute in (5, 30, 120):
            key = f"{minute}m"
            self.assertEqual(rest[key]["unrelated_updates"], 0)
            self.assertEqual(active[key]["unrelated_updates"], minute)
            self.assertEqual(control[key]["unrelated_updates"], minute)
        first = np.subtract(active["immediate"]["vector"], control["immediate"]["vector"])
        late = np.subtract(active["120m"]["vector"], control["120m"]["vector"])
        self.assertAlmostEqual(result["paired_difference"]["120m"], late @ first / (first @ first))
        # After 120 unrelated writes, sleep transfer and binary quantization,
        # the paired effect must remain closer to its first value than to zero.
        loaded = np.subtract(active["reload"]["vector"], control["reload"]["vector"])
        self.assertLess(np.linalg.norm(loaded - first), np.linalg.norm(loaded))

    def test_signals_apply_immediately_then_hold(self):
        state = dict(ticks=60)
        cmd = dict.fromkeys(probe.PORTS, .25)
        with patch.object(probe, "Room") as constructor:
            drive = constructor.return_value.__enter__.return_value.drive
            drive.side_effect = [
                SimpleNamespace(state=dict(ticks=t, hand=[0., 0., 0.]), senses=SimpleNamespace(body=dict(touch=.1)))
                for t in (66, 72)
            ]
            trace = probe._drive(state, cmd, 2)
            constructor.assert_called_once_with(resume=state, dual=False)
            self.assertEqual([c.args[0] for c in drive.call_args_list], [cmd, None])
            np.testing.assert_allclose(trace[:, 0], .1)

    def test_second_hand_trace_keeps_separate_contacts_and_positions(self):
        state = dict(ticks=60, arms=2)
        with patch.object(probe, "Room") as constructor:
            drive = constructor.return_value.__enter__.return_value.drive
            drive.return_value = SimpleNamespace(
                state=dict(ticks=66, hand=[1., 0., 0.], left_hand=[-1., 0., 0.]),
                senses=SimpleNamespace(body=dict(touch=.1, left_touch=.7)))
            trace = probe._drive(state, None, 1)
            constructor.assert_called_once_with(resume=state, dual=True)
            np.testing.assert_allclose(trace[0], [.1, 1., 0., 0., .7, -1., 0., 0.])
