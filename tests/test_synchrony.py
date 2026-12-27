"""No supplied map from an ocular direction to a joint or its polarity."""
from unittest import TestCase

import torch

from memory.field import BeliefCore
from scripts.synchrony_probe import REST, expose, fixation, joint_trial
from world.room_link import DT


class SynchronyTests(TestCase):
    def test_no_direction_without_experience(self):
        for row in joint_trial(0, 0, 1, repeats=0):
            self.assertEqual(row["drive"], row["without_recoil"])
            self.assertEqual(row["isolated"], row["blocked"])

    def test_learned_force_reverses_with_the_wiring_on_both_axes(self):
        for axis in (0, 1):
            for wiring in (-1, 1):
                with self.subTest(axis=axis, wiring=wiring):
                    for row in joint_trial(0, axis, wiring):
                        self.assertLess(row["isolated"], row["blocked"])
                        self.assertLess(row["blocked"], row["inverted"])
                        self.assertLess(row["active"], row["control"])

    def test_spring_is_unloaded_at_rest_even_with_a_distant_target(self):
        bc = BeliefCore(512, k_bonds=16)
        body = fixation(bc, REST)
        body.rt.gaze.held = (.6, .5)
        expose(body)
        self.assertIsNone(bc._strain)
        self.assertIsNone(bc._recoil)
        self.assertIsNone(bc.MM)

    def test_strain_has_no_self_excitation_and_cannot_survive_an_absent_sensor(self):
        bc = BeliefCore(512, k_bonds=16)
        body = fixation(bc, (.6, .5))
        expose(body)
        self.assertGreater(float(bc._strain.norm()), 0.)
        self.assertIsNone(bc._recoil)
        self.assertIsNone(bc.MM)
        bc.live_to(2 * DT)
        self.assertIsNone(bc._strain)
        self.assertIsNone(bc._recoil)
        bc.wake_at(0.)
        expose(fixation(bc, (.4, .4)))
        self.assertIsNotNone(bc._strain)
        bc.wake_at(0.)
        self.assertIsNone(bc._strain)

    def test_reciprocal_read_cannot_deliver_more_power_than_available(self):
        bc = BeliefCore(512, k_bonds=16)
        mode = bc._motor_port("independent")[0]
        incident = mode.norm().square()
        for gain in (0., .01, 1., 1.e4):
            response = mode * gain
            power = bc._passive_current(response, incident).norm().square()
            self.assertTrue(torch.isfinite(power))
            self.assertLessEqual(float(power), min(float(response.norm().square()),
                                                   float(incident)/bc.n) * (1.+1.e-5))
        self.assertEqual(float(bc._passive_current(mode, incident*0).norm()), 0.)
