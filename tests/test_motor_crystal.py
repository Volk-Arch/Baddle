"""Local motor bonds, elapsed-time transfer and falsifiable loop controls."""
from unittest import TestCase

import numpy as np
import torch

from house.laws import MOMENT_S
from memory.core import LADDER
from memory.field import BeliefCore


class MotorCrystalTests(TestCase):
    ports = ["a", "b", "c"]

    def setUp(self):
        self.bc = BeliefCore(n_units=512, k_bonds=16)
        self.cue = self.bc._z(np.random.default_rng(7).uniform(0, 2*np.pi, self.bc.n))

    def test_v18_plane_keeps_its_readout_and_rejects_bad_shapes(self):
        bc = self.bc
        plane = bc._bond_write(None, self.cue, bc._motor_port("a")[0])
        old = bc.to_dict()
        old["crystal_MM"] = plane.cpu().numpy()
        restored = BeliefCore.from_dict(old)
        self.assertEqual(restored.MM.shape, (LADDER, bc.n, bc._lat.k))
        self.assertFalse(restored.MM[1:].any())
        torch.testing.assert_close(restored._MM_tot, plane)
        self.assertGreater(restored.motor_read(self.ports, self.cue)["a"], .9)
        for bad in (np.zeros((1, bc.n, bc._lat.k), complex), old["crystal_MM"].real,
                    old["crystal_MM"] * np.nan):
            with self.assertRaisesRegex(ValueError, "crystal_MM"):
                BeliefCore.from_dict(dict(old, crystal_MM=bad))

    def test_unpaired_feedback_does_not_erase_or_write(self):
        bc = self.bc
        bc.motor_step(self.ports, self.cue)
        bc.motor_step(self.ports, reward=.8)
        before = bc.MM.clone()
        for _ in range(120):
            bc.motor_step(self.ports, reward=-1)
        self.assertTrue(bc.MM.equal(before))
        bc._age(120)
        self.assertGreater(float(bc.MM[1:].norm()), 0.)
        self.assertLess(float(bc.MM[0].norm()), float(before[0].norm()))
        torch.testing.assert_close(bc._MM_tot, bc._water(bc.MM))

    def test_integrated_stroke_respects_order_and_sampling_density(self):
        bc = self.bc
        motion = np.array([[1., 0., 0.], [-1., 0., 0.]])
        a = bc.motor_stroke(motion, .05)
        b = bc.motor_stroke(np.repeat(motion, 4, axis=0), .0125)
        np.testing.assert_allclose(a, b, atol=1e-10)
        np.testing.assert_allclose(a, -bc.motor_stroke(motion[::-1], .05), atol=1e-10)
        self.assertGreater(abs(a[0].imag), 0)

    def test_one_memory_predicts_and_drives_and_a_missing_effect_unteaches(self):
        bc = self.bc
        observed = bc._lat.hop(self.cue)
        stroke = [1., 0., 0.]
        for _ in range(32):
            m, prediction = bc.motor_echo(self.ports, stroke)
            bc.motor_return(m, observed - prediction, MOMENT_S)
        _, expected = bc.motor_echo(self.ports, stroke)
        self.assertLess(float((expected - observed).norm()), .2 * float(observed.norm()))
        # Same bonds in the other direction. Hold the endogenous field constant.
        bc.H.copy_(self.cue)
        learned = bc.motor_flow(self.ports, MOMENT_S)
        bc._motor_wave = 0.
        material, total = bc.MM, bc._MM_tot
        bc.MM = bc._MM_tot = None
        control = bc.motor_flow(self.ports, MOMENT_S)
        self.assertGreater(learned[0], control[0])
        bc.MM, bc._MM_tot = material, total
        for _ in range(32):
            m, prediction = bc.motor_echo(self.ports, stroke)
            bc.motor_return(m, -prediction, MOMENT_S)
        _, blocked = bc.motor_echo(self.ports, stroke)
        self.assertLess(float(blocked.norm()), .2 * float(expected.norm()))

    def test_motor_wave_is_continuous_in_time_and_sleep_releases_it(self):
        bc = self.bc
        bc.H.copy_(self.cue)
        whole = bc.motor_flow(self.ports, MOMENT_S)
        bc._motor_wave = 0.
        for _ in range(8):
            part = bc.motor_flow(self.ports, MOMENT_S / 8)
        np.testing.assert_allclose(whole, part, atol=1e-6)
        bc.wake_at(0, slept=60)
        self.assertEqual(bc.motor_flow(self.ports, .1), [0.] * len(self.ports))

    def test_learned_motion_can_bias_the_eye_but_cannot_see_its_own_prediction(self):
        bc = self.bc
        cues = np.stack([self.cue.angle().cpu().numpy(),
                         np.random.default_rng(13).uniform(0, 2*np.pi, bc.n)])
        stroke = [1., 0., 0.]
        m, prior = bc.motor_echo(self.ports, stroke)
        bc.expect_motion(prior)
        self.assertFalse(bc.orienting())
        bc.motor_return(m, bc._lat.hop(self.cue) - prior, MOMENT_S)
        expected = bc.motor_echo(self.ports, stroke)[1]
        self.assertFalse(bc.orienting())  # diagnostic reading has no effect
        bc.expect_motion(expected)
        self.assertGreater(*bc.orient(cues))
        bc.live_to(.3)
        self.assertIsNone(bc._absorbed)
        self.assertFalse(bc.sensory_front().any())
        self.assertGreater(*bc.orient(cues))
