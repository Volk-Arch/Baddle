"""Anonymous receptors, real association and reciprocal motor learning."""
from unittest import TestCase

import numpy as np
import torch

from memory.core import GRAIN_S, TAU_S, THING
from memory.field import BeliefCore
from scripts.expectation_probe import branches
from scripts.mentor_gesture import FRAMES, contrast, validate_pair
from scripts.mentor_goals import contraction
from scripts.mentor_life import ExpectationTrace
from world.room_link import DT


class ExpectationTests(TestCase):
    def test_greeting_pair_requires_a_shared_prefix_and_reports_both_signs(self):
        a = np.zeros((FRAMES, 2, 8, 8, 3), np.uint8)
        b = a.copy()
        with self.assertRaises(ValueError):
            validate_pair(a, b)
        b[6:14, :, 3, 3, :] = 1
        onset = validate_pair(a, b)
        still = np.zeros((FRAMES, 2))
        wave = still.copy()
        wave[onset:onset+15] = [.2, -.4]
        report = contrast(still, wave, onset)
        self.assertEqual(report["before_rms"], 0.)
        np.testing.assert_allclose(report["lift_delta"], [.1, -.2])
        b[0] = 1
        with self.assertRaises(ValueError):
            validate_pair(a, b)

    def test_coherence_suppresses_rival_currents_but_cannot_supply_a_current(self):
        self.prepare()
        bc = self.bc
        a, b = self.z, 1j*self.z
        passive = bc._induced([a, b], 0.)
        self.assertFalse(bc._induced([a, -a], 0.).any())
        bc._pending = a.clone()
        self.assertFalse(bc._induced([0*a, 0*b], 0.).any())
        selected = bc._induced([a, b], 0.)
        torch.testing.assert_close(bc._induced([b, a], 0.), selected)
        torch.testing.assert_close((a.conj() @ selected).real, (a.conj() @ passive).real)
        self.assertLess(float((b.conj() @ selected).real), float((b.conj() @ passive).real))
        alone = bc._induced([b], 0.)
        bc.incident(a, 1., fresh=0.*a)
        torch.testing.assert_close(bc._induced([a, b], 0.), alone)
        bc._incident.clear()
        bc._absorbed = bc._pending.clone()
        torch.testing.assert_close(bc._induced([a, b], 0.), passive)

    def test_conflicting_patterns_retain_the_primed_sign_until_confirmation(self):
        left, right = branches(0)
        for record, sign in ((left, 1.), (right, -1.)):
            alone, short, long, met = record
            self.assertTrue(all(x*sign > 0 for x in (alone, short, long)))
            self.assertLess(met*sign, 0.)

    def test_distance_to_frozen_expectation_penalizes_overshoot(self):
        self.assertAlmostEqual(contraction(1., dict(shift=.5, motion_rms=.5)), .75)
        self.assertLess(contraction(1., dict(shift=.5, motion_rms=2.)), 0.)
        self.assertLess(contraction(1., dict(shift=3., approach=1.)), 0.)
        self.assertIsNone(contraction(1., dict(shift=0., approach=0.)))

    def prepare(self):
        self.bc = BeliefCore(n_units=512, k_bonds=16)
        self.keys = ["test"]
        rng = np.random.default_rng(914)
        image = rng.normal(size=17)
        self.picture = image / np.linalg.norm(image)
        self.phase = rng.uniform(0, 2*np.pi, self.bc.n)
        self.z = self.bc._z(self.phase)

    def eye(self, span):
        self.bc.retina(self.picture, self.bc.lived_to, self.bc.lived_to + span)

    def skin(self, span):
        bc = self.bc
        bc.feel("x", self.phase, bc.lived_to, bc.lived_to + span, np.sqrt(bc.n))

    def learn(self, sign):
        self.prepare()
        bc = self.bc
        self.eye(1.2)
        self.skin(1.2)
        bc.live_to(1.2)
        for _ in range(32):
            motor, predicted = bc.motor_echo(self.keys, [sign])
            bc.motor_return(motor, bc._lat.hop(self.z) - predicted, DT)
        bc.wake_at(0.)

    def test_retina_alone_recruits_the_learned_sign(self):
        for sign in (1., -1.):
            with self.subTest(sign=sign):
                self.learn(sign)
                bc = self.bc
                self.eye(.3)
                bc.live_to(.3)
                self.assertIsNone(bc.H_goal)
                self.assertGreater(float((bc.expectation().conj() @ self.z).real/bc.n), .01)
                # Same H, inputs, inertia and MM. Compare only this exposure.
                drive = bc.motor_flow(self.keys, DT)
                held = bc._motor_wave.clone()
                trace = ExpectationTrace().read(bc, self.keys, .3)
                torch.testing.assert_close(held, bc._motor_wave)
                self.assertGreater(sign*trace["delta"][0], 0.)
                bc._motor_wave = 0.
                bc._pending = bc._absorbed = None
                control = bc.motor_flow(self.keys, DT)
                self.assertAlmostEqual(drive[0]-control[0], trace["delta"][0], places=5)

    def test_unanswered_mode_persists_then_real_skin_or_sound_confirms_it(self):
        self.learn(1.)
        bc = self.bc
        for receiver in ("skin", "ear"):
            bc.wake_at(0.)
            self.eye(.3)
            bc.live_to(.3)
            pending = bc.expectation().clone()
            bc.live_to(.6)
            torch.testing.assert_close(bc.expectation(), pending * np.exp(-.3/TAU_S))
            self.assertGreater(float((self.z.conj() @ bc.expectation()).real/bc.n), .01)
            if receiver == "skin":
                self.skin(GRAIN_S)
            else:
                bc.incident(self.z, 1.)
            bc.live_to(.6+GRAIN_S)
            self.assertAlmostEqual(float((self.z.conj() @ bc.expectation()).real/bc.n), 0., places=5)

    def test_only_a_real_transition_can_charge_the_next_visit(self):
        self.prepare()
        bc = self.bc
        # No MA co-occurrence, only two successive sensory contacts.
        self.eye(GRAIN_S)
        bc.live_to(GRAIN_S)
        self.assertEqual(float(bc.expectation().norm()), 0.)
        self.skin(GRAIN_S)
        bc.live_to(2*GRAIN_S)
        self.assertEqual(float(bc.expectation().norm()), 0.)
        self.assertFalse(bc._MA_tot.any())
        bc.wake_at(0.)
        self.eye(GRAIN_S)
        bc.live_to(GRAIN_S)
        self.assertGreater(float((self.z.conj() @ bc.expectation()).real), 0.)
        bc.wake_at(0., slept=60)
        bc.input(THING, self.phase, 0., GRAIN_S, replay=True)
        bc.live_to(GRAIN_S)
        self.assertIsNone(bc.expectation())

    def test_a_static_contact_cannot_drive_an_inverse_movement_forever(self):
        self.learn(1.)
        bc = self.bc
        bc._turn([(self.z, 1.)], 1.)
        bc.expect_motion(self.z * 0)
        bc._turn([(self.z, 1.)], 1.)
        measurement = bc.settle_motion(None, DT)
        self.assertFalse(measurement.observed.any())
        self.assertFalse(bc.motor_current(None).any())
        self.assertEqual(bc.motor_flow(self.keys, DT), [0.])
