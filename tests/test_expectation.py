"""Anonymous receptors, real association and reciprocal motor learning."""
from unittest import TestCase

import numpy as np
import torch

from memory.core import GRAIN_S, TAU_S, THING
from memory.field import BeliefCore
from scripts.mentor_goals import contraction
from scripts.mentor_life import ExpectationTrace
from world.room_link import DT


class ExpectationTests(TestCase):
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
