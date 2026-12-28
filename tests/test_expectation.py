"""Anonymous receptors, real association and reciprocal motor learning."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import torch

from memory.core import GRAIN_S, TAU_REC_S, TAU_S, THING, WORD
from memory.field import BeliefCore
from memory.crystal import EAR, SKIN
from scripts.expectation_probe import branches
from scripts.mentor_gesture import FRAMES, contrast, validate_pair
from scripts.mentor_goals import components, contraction, prediction_summary, report
from scripts.mentor_life import ExpectationTrace
from world.room_link import DT


class ExpectationTests(TestCase):
    def test_prediction_improvements_and_total_error_can_disagree(self):
        pairs = [dict(observed=1., error=0.), dict(observed=1., error=.5),
                 dict(observed=0., error=2.)]
        result = prediction_summary(pairs)
        self.assertEqual(result["improved"], 2)
        self.assertAlmostEqual(result["relative_rmse"], np.sqrt(4.25/2))
        self.assertIsNone(prediction_summary(pairs[-1:])["relative_rmse"])
        self.assertIsNone(prediction_summary([]))

    def test_meters_include_the_last_grain_before_sleep_and_restart_at_zero(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"status.json").write_text(json.dumps(dict(frames=5, seconds=2.)))
            rows = []
            for i, value in enumerate([1., 2., None, .3, .5], start=1):
                goal = None if value is None else dict(rms=1., intent_rms=0., effect_rms=0.,
                                                        holding_loss=value, confirmed_energy=value/2)
                rows.append(json.dumps(dict(n=i, stats=dict(nights=int(i >= 3), goal=goal))))
            (folder/"timeline.jsonl").write_text("\n".join(rows))
            (folder/"sleep.json").write_text(json.dumps([dict(frame=3, energy=dict(
                holding_loss=2.8, confirmed_energy=1.2))]))
            blocks = report(folder)["waking_intervals"]
            self.assertEqual([(b["holding_loss"], b["confirmed_energy"]) for b in blocks],
                             [(2.8, 1.2), (.5, .25)])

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
        mixed = dict(shift=4., motion_rms=2.*np.sqrt(5.))
        np.testing.assert_allclose(components(2., mixed), (1., 2.))
        self.assertLess(contraction(2., mixed), 0.)
        self.assertIsNone(components(0., mixed))
        self.assertIsNone(components(2., dict(shift=4.)))

    def prepare(self):
        self.bc = BeliefCore(n_units=512, k_bonds=16)
        self.keys = ["test"]
        rng = np.random.default_rng(914)
        image = rng.normal(size=17)
        self.picture = image / np.linalg.norm(image)
        self.phase = rng.uniform(0, 2*np.pi, self.bc.n)
        self.z = self.bc._z(self.phase)
        self.touch = self.bc.medium.wire(self.z, SKIN)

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
            bc.motor_return(motor, bc._lat.hop(self.touch) - predicted, DT)
        bc.wake_at(0.)

    def test_retina_alone_recruits_the_learned_sign(self):
        for sign in (1., -1.):
            with self.subTest(sign=sign):
                self.learn(sign)
                bc = self.bc
                self.eye(.3)
                bc.live_to(.3)
                self.assertIsNone(bc.H_goal)
                self.assertGreater(float((bc.expectation().conj() @ self.touch).real/bc.n), .01)
                # Forecast first, then realise both futures from identical inertia.
                held = bc._motor_wave.clone()
                trace = ExpectationTrace().read(bc, self.keys, .3)
                torch.testing.assert_close(held, bc._motor_wave)
                self.assertGreater(sign*trace["delta"][0], 0.)
                drive = bc.motor_flow(self.keys, DT)
                bc._motor_wave = held
                bc._pending = bc._absorbed = None
                control = bc.motor_flow(self.keys, DT)
                self.assertAlmostEqual(drive[0]-control[0], trace["delta"][0], places=5)

    def test_passive_readout_includes_load_and_prior_momentum(self):
        self.learn(1.)
        bc = self.bc
        self.eye(.3)
        bc.live_to(.3)
        bc._motion_load = bc._poles(self.keys)[0] * bc.x_min
        start = bc._motion_load * .01j
        bc._motor_wave = start
        trace = ExpectationTrace().read(bc, self.keys, .3)
        torch.testing.assert_close(start, bc._motor_wave)
        drive = bc.motor_flow(self.keys, DT)
        bc._motor_wave = start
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
            # Equal raw phases at two different organs no longer describe
            # an identical direction. Only the presented mode can be met.
            measured = self.touch if receiver == "skin" else bc.medium.wire(self.z, EAR)
            self.assertGreater(float((measured.conj() @ bc.expectation()).real/bc.n), .01)
            if receiver == "skin":
                self.skin(GRAIN_S)
            else:
                bc.incident(self.z, 1.)
            bc.live_to(.6+GRAIN_S)
            self.assertAlmostEqual(float((measured.conj() @ bc.expectation()).real/bc.n), 0., places=5)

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
        self.assertGreater(float((self.touch.conj() @ bc.expectation()).real), 0.)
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

    def test_a_held_cue_does_not_relaunch_an_ordered_transition(self):
        self.prepare()
        bc = self.bc
        self.eye(GRAIN_S)
        bc.live_to(GRAIN_S)
        self.skin(GRAIN_S)
        bc.live_to(2*GRAIN_S)
        bc.wake_at(0.)
        self.eye(3*TAU_S)
        bc.live_to(GRAIN_S)
        start = bc.expectation().clone()
        self.assertGreater(float((self.touch.conj() @ start).real), 0.)
        bc.live_to(3*TAU_S)
        torch.testing.assert_close(bc.expectation(), start * np.exp(GRAIN_S/TAU_S - 3))
        bc.live_to(bc.lived_to + GRAIN_S)
        self.eye(GRAIN_S)
        bc.live_to(bc.lived_to + GRAIN_S)
        self.assertGreater(float(bc.expectation().norm()), float(start.norm()) / 2)

    def test_word_is_met_on_the_same_grain_but_cannot_confirm_itself(self):
        self.prepare()
        bc = self.bc
        target = 1j * self.z
        bc._bond_write_both(bc.MA[0], bc._MA_tot, self.z, target)
        for seen in (False, True):
            bc.wake_at(0.)
            bc.input(WORD, self.phase, 0., GRAIN_S, key="слово:x")
            if seen:
                bc.input(THING, self.phase + np.pi/2, 0., GRAIN_S, key="вещь:y")
            bc.live_to(GRAIN_S)
            before = float((target.conj() @ bc._pending).real / bc.n)
            after = float((target.conj() @ bc.expectation()).real / bc.n)
            self.assertGreater(before, 0.)
            self.assertAlmostEqual(after, 0. if seen else before, places=6)
            released = (bc._pending.norm().square() - bc.expectation().norm().square()) / bc.n
            self.assertAlmostEqual(float(bc.confirmed_energy), float(released), places=6)
            self.assertEqual(float(bc.holding_loss), 0.)

    def test_heat_is_paid_only_on_the_unmet_wave_and_cools_in_silence(self):
        self.prepare()
        bc = self.bc
        keep = np.exp(-GRAIN_S / TAU_S)
        for residual in (0., .5, 1.):
            bc.wake_at(0.)
            bc._pending = self.z.clone()
            bc._absorbed = (1. - residual) * self.z
            bc.live_to(GRAIN_S)
            energy = float(bc.expectation().abs().double().square().mean())
            heat = float(bc._heat)
            self.assertAlmostEqual(float(bc.holding_loss), heat, places=6)
            self.assertEqual(float(bc.confirmed_energy), 0.)
            self.assertAlmostEqual(heat, residual**2 * (1. - keep**2), places=6)
            self.assertAlmostEqual(energy + heat, residual**2, places=6)
            before = bc.expectation().clone()
            bc.motor_current(before)
            bc.orient(np.stack([self.phase]))
            self.assertEqual(heat, float(bc._heat))
            bc._expect(self.z)
            torch.testing.assert_close(bc.expectation() - before, self.z / np.sqrt(1. + heat))
            bc._absorbed = bc._pending.clone()
            bc.live_to(11*GRAIN_S)
            self.assertAlmostEqual(float(bc._heat), heat*np.exp(-10*GRAIN_S/TAU_REC_S), places=6)
        bc.wake_at(0., slept=60.)
        self.assertEqual(bc.holding_loss, 0.)
        self.assertEqual(bc.confirmed_energy, 0.)
        self.assertIsNone(bc._heat)
        self.assertIsNone(bc.expectation())

    def test_meeting_is_continuous_at_a_vanishing_second_contact(self):
        self.prepare()
        bc, x = self.bc, self.z
        y = x * (1+1j)/np.sqrt(2.)
        for level in (1., .1, .001, 1.e-6, 0.):
            modes = [x, level*y]
            observed = sum(modes)
            c = bc._resonance(x, modes, observed)
            self.assertLessEqual(float((x-c).norm()) / np.sqrt(bc.n), level + 1.e-6)
            torch.testing.assert_close(c, bc._resonance(x, [level*y, .2*x, .8*x], observed))
            torch.testing.assert_close(bc._resonance(observed, modes, observed), observed)
        # One contributor is orthogonal to the *sum* after interference.
        torch.testing.assert_close(bc._resonance(1j*x, [x, 1j*x-x], 1j*x), 1j*x)
        # Only the new mode in a superposition can relaunch a transition.
        torch.testing.assert_close(bc._resonance(1j*x, [x, 1j*x], x+1j*x), 1j*x)
