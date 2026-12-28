"""Causality, power and real sensory interventions at a learned winding."""
from copy import deepcopy
from unittest import TestCase

import torch

from memory.core import GRAIN_S
from memory.crystal import ScatteringPort
from memory.field import BeliefCore
from scripts.motor_resonance import PORTS, advance, branches, prepare, retention
from world.room import couple_drive


class MotorResonanceTests(TestCase):
    def test_confirmation_load_can_only_remove_work_in_its_own_mode(self):
        b = BeliefCore(512, k_bonds=16, seed=12)
        couple_drive(b, PORTS)
        p = b._motor_coupling.reference_power
        x, y = b._motor_port("independent")
        x = x / x.norm()
        transverse = y - x * (x.conj() @ y).real
        for level in (0., .01, 1., 10.):
            load = x * (level * p.sqrt())
            for sign in (-1., 1.):
                result = b._motor_shunt(sign*x + transverse, load, p)
                torch.testing.assert_close(result, sign*x/(1. + level**2) + transverse)
            torch.testing.assert_close(b._motor_shunt(1j*x, load, p), 1j*x)
            self.assertFalse(b._motor_shunt(x*0., load, p).any())

    def test_return_is_reciprocal_passive_and_phase_selective(self):
        b = BeliefCore(512, k_bonds=16, seed=42)
        couple_drive(b, PORTS)
        p = b._motor_coupling.reference_power
        x, y = b._motor_port("independent")
        x = x / x.norm()
        y = y - x * (x.conj() @ y)
        y = y / y.norm()
        b._motor_front = .6 * x + .3 * y
        zero = x * 0.

        def drive(incident, expected):
            total, loss = b._motor_resonance(incident, expected, p)
            self.assertGreater(float(loss), 0.)
            return total / (loss + total.norm().square()).sqrt()

        # Two passes. Doubling a faint expectation quadruples the
        # return. Even an intense mode cannot restore transverse work.
        for amplitude in (0., .001, .5, 1., 10., 10000.):
            q = x * (amplitude * p.sqrt())
            fraction = amplitude**2 / (1. + amplitude**2)
            returned = drive(zero, q)
            torch.testing.assert_close(returned, .6 * fraction * x)
            self.assertLessEqual(float(returned.norm()), float(b._motor_front.norm()))
            torch.testing.assert_close(drive(zero, -q), zero)
            torch.testing.assert_close(drive(zero, 1j*q), zero)
            for against in (0., .1, 1., 100.):
                self.assertLessEqual(float(drive(-against*x, q).norm()), 1.000001)
        b._motor_front = zero
        torch.testing.assert_close(drive(y, x), drive(y, zero))

    def test_scattering_both_parts_together_preserves_every_delay(self):
        b = BeliefCore(512, k_bonds=16, seed=31)
        x, y = b._motor_port("input")
        split = whole = None
        impulse = torch.stack((x, 1j*y))
        for i in range(2*b._lat.delays[-1]+1):
            port = ScatteringPort(b._lat, -torch.ones_like(x) if not i else y)
            waves = impulse if not i else torch.zeros_like(impulse)
            pair, split = port.step(waves, split, adjoint=True)
            total, whole = port.step(waves.sum(0), whole, adjoint=True)
            torch.testing.assert_close(pair.sum(0), total)
            if not i:
                self.assertFalse(pair.any())
            if i == 1:
                self.assertGreater(float(pair[1].norm()), 0.)

    def test_only_completed_grains_return_and_sleep_opens_the_loop(self):
        b, *_ = prepare(0, 1.)
        whole = deepcopy(b)
        front = b._motor_front.clone()
        before = b.motor_current(b.expectation())
        # lived_to counts completed grains. The apparatus keeps the
        # fractional time of the winding separately, as in RoomBody.
        start = b.lived_to
        for fraction in (.2, .4, .9):
            end = .6 + fraction*GRAIN_S
            with b.motor_interval(start, end):
                b.live_to(end)
            start = end
            torch.testing.assert_close(b._motor_front, front)
            torch.testing.assert_close(b.motor_current(b.expectation()), before)
        with b.motor_interval(start, .9):
            b.live_to(.9)
        advance(whole, .9)
        torch.testing.assert_close(b._motor_wave, whole._motor_wave)
        self.assertGreater(float((b._motor_front - front).norm()), 0.)
        b.wake_at(0., slept=7200.)
        self.assertIsNone(b._motor_front)
        self.assertIsNone(b._inward)
        self.assertIsNotNone(b.MM)
        # An unconfirmed copy alone cannot excite a motor mode.
        motor, prediction = b.motor_echo(PORTS, [.25])
        b.expect_motion(prediction)
        b.settle_motion(motor, GRAIN_S)
        self.assertGreater(float(b._motion_unmet.norm()), 0.)
        advance(b, .3)
        self.assertEqual(b.motor_flow(PORTS), [0.])

    def test_contact_releases_while_a_distinct_spring_can_reverse_the_same_wave(self):
        for sign in (-1., 1.):
            with self.subTest(sign=sign):
                readings = branches(0, sign)
                quiet, met, other, weak, medium, strong = (
                    readings[key]["closed"] for key in
                    ("quiet", "confirmed", "unrelated", "weak", "medium", "strong"))
                self.assertGreater(quiet["later"], readings["quiet"]["opened"]["later"])
                self.assertAlmostEqual(met["pending"], 0., places=5)
                self.assertGreater(other["pending"], 0.)
                self.assertLess(abs(met["later"]), other["later"])
                self.assertGreater(weak["during"], medium["during"])
                self.assertGreater(medium["during"], 0.)
                self.assertGreater(medium["during"], readings["medium"]["opened"]["during"])
                self.assertLess(strong["during"], 0.)
                self.assertGreater(strong["pending"], 0.)
                self.assertGreater(strong["later"], 0.)

    def test_learned_loop_outlives_the_flash_and_releases_on_late_contact(self):
        trial = retention(0, 1., contexts=3)
        held = trial["held"]
        self.assertGreater(held["pending"], 0.)
        self.assertGreater(held["pending"], trial["without_memory_return"]["pending"])
        self.assertGreater(held["command"], trial["without_memory_return"]["command"])
        self.assertGreater(trial["unrelated"]["pending"], abs(trial["confirmed"]["pending"]))
        self.assertGreater(trial["unrelated"]["command"], abs(trial["confirmed"]["command"]))
