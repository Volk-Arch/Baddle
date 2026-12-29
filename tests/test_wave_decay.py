"""Checks on the transport and contact controls, independent of the pan joint."""
import math
from unittest import TestCase

import torch

from memory import core
from memory.field import BeliefCore
from scripts.wave_decay import CASES, lifetime, pulse


class WaveDecayTests(TestCase):
    def test_energy_in_closed_volume_and_at_the_absorbing_ports(self):
        audit = pulse(512, 16, 17, [1, 100], dtype=torch.complex128)
        row = audit["samples"][-1]
        self.assertAlmostEqual(row["closed"], 1., places=8)
        self.assertAlmostEqual(row["plastic"], 1., places=8)
        self.assertLess(row["overlap"], .9)
        self.assertGreater(row["escaped"], 0.)
        self.assertAlmostEqual(row["loaded"] + row["escaped"], 1., places=8)
        self.assertAlmostEqual(row["stock"], math.exp(-2*row["t"]/core.TAU_S), places=8)
        self.assertLess(audit["reversal_error"], 1.e-8)

    def test_a_change_of_loss_does_not_modify_the_drive_or_learning_clock(self):
        b = BeliefCore(512, k_bonds=16)
        x = b._motor_port("pulse")[0]
        original = core._KEEP
        before = b._induced([x], 0.)
        for name, settings in CASES.items():
            b.wake_at(0.)
            b._expect(x.clone())
            with self.subTest(name=name), lifetime(**settings):
                b.live_to(10*core.GRAIN_S)
                tau = settings.get("residual", core.TAU_S)
                amp = math.exp(-10*core.GRAIN_S/tau)
                self.assertAlmostEqual(float(b.expectation().norm()/x.norm()), amp, places=5)
                self.assertEqual(core._KEEP, original)
                torch.testing.assert_close(b._induced([x], 0.), before)

    def test_perfect_match_stays_silent_when_the_contact_is_released(self):
        b = BeliefCore(512, k_bonds=16)
        x = b._motor_port("pulse")[0]
        for name in ("still", "travel", "released", "moving"):
            b.wake_at(0.)
            b._pending, b._absorbed = x.clone(), x.clone()
            with self.subTest(name=name), lifetime(**CASES[name]):
                b.live_to(10*core.GRAIN_S)
                torch.testing.assert_close(b.expectation(), 0.*x, atol=2e-6, rtol=0.)
                keep = core._KEEP**10 if CASES[name].get("release") else 1.
                torch.testing.assert_close(b._absorbed, keep*x)

    def test_steady_induction_cannot_charge_an_already_held_copy_twice(self):
        b = BeliefCore(512, k_bonds=16)
        x = b._motor_port("pulse")[0]
        b._pending = x.clone()
        with lifetime(**CASES["single"]):
            for _ in range(50):
                b._dissipate()
                b._expect((1.-core._KEEP)*x)
            torch.testing.assert_close(b.expectation(), x)

    def test_a_frozen_absorber_can_hide_a_second_independent_contact(self):
        b = BeliefCore(512, k_bonds=16)
        x = b._motor_port("pulse")[0]
        for name, unpaid in (("single", 1.), ("contact", 0.)):
            b.wake_at(0.)
            with self.subTest(name=name), lifetime(**CASES[name]):
                b._anticipate([x], x, 0.*x, x)
                torch.testing.assert_close(b.expectation(), 0.*x)
                b.live_to(2*core.GRAIN_S)
                torch.testing.assert_close(b.expectation(), 0.*x)
                b._anticipate([x], x, 0.*x, x)
                torch.testing.assert_close(b.expectation(), unpaid*x)
