"""Invariants of the expectation, physical winding and measured return."""
from unittest import TestCase

import torch

from memory.core import GRAIN_S
from memory.field import BeliefCore
from world.room import couple_drive


class ExpectationDriveTests(TestCase):
    def setUp(self):
        self.b = BeliefCore(512, seed=31, k_bonds=16)
        couple_drive(self.b, ["axis"])
        self.x, self.y = self.b._motor_port("probe")

    def test_constant_flux_only_induces_a_current_at_the_edges(self):
        b = self.b
        b.H.copy_(self.x)
        rise = b.motor_current(None)
        self.assertGreater(float(rise.norm()), 0.)
        # Clamp H externally on this bench and advance only the winding.
        with b.motor_interval(0., GRAIN_S/2):
            pass
        torch.testing.assert_close(b.motor_current(None), rise)
        with b.motor_interval(GRAIN_S/2, GRAIN_S):
            pass
        self.assertFalse(b.motor_current(None).any())
        self.assertGreater(float(b._motor_wave.norm()), 0.)
        b.H.zero_()
        torch.testing.assert_close(b.motor_current(None), -rise)
        b.wake_at(0., slept=7200.)
        self.assertIsNone(b._motor_flux)
        self.assertFalse(b.motor_current(None).any())

    def test_recall_preserves_superposition_and_reciprocal_work(self):
        b = self.b
        m = b._poles(["axis"])[0]
        b.motor_return(m, b._lat.gather(self.x), GRAIN_S)
        # Nonuniform amplitudes and two interfering spatial patterns.
        p, a = self.x.clone(), .3j*self.y
        p[::3] = 0.
        recall = b._motor_recall(p-a)
        torch.testing.assert_close(recall, b._motor_recall(p)-b._motor_recall(a))
        back = b._gather_back(b._bond_read_back(b._MM_tot, m))
        work = torch.vdot(m, recall) * b.x_min
        self.assertGreater(float(work.real), 0.)
        torch.testing.assert_close(work, torch.vdot(back, p-a) / b.n)

    def test_one_contact_cannot_spend_its_level_again_on_every_sample(self):
        b = self.b
        z = self.x
        b._pending = z.clone()
        zero = z*0.

        def sample(x):
            b._anticipate([x], zero, zero, x)

        for _ in range(10):
            sample(.25*z)
        torch.testing.assert_close(b.expectation(), .75*z)
        self.assertAlmostEqual(float(b.confirmed_energy), 1.-.75**2, places=5)
        sample(.125*z)
        torch.testing.assert_close(b.expectation(), .75*z)
        sample(.75*z)
        torch.testing.assert_close(b.expectation(), .25*z)
        sample(z)
        torch.testing.assert_close(b.expectation(), zero)

    def test_previous_absorption_does_not_occlude_a_transverse_confirmation(self):
        b = self.b
        z = self.x
        b._pending = (1.+1j)*z
        b._absorbed = z.clone()
        b._anticipate([1j*z], 0.*z, 0.*z, 1j*z)
        torch.testing.assert_close(b.expectation(), 0.*z)

    def test_a_second_mode_cannot_pay_again_for_a_held_contact(self):
        b = self.b
        x, y = self.x, 1j*self.x
        b._pending = x + y
        zero = 0.*x
        b._anticipate([.25*x], zero, zero, .25*x)
        for _ in range(3):
            b._anticipate([.25*x, .25*y], zero, zero, .25*(x+y))
            torch.testing.assert_close(b._absorbed, .25*(x+y))

    def test_weak_contact_in_bright_background_has_only_its_own_amplitude(self):
        b = self.b
        x, y = self.x, 1j*self.x
        b._pending = .014*y
        zero = 0.*x
        # No time passes or new energy enters. Read the same orthogonal
        # pair, splitting the weak component into two coherent contacts.
        for _ in range(40):
            b._anticipate([.1*x, .0005*y, .0015*y], zero, zero, .1*x + .002*y)
        torch.testing.assert_close(b._absorbed, .002*y, atol=1e-7, rtol=1e-5)
        torch.testing.assert_close(b.expectation(), .012*y, atol=1e-7, rtol=1e-5)
