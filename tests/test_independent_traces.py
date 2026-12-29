"""Distinct pasts can leave two identical traces and a different third one."""
from unittest import TestCase

import numpy as np
import torch

from memory.core import GRAIN_S, TAU_S
from memory.crystal import EAR
from memory.field import BeliefCore
from memory.timewaves import bond_current, bond_turn


class IndependentTraceTests(TestCase):
    def sleep(self, b):
        b.wake_at(b.lived_to + 7200., slept=7200.)
        self.assertEqual(b._m, 0)
        self.assertFalse(b.H.any())
        self.assertIsNone(b.expectation())

    def test_coincident_bands_leave_association_without_turn_or_strain(self):
        x, y = np.eye(2)
        for sign in (1, -1):
            b = BeliefCore(512, k_bonds=16)
            # The old field is zero, so its first turn has zero area.
            b.retina(x, 0., GRAIN_S)
            b.retina(sign*y, 0., GRAIN_S, spatial=True)
            b.live_to(GRAIN_S)
            self.sleep(b)
            self.assertFalse(b.medium.area.any() or b.ME.any())
            self.assertTrue(b.MA.any())

            t = b.lived_to
            b.retina(x, t, t+GRAIN_S)
            b.live_to(t+GRAIN_S)
            read = torch.vdot(b._eye_contact(y, True), b.expectation()).real
            self.assertGreater(sign*float(read), 0.)

    def test_two_quadratures_leave_order_without_association_or_strain(self):
        keep = np.exp(-GRAIN_S/TAU_S)
        for sign in (1, -1):
            b = BeliefCore(512, k_bonds=16)
            # Opposite rows cancel at each ear terminal. The complete
            # receptor modes still carry the order of the two quadratures.
            a = torch.ones_like(b.H)
            a.view(-1, b.medium.basis.width)[::2] *= -1
            y = 1j*a
            b.incident(a, 1.)
            b.live_to(GRAIN_S)
            self.assertFalse(b.H.any())
            b.incident(keep*a + sign*y, 1.)
            b.live_to(2*GRAIN_S)
            self.sleep(b)
            self.assertFalse(b.medium.area.any() or b.MA.any())
            self.assertTrue(b.ME.any())

            b.incident(a, 1.)
            b.live_to(b.lived_to+GRAIN_S)
            read = torch.vdot(b.medium.wire(y, EAR), b.expectation()).real
            self.assertGreater(sign*float(read), 0.)

    def test_free_propagation_leaves_strain_without_association_or_order(self):
        b = BeliefCore(512, k_bonds=16)
        pristine = b.medium.area.clone()
        x, y = np.eye(2)
        b.retina(x, 0., GRAIN_S)
        b.live_to(GRAIN_S)
        b.live_to(2*GRAIN_S)
        self.sleep(b)
        self.assertFalse(b.MA.any() or b.ME.any())
        self.assertTrue(b.medium.area.any())

        probe = b._eye_contact(y, True)
        changed = b._lat.step(probe, area=b.medium.area)
        clean = b._lat.step(probe, area=pristine)
        self.assertGreater(float((changed-clean).norm()), 0.)


class LocalPlasticityTests(TestCase):
    def test_later_writes_cannot_change_an_earlier_geometry_snapshot(self):
        b = BeliefCore(512, k_bonds=16)
        u, v = b._motor_port("snapshot")
        b.medium.record(u, v)
        b._motor_deposit(bond_current(u, v, b._lat.nbr))
        snapshot = b.to_dict()
        old_area = b.medium.area.clone()
        old_motor = b._MM_tot.clone()
        b.medium.record(v, u)
        b._motor_deposit(bond_current(v, u, b._lat.nbr))
        b._bond_write_both(b.ME[0], b._ME_tot, u, v)
        b._age(3600.)
        restored = BeliefCore.from_dict(snapshot)
        torch.testing.assert_close(restored.medium.area, old_area)
        torch.testing.assert_close(restored._MM_tot, old_motor)
        self.assertFalse(restored.ME.any())

    def test_remote_history_cannot_close_an_unloaded_receiver(self):
        b = BeliefCore(512, k_bonds=16)
        for name in ("MA", "ME", "MK", "MM"):
            with self.subTest(layer=name):
                remote = torch.ones_like(b._MA_tot)
                remote[0].zero_()
                if name == "MM":
                    b._motor_deposit(remote*0)
                stack = getattr(b, name)
                total = getattr(b, "_"+name+"_tot")
                for _ in range(24):
                    b._deposit(stack[0], total, remote)
                before = total.clone()
                b._deposit(stack[0], total, torch.ones_like(remote))
                increment = total-before
                torch.testing.assert_close(increment[0], torch.ones_like(increment[0]))
                self.assertLess(float(increment[1].real.mean()), .5)
                torch.testing.assert_close(total, b._water(stack))

    def test_turn_of_an_unprojected_front_is_the_physical_current(self):
        b = BeliefCore(512, k_bonds=16)
        u, v = b._motor_port("edge")
        j = b._lat.neighbors
        turn = bond_turn(u, v, j)
        torch.testing.assert_close(turn, bond_turn(u, v, j, sources=(u, v)))
        torch.testing.assert_close(turn, -bond_turn(v, u, j))
        power = (u.abs().square()+v.abs().square())/2
        b.medium.record(u, v)
        expected = b._lat.weights * (turn.real/(1+(power[:, None]+power[j])))
        torch.testing.assert_close(b.medium.area, expected)

    def test_parallel_current_has_no_cross_terms_between_exposures(self):
        b = BeliefCore(512, k_bonds=16)
        x, y = b._motor_port("pair")
        j = b._lat.nbr
        result = bond_current(torch.stack((x, y)), torch.stack((y, x)), j)
        torch.testing.assert_close(result[0], x[j].conj()*y[:, None])
        torch.testing.assert_close(result[1], y[j].conj()*x[:, None])
