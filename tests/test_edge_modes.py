"""Independent writes, common transfer and reciprocal currents of the same crystal."""
from copy import deepcopy
from unittest import TestCase

import torch

from memory.field import BeliefCore


class EdgeModeTests(TestCase):
    def setUp(self):
        self.b = BeliefCore(512, k_bonds=16)

    def test_a_loaded_component_cannot_suppress_an_orthogonal_write(self):
        b = self.b
        x = torch.ones_like(b._MA_tot)
        y = 1j * x
        b._sense_write(order=16*y)
        b._sense_write(association=x, order=y)
        torch.testing.assert_close(b._MA_tot, x)
        torch.testing.assert_close(b._ME_tot, (16 + 1/9)*y)
        torch.testing.assert_close(b._sensory[0], b._sensory_tot)

    def test_views_stay_live_through_sleep_copy_and_legacy_snapshot(self):
        b = self.b
        x, y = b._motor_port("probe")
        b._sense_write(association=b._bond_write(None, x, y),
                       order=b._bond_write(None, y, x))
        b.medium.record(x, y)
        b.wake_at(7200., slept=7200.)
        saved = b.to_dict()
        before = b.free_current(x)
        for copy in (deepcopy(b), BeliefCore.from_dict(saved)):
            torch.testing.assert_close(copy.free_current(x), before)
            for i, (layer, total) in enumerate(((copy.MA, copy._MA_tot), (copy.ME, copy._ME_tot))):
                self.assertEqual(layer.data_ptr(), copy._sensory[:, i].data_ptr())
                self.assertEqual(total.data_ptr(), copy._sensory_tot[i].data_ptr())
                self.assertTrue(layer[0].is_contiguous() and total.is_contiguous())
                torch.testing.assert_close(total, copy._water(layer))
            copy.MA.zero_()
            copy._refresh()
            self.assertFalse(copy._MA_tot.any())
            torch.testing.assert_close(copy._ME_tot, b._ME_tot)
        torch.testing.assert_close(b.free_current(x), before)

    def test_change_in_free_current_is_the_physical_velocity_difference(self):
        b, lat = self.b, self.b._lat
        x, y = b._motor_port("change")
        b._sense_write(association=b._bond_write(None, x, y),
                       order=b._bond_write(None, y, x))
        bare = b.free_current(x)
        b.medium.record(x, y)
        frozen = b.medium.area.clone()
        change = lat.velocity(x, area=frozen) - lat.velocity(x)
        self.assertGreater(float(change.norm()), 0.)
        torch.testing.assert_close(lat.omega * (b.free_current(x) - bare), change)
        torch.testing.assert_close(torch.vdot(x, b.free_current(y)) / b.n,
                                   -torch.vdot(b.free_current(x), y) / b.n)
        torch.testing.assert_close(b.medium.area, frozen)
        b.medium.record(y, x)
        torch.testing.assert_close(b.free_current(x), bare)
