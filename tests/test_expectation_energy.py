"""Bench-only interventions. The pan direction and observer never enter the law."""
from unittest import TestCase

import numpy as np
import torch

from memory.field import BeliefCore
from scripts.expectation_energy import KEEP, LOSS, replenish, shared_work


class ReturnEnergyTests(TestCase):
    def test_input_competes_for_power_and_cannot_supply_a_wave(self):
        # Relative input powers give external shares 0, 20%, 50%, 80%.
        x = torch.tensor([0., .5, 1., 2.], dtype=torch.complex128)
        r = torch.full_like(x, .3+.4j)
        y = KEEP*r + replenish(r, x, 0., 0.)
        paid = (y.abs().square() - (KEEP*r).abs().square()) / (LOSS*r.abs().square())
        torch.testing.assert_close(paid, x.real.new_tensor([1., .8, .5, .2]))
        torch.testing.assert_close(y[0], r[0])
        self.assertFalse(replenish(0.*r, x, 0., 0., x.abs()).any())
        torch.testing.assert_close(replenish(r, 1j*x, 0., 0.), replenish(r, x, 0., 0.))

    def test_bounded_work_at_every_site_even_for_an_overloaded_field(self):
        r = torch.tensor([.1, -1j, 4+3j, 0.], dtype=torch.complex128)
        work = r.real.new_tensor([1.e-6, 2., 100., 3.])
        y = KEEP*r + replenish(r, 0.*r, 1., 3., work)
        paid = y.abs().square() - (KEEP*r).abs().square()
        torch.testing.assert_close(paid, r.real.new_tensor([1.e-6, LOSS, LOSS, 0.])/8.)
        self.assertTrue((y.abs() <= r.abs()).all())
        torch.testing.assert_close((y*r.conj()).imag, r.real*0.)

    def test_pooled_capacity_and_local_capacity_have_different_spatial_effects(self):
        r = torch.tensor([.25, -.25j], dtype=torch.complex128)
        x = r.new_tensor([0., 2.])
        pooled = KEEP*r + replenish(r, x, 0., 0., pooled=True)
        local = KEEP*r + replenish(r, x, 0., 0.)
        torch.testing.assert_close(pooled.abs().square(), r.abs().square() * (KEEP**2 + LOSS/3.))
        self.assertGreater(float(local[0].abs()), float(pooled[0].abs()))
        self.assertLess(float(local[1].abs()), float(pooled[1].abs()))

    def test_return_and_induction_do_not_pay_twice_for_one_mode(self):
        b = BeliefCore(512, seed=20, k_bonds=16)
        r = b._z(np.linspace(0., 2*np.pi, b.n))
        u = replenish(r, 0.*r, 0., 0., pooled=True)
        for fraction in (0., .25, 1., 2.):
            incoming = fraction*u
            returned = u - b._cancelled(u, incoming)
            torch.testing.assert_close(KEEP*r + returned + incoming,
                                       KEEP*r + max(1., fraction)*u)
        torch.testing.assert_close(b._cancelled(u, 1j*u), 0.*u)

    def test_common_source_excludes_self_pair_and_destructive_phases(self):
        b = BeliefCore(512, seed=31, k_bonds=16)
        nbr = b._lat.nbr
        i, j = torch.where(nbr == torch.bincount(nbr.flatten()).argmax())
        r = torch.zeros_like(b.H)
        b._MA_tot[i[:8], j[:8]] = b._lat.k
        for n in (1, 2):
            r[i[:n]] = 1.
            self.assertLess(float(shared_work(b, r).sum()), 1.e-6)
        r[i[:8]] = 1.
        work = shared_work(b, r)
        # Eight paths of amplitude 1/sqrt(2). 32 coherent units minus
        # the two charges of 4, equally shared between those eight paths.
        torch.testing.assert_close(work, 3.*r.real)
        r[i[4:8]] *= -1
        self.assertFalse(shared_work(b, r).any())

    def test_dark_wave_does_not_receive_work_from_disconnected_sites(self):
        b = BeliefCore(512, seed=20, k_bonds=16)
        x = b._z(np.linspace(0., 2*np.pi, b.n))
        self.assertFalse(shared_work(b, x).any())
        nbr = b._lat.nbr
        i, j = torch.where(nbr == torch.bincount(nbr.flatten()).argmax())
        b._MA_tot[i[:8], j[:8]] = b._lat.k
        x[i[:8]] = 1.
        before = shared_work(b, x)
        x *= 100.
        x[i[:8]] = 1.
        torch.testing.assert_close(shared_work(b, x), before)
