"""Separate stored direction, conservation, and similarity of the observed wave."""
from unittest import TestCase

import torch

from memory.crystal import lattice, Resonator
from memory.timewaves import bond_turn
from scripts.phase_retention import compare, evolution, observables, scramble, width


class PhaseRetentionTests(TestCase):
    def setUp(self):
        self.lat = lattice(512, 16)
        self.wave = scramble(self.lat.weights.new_ones(512, dtype=torch.complex128), 7)

    def test_phase_and_scale_do_not_change_the_shape(self):
        h = self.wave
        f, distance, ratio = observables(h, 2j*h)
        self.assertAlmostEqual(float(f), 1.)
        self.assertAlmostEqual(float(distance), 0.)
        self.assertAlmostEqual(float(ratio), 4.)
        f, distance, ratio = observables(h, scramble(h, 42))
        self.assertLess(float(f), .05)
        self.assertAlmostEqual(float(distance), 0.)
        self.assertAlmostEqual(float(ratio), 1.)

    def test_a_first_write_supports_the_observed_change(self):
        # Linear response along the actual deformation vs an independent
        # sum over ordered edge pairs. No assumption of a monochromatic wave.
        lat, u = self.lat, self.wave
        v = lat.step(u)
        medium = Resonator(lat)
        medium.area = medium.area.double()
        medium.record(u, v)
        d = medium.area
        eps = 1.e-4
        dv = (lat.velocity(u, area=eps*d) - lat.velocity(u, area=-eps*d))/(2*eps)
        along = 2*torch.vdot(v-u, dv).real
        turn = bond_turn(u, v, lat.neighbors).real
        predicted = lat.omega*(lat.weights*turn*d).sum()
        self.assertGreater(float(predicted), 0.)
        torch.testing.assert_close(along, predicted, rtol=1.e-7, atol=1.e-11)
        self.assertAlmostEqual(float(torch.vdot(u, dv).real), 0., places=8)

    def test_controls_preserve_power_and_do_not_modify_the_original(self):
        lat, u = self.lat, self.wave
        medium = Resonator(lat)
        medium.record(u, lat.step(u))
        d = medium.area.clone()
        start = u.clone()
        stats = compare(lat, u, d, d.clone(), medium.sites, 12, 8, writing=True)
        self.assertEqual(stats["own"], stats["other"])
        for row in stats.values():
            self.assertLess(row["drift"], 1.e-9)
        for rev in (False, True):
            curve = evolution(lat, u, d, 8, reverse=rev, interval=4)
            self.assertAlmostEqual(curve[0]["f"], curve[0]["recent"])
            self.assertAlmostEqual(curve[-1]["power"], 1.)
            self.assertLessEqual(curve[-1]["sigma"], curve[-1]["speed"]+1.e-12)
        self.assertTrue(torch.equal(u, start))
        self.assertTrue(torch.equal(d, medium.area))

    def test_width_removes_global_rotation_and_respects_conjugation(self):
        lat, h = self.lat, self.wave
        m = Resonator(lat)
        m.record(h, lat.step(h))
        d = m.area.double()
        torch.testing.assert_close(width(lat, h, d), width(lat, h.conj(), -d))
        torch.testing.assert_close(width(lat, h, d), width(lat, -3j*h, d))
