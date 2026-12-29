"""Observer checks independent of long-run retention on any one stimulus."""
from unittest import TestCase

import numpy as np
import torch

from memory.field import BeliefCore
from scripts.expectation_spectrum import operator, parallel, spectrum, split
from scripts.strain_memory import classify, loops, potential, read_edges


class MemoryGeometryTests(TestCase):
    def setUp(self):
        self.b = BeliefCore(512, k_bonds=16)
        self.lat = self.b._lat

    def test_sparse_operator_matches_the_live_return_in_both_directions(self):
        b = self.b
        a, x = b._motor_port("spectrum")
        b._bond_write_both(b.MA[0], b._MA_tot, a, x)
        b._bond_write_both(b.ME[0], b._ME_tot, x, 1j*a)
        w = b._MA_tot+b._ME_tot
        root = (1+w.norm(dim=1).square()/self.lat.k**2).rsqrt()
        op = operator(b)
        for r in (a, x):
            _, echo = b._round_trip(w, root*r)
            np.testing.assert_allclose(op @ r.cpu().numpy(), (root*echo).cpu().numpy(),
                                       rtol=2e-5, atol=2e-5)
        result, mode = spectrum(b, x, a)
        self.assertLess(max(result["errors"]), 1e-7)
        parts = split(x, mode)
        for part in parts.values():
            torch.testing.assert_close(part.norm(), x.norm())
        self.assertLess(float(torch.vdot(parts["top"], parts["rest"]).abs()/x.norm().square()), 1e-5)
        actual = (parallel(x, mode).norm()/x.norm()).square()
        self.assertAlmostEqual(float(actual), result["initial"]["weights"][0], places=5)

    def test_loop_readout_ignores_site_phases_and_detects_reversal(self):
        b, lat = self.b, self.lat
        a, x = b._motor_port("paths")
        b.medium.record(a, x)
        weights = lat.edge_weights(b.medium.area).to(torch.complex128)
        signal = loops(lat, weights)
        self.assertGreater(np.linalg.norm(signal), 0.)
        phase = torch.exp(1j*torch.arange(b.n, device=a.device, dtype=torch.float64))
        gauged = phase[:, None]*weights*phase[lat.neighbors].conj()
        np.testing.assert_allclose(loops(lat, gauged), signal, atol=1e-12)
        np.testing.assert_allclose(loops(lat, lat.edge_weights(-b.medium.area)), -signal, atol=1e-12)
        b.medium.record(x, a)
        self.assertFalse(loops(lat, lat.edge_weights(b.medium.area)).any())

    def test_potential_inverts_zero_mean_graph_source(self):
        lat = self.lat
        phi = np.cos(np.arange(lat.n))
        count = ((phi[:, None]-phi[lat.neighbors.cpu().numpy()])*lat.weights.cpu().numpy()).sum(1)
        actual = potential(lat, count + 5.)
        np.testing.assert_allclose(actual, phi - phi.mean(), atol=1e-7)

    def test_equal_scalar_landscapes_do_not_specify_the_same_pulse(self):
        b = self.b
        a, x = b._motor_port("strain")
        b.medium.record(a, x)
        area = b.medium.area.clone()
        forward = read_edges(self.lat, area, a)
        reverse = read_edges(self.lat, -area, a)
        for key in ("landscape", "loss"):
            np.testing.assert_array_equal(forward[key], reverse[key])
        self.assertGreater(np.linalg.norm(forward["pulse"]-reverse["pulse"]), 1.e-6)
        self.assertTrue(torch.equal(area, b.medium.area))

    def test_single_readout_only_uses_two_reference_histories(self):
        a = np.array([1j, 2.])
        b = -a
        self.assertAlmostEqual(classify((a, b), a), 1.)
        self.assertAlmostEqual(classify((a, b), b), -1.)
        self.assertAlmostEqual(classify((a, b), 1j*a), 0.)
        self.assertIsNone(classify((a, a), b))
