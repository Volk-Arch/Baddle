"""Образ C восстанавливается через B после окончания A."""
from unittest import TestCase

import numpy as np

from scripts.bench_relay import PULSE, compare, train


class RelayTests(TestCase):
    def test_indirect_recall_follows_rewired_bridge(self):
        for route in (0, 1):
            state, a, b, c, bridge = train(19, route)
            for i in range(2):
                with self.subTest(route=route, cue=i):
                    full, silent, cut = compare(state, a[i], b, c, bridge)
                    j = i ^ route
                    self.assertGreater(full[PULSE-1, i], full[PULSE-1, 1-i])
                    self.assertGreater(full[-1, 2+j], full[-1, 3-j])
                    np.testing.assert_allclose(cut[-1, 2:], 1.)
                    np.testing.assert_allclose(silent[:PULSE], 1.)
                    np.testing.assert_allclose(silent[PULSE:], full[PULSE:], atol=1e-6)

    def test_map_energy_matches_scalar_residual(self):
        from house.device import torch_device
        from memory.field import BeliefCore
        from scripts.bench_search import explained

        torch, dev = torch_device()
        bc = BeliefCore(512, k_bonds=16)
        rng = np.random.default_rng(27)
        z, sound, noise = torch.as_tensor(
            np.exp(1j * rng.uniform(0, 2*np.pi, (3, 3, bc.n))), device=dev, dtype=bc.H.dtype)
        # Слабый, чрезмерный и противофазный прогноз. У каждой клетки свой вид.
        y = torch.stack([.4*z[0], 2*z[1], -z[2]])
        expected = []
        for v, p in zip(z, y):
            doses = []
            for a, q in zip(sound[:2], noise[:2]):
                x = v + a
                r, _, _ = bc.counterwave(x, p + q)
                doses.append(1 - r.norm().square() / x.norm().square())
            expected.append(torch.stack(doses).mean())
        actual = explained(z, y, sound[:2], noise[:2])
        torch.testing.assert_close(actual, torch.stack(expected), atol=1e-6, rtol=1e-5)
