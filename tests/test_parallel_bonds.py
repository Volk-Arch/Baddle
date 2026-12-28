"""Reference calculations for optimizations confined to a single grain."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from memory import competition, parallel_bonds, timewaves
from memory.core import GRAIN_S, TAU_S, _M_STEPS
from memory.field import BeliefCore


class ParallelGrainTests(TestCase):
    def test_cuda_reduces_all_96_neighbors(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        bc = BeliefCore(n_units=512, k_bonds=96)
        rng = np.random.default_rng(7241)
        edges = bc._lat.nbr
        bonds = bc._MA_tot
        sources, targets = [torch.stack([bc._z(x) for x in group])
                            for group in rng.uniform(0, 2*np.pi, (2, 11, bc.n))]
        bc._bond_write(bonds, sources[0], targets[1])
        ops = parallel_bonds.kernels(bonds, edges, sources)
        if ops is None:
            self.skipTest("CUDA kernels unavailable or disabled")
        torch.testing.assert_close(parallel_bonds.read(bonds, edges, sources, ops),
                                   parallel_bonds.read(bonds, edges, sources, None))
        torch.testing.assert_close(parallel_bonds.write(edges, sources, targets, ops),
                                   parallel_bonds.write(edges, sources, targets, None))

    def test_projection_of_gaze_candidates_matches_each_local_hop(self):
        bc = BeliefCore(n_units=512, k_bonds=16)
        rng = np.random.default_rng(785)
        waves = torch.stack([bc._z(x) for x in rng.uniform(0, 2*np.pi, (25, bc.n))])
        waves[0].zero_()
        waves[1].mul_(1e-8)
        expected = torch.stack([bc._lat.hop(x) for x in waves])
        torch.testing.assert_close(parallel_bonds.hop(bc._lat, waves), expected, atol=2e-5, rtol=1e-5)

    def test_front_matches_individual_read_projection_and_write(self):
        bc = BeliefCore(n_units=512, k_bonds=16)
        rng = np.random.default_rng(876)
        z = [bc._z(x) for x in rng.uniform(0, 2*np.pi, (47, bc.n))]
        bc._bond_write(bc._MA_tot, z[0], z[1])
        before = bc._MA_tot.clone()
        for count in (1, 2, 3, 47):
            with self.subTest(count=count):
                weights = rng.uniform(.001, 2., count).tolist()
                waves = list(zip(z[:count], weights))
                sources = [bc._lat.hop(x) for x, _ in waves]
                total = sum(a*x for x, a in waves)
                strength, power = sum(weights), sum(a*a for a in weights)
                predictions, changes = [], []
                for (x, a), u in zip(waves, sources):
                    y = bc._read_hop(before, u)
                    predictions.append(a * bc._residual(x, y))
                    rest = strength - a
                    if rest > 0:
                        step = -np.expm1(-GRAIN_S * a * rest / (strength * TAU_S))
                        other = total - a*x
                        scale = rest if count == 2 else (other.norm()*bc.x_min).clamp_min(np.sqrt(power-a*a))
                        changes.append(timewaves.bond_current(u, (other / scale - y)*step, bc._lat.nbr))

                def check():
                    result, contacts, modes, forecast, delta = bc._simultaneous(waves, sources)
                    torch.testing.assert_close(result, total)
                    torch.testing.assert_close(contacts, torch.stack([a*x for x, a in waves]))
                    torch.testing.assert_close(modes, torch.stack([a*u for a, u in zip(weights, sources)]))
                    torch.testing.assert_close(forecast, torch.stack(predictions))
                    if changes:
                        torch.testing.assert_close(delta, sum(changes), atol=1e-7, rtol=1e-5)
                    else:
                        self.assertIsNone(delta)
                    self.assertTrue(torch.equal(before, bc._MA_tot))

                check()
                with patch.object(parallel_bonds, "kernels", return_value=None):
                    check()

    def test_shared_workspace_refreshes_inputs_and_threshold(self):
        bc = BeliefCore(n_units=512, k_bonds=16)
        rng = np.random.default_rng(362)
        for count, threshold in ((6, .02), (8, .4), (5, .7), (1, .1), (65, .4), (6, .05)):
            z = torch.stack([bc._z(x) for x in rng.uniform(0, 2*np.pi, (count, bc.n))])
            drive, u, gain = bc.x.new_tensor(rng.uniform(0, 1, (3, count)))
            args = (z, drive, drive.new_tensor(threshold), _M_STEPS, u)
            actual = competition.compete(bc._compete, *args, feedback=gain)
            expected = bc._compete(*args, feedback=gain)
            torch.testing.assert_close(actual, expected)
