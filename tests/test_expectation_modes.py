"""Independent work, phase and clock controls for a silent expectation."""
from unittest import TestCase

import numpy as np
import torch

from memory.core import GRAIN_S, TAU_S
from memory.field import BeliefCore
from scripts.expectation_modes import balance, experiment, tempo


class ExpectationModeTests(TestCase):
    @staticmethod
    def shared_source(gain, lateral=0.):
        # Eight sites share one source. Each receives seven terms of
        # amplitude a²/(1+a²). Other sites have zero initial work.
        b = BeliefCore(512, k_bonds=16)
        nbr = b._lat.nbr
        source = torch.bincount(nbr.flatten()).argmax()
        i, j = torch.where(nbr == source)
        edges = torch.zeros_like(b._MA_tot)
        edges[i[:8], j[:8]] = b._lat.k * np.sqrt(gain/(7.-gain))
        edges[i[8:16], j[8:16]] = b._lat.k * lateral
        b._deposit(b.MA[0], b._MA_tot, edges)
        wave = torch.zeros_like(b.H)
        wave[i[:8]] = 1j
        b._expect(wave)
        return b

    def test_coherent_work_excludes_the_self_path_and_transverse_power(self):
        for lateral in (0., 5.):
            b = self.shared_source(1.5, lateral)
            r = b.expectation().clone()
            probe = balance(b, r)
            self.assertAlmostEqual(probe["gain"], 1.5, places=5)
            self.assertAlmostEqual(probe["background"], 1.5/7, places=5)
            b.live_to(GRAIN_S)
            fraction = float(b.return_energy / b.holding_loss)
            self.assertAlmostEqual(fraction, .5 / (1. + float(b._heat)), places=5)
            self.assertFalse(b.expectation()[r == 0].any())
            if lateral:
                self.assertLess(probe["coherence"], .5)

    def test_a_single_pair_cannot_sustain_itself_by_growing_its_weights(self):
        b = BeliefCore(512, k_bonds=16)
        nbr = b._lat.nbr
        i, j = torch.where(nbr == torch.bincount(nbr.flatten()).argmax())
        edges = torch.zeros_like(b._MA_tot)
        edges[i[:2], j[:2]] = b._lat.k * 100.
        b._deposit(b.MA[0], b._MA_tot, edges)
        wave = torch.zeros_like(b.H)
        wave[i[:2]] = 1.
        b._expect(wave.clone())
        b.live_to(GRAIN_S)
        torch.testing.assert_close(b.expectation(), wave*np.exp(-GRAIN_S/TAU_S))

    def test_onset_full_balance_and_pressure_are_distinct(self):
        for gain, pressure in ((.8, 0.), (1.5, 0.), (3., 0.), (3., 3.)):
            b = self.shared_source(gain)
            r = b.expectation().clone()
            probe = balance(b, r, pressure=pressure)
            b.live_to(GRAIN_S, pressure=pressure)
            ratio = float((b.expectation().norm() / r.norm()).square())
            self.assertAlmostEqual(ratio, probe["next_power_ratio"], places=5)
            if gain < 1.:
                self.assertAlmostEqual(ratio, np.exp(-2*GRAIN_S/TAU_S), places=5)
            elif gain == 3. and not pressure:
                torch.testing.assert_close(b.expectation(), r)
            else:
                self.assertLess(ratio, 1.)
                self.assertGreater(ratio, np.exp(-2*GRAIN_S/TAU_S))

    def test_common_source_phase_cancels_but_independent_phases_can_reverse_work(self):
        b = self.shared_source(3.)
        r = b.expectation().clone()
        same = 1j*b._MA_tot
        opposite = same.clone()
        opposite[torch.where(r != 0)[0][:4]] *= -1
        self.assertAlmostEqual(balance(b, r, bonds=same)["gain"], 3., places=5)
        self.assertAlmostEqual(balance(b, r, bonds=opposite)["gain"], -3./7, places=5)
        self.assertEqual(balance(b, r, bonds=opposite)["fraction"], 0.)
        self.assertTrue(torch.equal(b.expectation(), r))

    def test_symmetric_clock_is_only_a_readout_of_deformed_edges(self):
        b = BeliefCore(512, k_bonds=16)
        rate, cold = tempo(b)
        torch.testing.assert_close(rate, torch.ones_like(rate))
        self.assertIsNone(cold["relative_residual"])
        b.medium.record(*b._motor_port("independent"))
        area = b.medium.area.clone()
        rate, info = tempo(b)
        self.assertGreater(info["change"], 0.)
        self.assertLess(float(rate.min()), 1.)
        self.assertGreater(info["relative_residual"], 0.)
        self.assertTrue(torch.equal(b.medium.area, area))

    def test_recall_reads_the_same_limited_order_front_without_writing(self):
        b = BeliefCore(512, k_bonds=16)
        z = b._z(np.random.default_rng(4).uniform(0., 2*np.pi, b.n))
        # Two independent directions perpendicular to the cue in the real metric.
        a = 1j * z
        e = z.clone()
        e[::2] *= -1
        b._bond_write_both(b.MA[0], b._MA_tot, z, z + a)
        b._bond_write_both(b.ME[0], b._ME_tot, z, 10 * e)
        start = b.lived_to
        before = (b._MA_tot.clone(), b._ME_tot.clone())
        # Each incoming hop has unit modulus. The local ME load is 100.
        torch.testing.assert_close(b.recall_front(z), a + (10 / np.sqrt(101)) * e)
        self.assertEqual(b.lived_to, start)
        self.assertIsNone(b.expectation())
        self.assertTrue(torch.equal(b._MA_tot, before[0]))
        self.assertTrue(torch.equal(b._ME_tot, before[1]))

    def test_continuous_learning_retains_the_shared_contact_until_confirmation(self):
        row = experiment(0, "shared", 512, 16, 36)
        trial = row["uninterrupted"]
        initial = trial["start"]["contact"]
        held = trial["held"]["contact"]
        self.assertGreater(initial, 0.)
        self.assertGreater(held, initial*np.exp(-11.4/TAU_S))
        self.assertGreater(held, abs(trial["scrambled_contact"]))
        self.assertGreater(row["fresh"]["held"]["projection"], .99)
        self.assertAlmostEqual(trial["confirmed"]["contact"], 0., places=5)
        self.assertLess(abs(trial["later"]["contact"]), .01*held)
        self.assertGreater(trial["other"], .5*held)
        self.assertGreater(trial["other_later"], abs(trial["later"]["contact"]))
        self.assertAlmostEqual(trial["predicted"]["next_power_ratio"],
                               trial["measured"]["power_ratio"], places=5)
