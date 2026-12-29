"""No retrieval index or target information participates in the wave read."""
from unittest import TestCase

import numpy as np
import torch

from memory.field import BeliefCore
from scripts.associative_cue import compare, exposure, read, record, summarize
from scripts.partial_cue import patterns


class AssociativeCueTests(TestCase):
    def setUp(self):
        self.b = BeliefCore(512, k_bonds=16, seed=40)
        self.eye, frames, cue, self.decode, self.target = patterns(
            self.b, 40, "pixels", distributed=True)
        self.h = frames.to(self.b.H.dtype)
        self.cue = cue.to(self.b.H.dtype)

    def test_same_retinal_input_as_the_physical_contact_probe(self):
        eye, frames, cue, _, target = patterns(self.b, 40, "pixels")
        torch.testing.assert_close(eye, self.eye)
        torch.testing.assert_close(self.h[..., eye].to(frames.dtype), frames, atol=1.e-6, rtol=1.e-6)
        torch.testing.assert_close(self.cue[..., eye].to(cue.dtype), cue, atol=1.e-6, rtol=1.e-6)
        torch.testing.assert_close(self.target, target)
        self.assertLess(float(self.decode(cue).abs().max()), 1.e-5)

    def test_single_input_does_not_create_a_cross_receptor_ma_link(self):
        wave = self.h[0, 0]
        *_, delta = self.b._simultaneous([(wave, 1.)], [self.b._lat.hop(wave)])
        self.assertIsNone(delta)

    def test_sparse_bond_formula_matches_independent_numpy_calculation(self):
        lat = self.b._lat
        nbr = lat.nbr.cpu().numpy()
        w = lat.w_hop.cpu().numpy()
        def hop(x):
            z = (x[nbr]*w).sum(axis=1)
            return z/np.maximum(abs(z), 1.e-6)
        frames = self.h[0].cpu().numpy()
        links = sum(x[:, None]*hop(x)[nbr].conj() for x in frames)
        bonds = record(self.b, self.h[0])
        reply = read(self.b, bonds, self.cue)
        expected = np.stack([(links*hop(q)[nbr]).mean(axis=1) for q in self.cue.cpu().numpy()])
        np.testing.assert_allclose(reply.cpu().numpy(), expected, rtol=2.e-5, atol=2.e-5)

    def test_residual_write_does_not_multiply_an_already_reproduced_wave(self):
        repeated = self.h[0, :1]
        once, _ = exposure(self.b, repeated, repeats=1, residual=True)
        four, _ = exposure(self.b, repeated, repeats=4, residual=True)
        torch.testing.assert_close(four, once, rtol=1.e-5, atol=1.e-5)
        self.assertFalse(self.b.MA.any())

    def test_alternative_pair_and_foreign_trace_are_blind_controls(self):
        row = compare(self.b, 40)
        stats = summarize([row])
        self.assertEqual(stats["foreign"]["both"], 0)
        np.testing.assert_allclose(row["distributed"][:, :, 0],
                                   row["distributed_four"][:, :, 0], atol=1.e-5)
        np.testing.assert_allclose(row["distributed"][:, :, 1]*16.,
                                   row["distributed_four"][:, :, 1], rtol=1.e-5)
        self.assertFalse(self.b._MA_tot.any())
