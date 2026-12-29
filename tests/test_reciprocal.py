"""Checks for isolated material laws and blind readout of a missing input."""
from unittest import TestCase
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from memory.crystal import Resonator
from memory.field import BeliefCore
from scripts.partial_cue import patterns, scores, summarize, trial
from scripts.reciprocal import Material, free_run


class ReciprocalTests(TestCase):
    def setUp(self):
        self.b = BeliefCore(512, k_bonds=16, seed=40)
        self.lat = self.b._lat
        self.eye, frames, _, _, _ = patterns(self.b, 40, "contact")
        self.h = frames.new_zeros((1, 512))
        self.h[:, self.eye] = frames[0, 0]

    def test_stock_is_the_existing_resonator(self):
        m = Material(self.lat, "stock")
        r = Resonator(self.lat)
        r.field = self.h[0].clone()
        r.area = r.area.double()
        m.h = self.h.clone()
        for _ in range(3):
            r.step()
            m.step()
        torch.testing.assert_close(m.h[0], r.field)
        torch.testing.assert_close(m.q[0], r.area)

    def test_force_is_minus_gradient_and_motion_preserves_norm(self):
        for kind in ("spring", "polar", "inertial", "loaded", "weighted", "maxwell"):
            with self.subTest(kind=kind):
                m = Material(self.lat, kind)
                m.h = self.h.clone()
                for _ in range(5):
                    m.step()
                torch.testing.assert_close(m.h.norm(), self.h.norm(), atol=1.e-10, rtol=0.)
                dq = m.force(m.h)
                if kind == "spring":
                    dq -= m.q
                dz = 0.
                if m.z is not None:
                    power = m.h.abs().square()
                    a, b = power[..., :, None], power[..., m.j]
                    dz = m.w*(a-b-(a+b)*m.z)
                eps = 1.e-5
                def at(t):
                    m.q += t*dq
                    if m.z is not None:
                        m.z += t*dz
                    value = m.energy()
                    m.q -= t*dq
                    if m.z is not None:
                        m.z -= t*dz
                    return value
                slope = (at(eps)-at(-eps))/(2*eps)
                expected = -.5*dq.abs().square().sum()
                if m.z is not None:
                    expected -= .5*dz.square().sum()
                self.assertAlmostEqual(float(slope), float(expected), places=7)

    def test_a_stationary_exposure_makes_a_zero_mode_even_at_unequal_amplitudes(self):
        m = Material(self.lat, "polar")
        h = self.h.clone()
        h[:, self.eye[0]] *= 2j
        m.relax(h, 1.e6)
        self.assertLess(float(m.velocity(h).norm()), 1.e-10)
        q, z = m.q.clone(), m.z.clone()
        m.dark(7200.)
        m.step()
        self.assertTrue(torch.equal(m.z, z))
        self.assertTrue(torch.equal(m.q, q))
        self.assertFalse(m.h.any())

    def test_balance_converges_with_half_steps(self):
        for kind in ("loaded", "spring", "maxwell"):
            errors = []
            for n in (1, 2):
                curve = free_run(Material(self.lat, kind), self.h, 30, subdivisions=n)
                errors.append(abs(curve[..., 5]).max())
            self.assertLess(errors[1], errors[0]/3.)

    def test_pause_propagates_momentum_instead_of_resetting_it(self):
        for kind in ("loaded", "spring", "maxwell"):
            a, b = (Material(self.lat, kind) for _ in range(2))
            for m in (a, b):
                m.h = self.h.clone()
                m.step()
            b.dark(1.)
            b.dark(2.)
            a.dark(3.)
            torch.testing.assert_close(a.q, b.q)
            torch.testing.assert_close(a.p, b.p)
            if a.z is not None:
                torch.testing.assert_close(a.z, b.z)
                torch.testing.assert_close(a.heat, b.heat)

    def test_maxwell_relaxation_keeps_the_record_after_oscillations(self):
        m = Material(self.lat, "maxwell")
        m.h = self.h.clone()
        for _ in range(8):
            m.step()
        record = m.q-m.x+m.p
        imbalance = m.z-m.xz+m.pz
        remaining = m.mechanical()+m.heat
        m.dark(7200.)
        torch.testing.assert_close(m.q, record)
        torch.testing.assert_close(m.z, imbalance)
        torch.testing.assert_close(m.heat, remaining)
        self.assertFalse(m.h.any())

    def test_blind_comparison_follows_a_permutation_of_the_training_associations(self):
        traces = {}
        result = trial(self.b, 40, "polar", "contact", presentations=2, steps=10,
                       traces=traces, response=True)
        self.assertEqual(result.shape, (10, 2, 2, 6))
        self.assertFalse(traces["source_only"].any())
        self.assertTrue((traces["cue"][:, 8:] == 0).all())
        self.assertTrue((result[:, 0, :, 0] != result[:, 1, :, 3]).any())

    def test_the_cue_contains_no_decodable_hidden_input(self):
        for source in ("contact", "pixels", "optical"):
            _, _, cue, observe, _ = patterns(self.b, 40, source)
            self.assertLess(float(observe(cue).norm()), 1.e-5)
        a = trial(self.b, 40, "virgin", "pixels", presentations=2, steps=4)
        self.assertAlmostEqual(float(a[..., 0].mean()), float(a[..., 3].mean()), places=10)

    def test_high_shape_overlap_does_not_hide_phase_errors(self):
        _, _, _, _, y = patterns(self.b, 40, "contact")
        predictions = -torch.stack((y, y.flip(0)))[None]
        result = scores(predictions, y)
        torch.testing.assert_close(result[..., 0], torch.ones_like(result[..., 0]))
        torch.testing.assert_close(result[..., 2], torch.full_like(result[..., 2], -3.))

    def test_scoring_and_aggregation_respect_the_two_history_axes(self):
        y = torch.eye(2, dtype=torch.complex128)
        both = torch.stack((y, y.flip(0)))
        good = scores(both[None], y)
        bad = scores(both.flip(0)[None], y)
        self.assertTrue((good[..., 0] == 1.).all() and (good[..., 3] == 0.).all())
        self.assertTrue((bad[..., 0] == 0.).all() and (bad[..., 3] == 1.).all())
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "example.npy"
            np.save(path, good.expand(2, -1, -1, -1).numpy())
            direction = np.ones((2, 2, 2, 3))
            direction[1, 0, 0, 0] = -1.
            np.savez(path.with_suffix(".npz"), source_only=np.zeros(1), response=direction)
            result = summarize([path])
            self.assertEqual(result["matched_both_histories"], 2)
            self.assertEqual(result["reaction"]["both_and_closer_and_better"], 1)
            self.assertEqual(result["shape_reaction"]["both_signs"], 0)
