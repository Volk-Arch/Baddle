"""Physical invariants of the aperture and of the live contact."""
from unittest import TestCase

import numpy as np
import torch

from memory.core import GRAIN_S
from memory.field import BeliefCore
from memory.timewaves import aperture, scattering_phase
from scripts.vision_probe import expose, image
from vision.eye import parvo_eye
from vision.look import Vision, head_contrast


class OpticalFrontTests(TestCase):
    def test_angular_shift_is_the_same_rotation_across_the_seam(self):
        rng = np.random.default_rng(0)
        a = aperture(rng, 512, (6, 12, 2)).reshape(512, 6, 12, 2)
        np.testing.assert_allclose(np.mean(abs(a)**2, axis=0), 2., rtol=2e-6)
        phase = np.roll(a, -1, axis=2) / a
        np.testing.assert_allclose(phase, np.broadcast_to(phase[:, :1, :1, :1], phase.shape), atol=5e-7)
        np.testing.assert_allclose(phase.prod(axis=2), 1., atol=2e-6)
        self.assertFalse(np.allclose(a[:, 0]/a[:, -1], a[:, 1]/a[:, 0]))

    def test_old_optical_wires_survive_restore(self):
        b = BeliefCore(512, k_bonds=16)
        shape = (6, 12, 2)
        d = b.to_dict()
        def matrix(x):
            return torch.as_tensor(x.optical_basis(shape, True))
        torch.testing.assert_close(matrix(b), matrix(BeliefCore.from_dict(d)))
        d.pop("polar_optics")
        old = BeliefCore.from_dict(d)
        torch.testing.assert_close(matrix(old), torch.as_tensor(b.prepare(144, spatial=True)))
        self.assertFalse(torch.equal(matrix(old), matrix(b)))
        self.assertFalse(BeliefCore.from_dict(old.to_dict()).polar)
        with self.assertRaises(ValueError):
            BeliefCore.from_dict(dict(d, polar_optics=2))

    def test_local_scattering_is_passive_and_odd_under_time_reversal_of_a_pair(self):
        a = torch.tensor([0, 1, 1j, 1-2j], dtype=torch.complex64)
        b = torch.tensor([0, 1j, 2j, -2+1j], dtype=torch.complex64)
        s = scattering_phase(a, b)
        t = scattering_phase(b, a)
        torch.testing.assert_close(s.abs(), torch.ones_like(s.real))
        torch.testing.assert_close(s, t.conj())
        torch.testing.assert_close(s, scattering_phase(-1j*a, -1j*b))
        torch.testing.assert_close(s[:3], torch.tensor([1., 1j, 1.]))
        torch.testing.assert_close(scattering_phase(a, a), torch.ones_like(a))

    def test_a_slow_rotation_is_bounded_and_a_stop_releases_the_current(self):
        x = torch.ones(4, dtype=torch.complex64)
        y = (1j*torch.tensor([.02, .2, .5, 1.])).exp()
        s = 1.
        for _ in range(256):
            s = scattering_phase(x, y, s)
        self.assertTrue((s.imag > 0).all())
        self.assertTrue((s.real >= -1e-6).all())
        peak = s
        s = scattering_phase(x, x, s)
        self.assertTrue(((s.imag > 0) & (s.imag < peak.imag)).all())
        # A stationary contact propagates only Im[(1+S)/2].
        torch.testing.assert_close(s.imag / (1+s.real), peak.imag/2)
        earlier = s
        for _ in range(256):
            s = scattering_phase(x, x, s)
        self.assertTrue((s.imag < earlier.imag).all())
        torch.testing.assert_close(scattering_phase(x, x*0, peak), x)

    def test_live_phase_cannot_cross_a_gap_or_sleep(self):
        b = BeliefCore(512, k_bonds=16)
        def show(value):
            t = b.lived_to
            b.retina(np.array([value, 0j]), t, t+GRAIN_S)
            b.live_to(t+GRAIN_S)
        show(1.)
        self.assertEqual(b._front.scatter, 1.)
        show(1j)
        self.assertTrue(b._front.scatter.imag.any())
        b.live_to(b.lived_to+GRAIN_S)
        self.assertIsNone(b._front)
        show(-1.)
        self.assertEqual(b._front.scatter, 1.)
        show(1j)
        b.wake_at(7200., slept=7200.)
        self.assertIsNone(b._front)

    def test_no_odd_light_outside_the_overlap_or_from_a_constant_bias(self):
        e = parvo_eye()
        y = torch.ones(e.rings, e.spokes)
        w = torch.linspace(0., .5, e.spokes).expand_as(y).clone()
        w[:, :e.spokes//2] = 0.
        difference = torch.where(w > 0, 2., 100.)
        out = dict(flum=y, fseen=y.bool(), fcol=None, fodd=(difference, w))
        light, _ = head_contrast(out, (0., 0.))
        self.assertFalse(light.any())
        difference[:, -1] += 1.
        first, _ = head_contrast(out, (0., 0.))
        second, _ = head_contrast(dict(out, fseen=w.bool()), (0., 0.))
        self.assertTrue(first[..., 0].imag.any())
        self.assertFalse(first[..., 0].imag[second[..., 0].imag == 0].any())

    def test_camera_pair_has_a_difference_mode_without_engine_depth(self):
        frame = image((-70, 0))
        mono = expose(Vision(), frame)["contrast"]
        both = expose(Vision(), frame, right=frame)["contrast"]
        different = expose(Vision(), frame, right=image())["contrast"]
        self.assertFalse(mono[..., 0].imag.any())
        self.assertLess(np.linalg.norm(both[..., 0].imag), 1e-5)
        self.assertGreater(np.linalg.norm(different[..., 0].imag), 1e-5)
