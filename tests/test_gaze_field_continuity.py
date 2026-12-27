"""Поворот глаза при конкуренции разнесённых источников одного поля."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from house.laws import MOMENT_S
from vision.colliculus import Gaze
from vision.eye import default_eye


class GazeFieldContinuityTests(TestCase):
    def setUp(self):
        self.eye = default_eye()
        self.prio = np.full((self.eye.rings, self.eye.spokes), .5)
        self.radius = float(self.eye.ecc_of()[6])

    def transfer(self, delta, spoke=0, field=None):
        """Симметричная пара на одном кольце. Изменяется только разность токов."""
        p = self.prio.copy()
        p[6, 0], p[6, self.eye.spokes // 2] = 2. + delta, 2. - delta
        p = np.roll(p, spoke, axis=1)
        sight = SimpleNamespace(gaze=(0., 0.), seen=p > 0, ecc=self.eye.ecc_of(), alpha=self.eye.alpha)
        own = dict(turn=(0., 0.), neck=None, step_s=MOMENT_S, ahead=0.)
        g = Gaze()
        g.eye = sight.gaze
        if field is not None:
            g.held = g.eye
        with patch.object(g, "_inhibition", return_value=p * 0), \
                patch("vision.colliculus.saccade_field", return_value=(p, p * 0)):
            g.next(dict(sight=sight, field=field), None, None, None, None, None, None, own, MOMENT_S)
        return np.asarray(g.now(own["turn"], False, MOMENT_S)[0])

    def test_only_the_locally_explained_part_of_a_familiar_view_subsides(self):
        local = np.ones_like(self.prio)
        local[6, 0] = 0.
        field = SimpleNamespace(held_shift=lambda: (0., 0.), unabsorbed=1., unexplained=local, magno=1.)
        np.testing.assert_allclose(self.transfer(0., field=field), 0., atol=1e-14)
        field.unabsorbed = 0.
        left = self.transfer(0., field=field)
        self.assertLess(left[0], 0.)
        field.unexplained = np.roll(local, self.eye.spokes // 2, axis=1)
        np.testing.assert_allclose(self.transfer(0., field=field), -left, atol=1e-14)
        field.magno = 0.
        field.unexplained = local * 0.
        self.assertGreater(self.transfer(.25, field=field)[0], 0.)

    def test_tie_has_no_index_bias_and_weak_imbalance_moves_continuously(self):
        np.testing.assert_allclose(self.transfer(0.), 0., atol=1e-14)
        tiny = self.transfer(1e-7)
        self.assertGreater(tiny[0], 0.)
        self.assertLess(tiny[0], self.radius * 1e-5)
        np.testing.assert_allclose(self.transfer(-1e-7), -tiny, atol=1e-14)
        np.testing.assert_allclose(self.transfer(2e-7), 2 * tiny, atol=1e-14)

    def test_stronger_peak_enters_fovea_despite_dense_dim_centre(self):
        # Три центральных кольца содержат 78 слабых клеток. Сумма без
        # учёта площади клеток увела бы глаз в пустоту между источниками.
        self.prio[:3, :] = .9
        for spoke in (0, 3, 8):
            theta = self.eye.alpha[spoke]
            peak = self.radius * np.array([np.cos(theta), np.sin(theta)])
            with self.subTest(spoke=spoke):
                self.assertLess(np.linalg.norm(self.transfer(.8, spoke) - peak), self.eye.thf)
                self.assertLess(np.linalg.norm(self.transfer(-.8, spoke) + peak), self.eye.thf)
