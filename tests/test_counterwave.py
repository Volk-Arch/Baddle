"""Обратный ход должен объяснять данные за пределами самого узла."""
from unittest import TestCase

import numpy as np

from house.device import torch_device
from memory.field import BeliefCore, GRAIN_S, THING, WORD


class CounterwaveTests(TestCase):
    def setUp(self):
        bc = self.bc = BeliefCore(512, k_bonds=16)
        self.ph = np.random.default_rng(2).uniform(0, 2*np.pi, (11, bc.n))
        self.z = [bc._z(x) for x in self.ph]

    def teach(self):
        bc = self.bc
        for _ in range(5):
            for i in range(0, 8, 2):
                t = bc.lived_to
                bc.input(THING, self.ph[i], t, t+.24, key=f"вещь:{i}")
                bc.input(WORD, self.ph[i+1], t, t+.24)
                bc.live_to(t+.24)
        bc.wake_at(0)

    def test_no_local_return_even_with_strong_memory(self):
        torch, _ = torch_device()
        bc = self.bc
        bc._bond_write(bc._MA_tot, self.z[0], self.z[1])
        x = torch.zeros_like(bc.H)
        x[0] = 1j
        r, cause, e = bc.counterwave(x)
        torch.testing.assert_close(e, x)
        self.assertFalse(bool(cause.any()))
        self.assertTrue(bc._bond_read_back(bc._MA_tot, r).norm() > 0)

    def test_sparse_return_matches_off_diagonal_operator(self):
        torch, _ = torch_device()
        bc = self.bc
        for i in range(0, 8, 2):
            bc._bond_write(bc._MA_tot, self.z[i], self.z[i+1])
        M = bc._MA_tot
        # Плотная матрица нужна лишь независимой проверке малого кристалла.
        A = M.new_zeros(bc.n, bc.n)
        A.scatter_(1, bc._lat.nbr, M / bc._lat.k)
        K = A @ A.mH
        K.fill_diagonal_(0)
        r, cause, e = bc.counterwave(self.z[1])
        y = K @ r
        gain = (torch.vdot(y, r).real / torch.vdot(y, y).real).clamp(0, 1)
        torch.testing.assert_close(cause, gain * (A.mH @ r))
        torch.testing.assert_close(e, r - gain * y)
        self.assertLess(float(e.norm()), float(r.norm()))

    def test_partial_explanation_moves_response_to_missing_source(self):
        torch, _ = torch_device()
        self.teach()
        bc = self.bc
        memory, H = bc._MA_tot.clone(), bc.H.clone()
        tags = torch.stack([bc._lat.hop(z) for z in self.z[:8:2]])
        both = self.z[1] + self.z[3]
        for present in (0, 1):
            prediction = bc._bond_read(bc._MA_tot, self.z[2*present])
            r, cause, e = bc.counterwave(both, prediction)
            self.assertEqual(int((tags @ cause.conj()).real.argmax()), 1-present)
            self.assertLess(float(e.norm()), float(r.norm()))
            self.assertLess(float(r.norm()), float(both.norm()))
        self.assertTrue(bc._MA_tot.equal(memory))
        self.assertTrue(bc.H.equal(H))
        self.assertFalse(bc._labels)

    def test_direction_and_cut(self):
        bc = self.bc
        z = self.z[1]
        bc._bond_write(bc._MA_tot, self.z[0], z)
        for prediction in (z, 2*z):
            r, cause, e = bc.counterwave(z, prediction)
            self.assertLess(float(r.norm() + cause.norm() + e.norm()), 1e-4)
        r, _, e = bc.counterwave(z, -z)
        self.assertTrue(r.equal(z))
        self.assertLess(float(e.norm()), float(r.norm()))
        bc._MA_tot.zero_()
        r, cause, e = bc.counterwave(z)
        self.assertTrue(e.equal(z))
        self.assertFalse(bool(cause.any()))

    def test_attention_uses_explained_fraction_before_writing(self):
        torch, _ = torch_device()
        bc = self.bc
        z, y = self.z[:2]
        bc.incident(z, 1.)
        bc.incident(y, 1.)
        bc.live_to(GRAIN_S)
        self.assertTrue(bool(bc.MA[0].any()))
        self.assertFalse(bool(bc._forecast.any()))
        bc.wake_at(0)
        self.teach()
        for signal in (self.z[1], self.z[-1]):
            prediction = bc._residual(signal, bc._bond_read(bc._MA_tot, signal))
            r, _, e = bc.counterwave(signal, prediction)
            work = (r.norm().square() - e.norm().square()).clamp_min(0)
            bc.incident(signal, 1.)
            bc.live_to(bc.lived_to + GRAIN_S)
            torch.testing.assert_close(bc._forecast.norm().square() / prediction.norm().square(),
                                       work / signal.norm().square(), atol=1e-6, rtol=1e-5)

    def test_hidden_half_and_silence(self):
        self.teach()
        bc = self.bc

        def recovered(z):
            x = z.clone()
            x[::2] = 0
            r, _, e = bc.counterwave(x)
            hidden = z[::2]
            return float(1 - (hidden - (r-e)[::2]).norm().square() / hidden.norm().square())
        self.assertGreater(recovered(self.z[1]), .05)
        self.assertLess(recovered(self.z[-1]), .02)
        for wave in bc.counterwave(self.z[0]*0):
            self.assertFalse(bool(wave.any()))
