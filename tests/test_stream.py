"""Задержка ребра, причинность и непрерывность входа независимо от транспорта."""
from unittest import TestCase

import numpy as np

from hearing.stream import SoundStream
from house.device import torch_device
from memory.field import BeliefCore, GRAIN_S, THING


class StreamTests(TestCase):
    def setUp(self):
        self.bc = BeliefCore(n_units=512, k_bonds=16)

    def test_retarded_sum(self):
        torch, _ = torch_device()
        lat = self.bc._lat
        wave = torch.ones_like(self.bc.H)
        total = wave.clone()
        front = wave
        for _ in range(self.bc.n):
            front = lat.front(front)
            if not front.any():
                break
            total += front
        else:
            self.fail("Конус не закончился")
        torch.testing.assert_close(total, lat.order(wave))

    def test_packets_prefix_and_silence(self):
        torch, _ = torch_device()
        for rate in (16000, 22050, 44100):
            x = np.random.default_rng(9).normal(size=rate)
            full, parts = SoundStream(self.bc, rate), SoundStream(self.bc, rate)
            a = full.feed(x)
            b = [grain for packet in np.array_split(x, 79) for grain in parts.feed(packet)]
            self.assertEqual((parts.frames, parts.pending.size, len(b)), (100, 0, 33))
            self.assertEqual([w for _, w in a], [w for _, w in b])
            whole = torch.stack([z for z, _ in a])
            split = torch.stack([z for z, _ in b])
            self.assertLess(float((whole - split).norm()), float(whole.norm()) * 1e-5)
            # Будущий звук не зажигает предшествующую тишину.
            cold = SoundStream(self.bc, rate)
            first = cold.feed(np.r_[np.zeros(round(.3*rate)), x])
            self.assertFalse(any(w or z.any() for z, w in first[:10]))
            self.assertTrue(first[10][0].any())

    def test_direction(self):
        torch, _ = torch_device()
        a, b = SoundStream(self.bc), SoundStream(self.bc)
        i, j = self.bc._lat.past[0], self.bc._lat.future[0]
        u, v = torch.zeros_like(a.field), torch.zeros_like(a.field)
        u[i], v[j] = 1, 1
        self.assertFalse(a.interfere(u).any())
        self.assertTrue(a.interfere(v).any())
        self.assertFalse(b.interfere(v).any())
        self.assertFalse(b.interfere(u).any())

    def test_hearing_can_recall_without_word_rows(self):
        bc = self.bc
        views = np.random.default_rng(42).uniform(0, 2*np.pi, (2, bc.n))
        t = np.arange(7940)/22050
        signals = [SoundStream(bc).feed(np.sin(t*2*np.pi*f)*np.hanning(t.size)) for f in (330, 1770)]

        def play(i):
            for wave, strength in signals[i]:
                bc.incident(wave, strength)
                bc.live_to(bc.lived_to + GRAIN_S)

        for _ in range(3):
            for i in range(2):
                start = bc.lived_to
                bc.input(THING, views[i], start, start + len(signals[i])*GRAIN_S, key=f"вещь:{i}")
                play(i)
        for i in range(2):
            bc.wake_at(0)
            play(i)
            weights = bc.tuned(THING, views)
            self.assertGreater(weights[i], weights[1-i])
        self.assertEqual(bc._m, 2)
