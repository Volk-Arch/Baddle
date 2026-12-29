"""A pair of cochleae, one energy budget and one arrival time per grain."""
from unittest import TestCase

import numpy as np
import torch

from hearing.cochlea import SR
from hearing.stream import SoundStream, _interaural
from memory.core import GRAIN_S
from memory.crystal import EAR
from memory.field import BeliefCore


class BinauralTests(TestCase):
    def setUp(self):
        self.b = BeliefCore(512, k_bonds=16)
        self.t = np.arange(3 * SR//10) / SR

    def test_exchange_reverses_odd_current_and_preserves_total_power(self):
        rng = np.random.default_rng(17)
        l, r = rng.normal(size=(2, 32)) + 1j*rng.normal(size=(2, 32))
        l[0] = r[0] = 0.
        mid, side = (l+r)/2, (l-r)/2
        rms, even, odd = _interaural(mid, side)
        np.testing.assert_allclose(rms**2, (abs(l)**2 + abs(r)**2)/2)
        np.testing.assert_allclose(even**2 + abs(odd)**2, rms**2)
        np.testing.assert_allclose(rms * even, (l*r.conj()).real, atol=1e-14)
        np.testing.assert_allclose(rms * odd.real, (abs(l)**2 - abs(r)**2)/2, atol=1e-14)
        np.testing.assert_allclose(rms * odd.imag, (l*r.conj()).imag, atol=1e-14)
        np.testing.assert_allclose(_interaural(mid, -side), (rms, even, -odd))
        np.testing.assert_allclose(_interaural(1j*mid, 1j*side), (rms, even, odd))

    def test_quiet_filter_tail_stays_finite(self):
        tiny = np.finfo(float).tiny / 100
        tail = np.array([0., tiny, 1j*tiny, (1+1j)*tiny])
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            rms, even, odd = _interaural(tail, 1j*tail)
        self.assertTrue(np.isfinite((rms, even, odd)).all())
        np.testing.assert_allclose(odd.imag / tiny, rms / tiny, atol=1e-12)

    def test_paired_light_after_sleep_depends_on_experience(self):
        from scripts.ear_eye import TONES, eyes, measure
        # Both crystals hear the exact same PCM in the same order.
        # Only the simultaneous retinal waves are exchanged.
        rows = [r for r in measure(0, eyes(), continuous=True)
                if r["stimulus"] == TONES[0] and r["side"] and not r["cut"] and r["grain"] == 0]
        for side in (-1, 1):
            responses = {r["mapping"]: r for r in rows if r["side"] == side}
            blank = responses[0]
            for mapping in (-1, 1):
                recalled = responses[mapping]
                self.assertGreater(recalled["margin"], abs(blank["left"] - blank["right"]))
                self.assertGreater(max(recalled["left"], recalled["right"]), 0.)

    def test_mono_dual_mono_and_antiphase(self):
        x = .25*np.sin(2*np.pi*720*self.t)
        mono = SoundStream(self.b).feed(x)
        same = SoundStream(self.b).feed(np.column_stack((x, x)))
        opposite = SoundStream(self.b).feed(np.column_stack((x, -x)))
        for (z, a), (s, b), (_, c) in zip(mono, same, opposite, strict=True):
            torch.testing.assert_close(z, s)
            self.assertEqual(a, b)
            self.assertAlmostEqual(a, c)
        self.assertGreater(float((opposite[-1][0] - mono[-1][0]).norm()), 0.)

    def test_a_late_sound_cannot_light_an_ear_in_advance(self):
        l = np.r_[np.zeros_like(self.t), np.sin(2*np.pi*900*self.t)]
        grains = SoundStream(self.b).feed(np.column_stack((l, np.zeros_like(l))))
        self.assertFalse(any(z.any() or a for z, a in grains[:10]))
        self.assertTrue(grains[10][0].any())
        self.assertGreater(grains[10][1], 0.)

    def test_one_contact_per_grain_across_room_exposures(self):
        pcm = np.random.default_rng(7).uniform(-.15, .15, (len(self.t), 2))
        expected = SoundStream(self.b).feed(pcm)
        ear, actual, currents = SoundStream(self.b), [], []
        for i, part in enumerate(np.split(pcm, 3)):
            waves, _ = ear.listen(part, window=(i/10, (i+1)/10), currents=currents)
            actual.extend(waves)
        self.assertEqual((ear.frames, len(actual), len(currents)), (30, 10, 10))
        for (z, a), (s, b) in zip(expected, actual, strict=True):
            torch.testing.assert_close(z, s, atol=1e-6, rtol=1e-5)
            self.assertAlmostEqual(a, b)

    def test_split_packets_keep_both_filter_tails_and_one_voice(self):
        x = .3*np.sin(2*np.pi*440*self.t)
        pcm = np.column_stack((x, np.r_[np.zeros(7), x[:-7]]))[:-112]
        pcm[:273] = 0.
        whole, parts = SoundStream(self.b), SoundStream(self.b)
        ref, split, actual, closures = [], [], [], []
        grains, marks = whole.listen(pcm, final=True, currents=ref)
        for packet in [pcm[:273, 0], *np.array_split(pcm[273:], 29), []]:
            waves, events = parts.listen(packet, final=not len(packet), currents=split)
            closures.extend((len(actual)+i, z, wav) for i, z, wav in events)
            actual.extend(waves)
        self.assertEqual(len(grains), 10)
        for (z, a), (s, b) in zip(grains, actual, strict=True):
            torch.testing.assert_close(z, s, atol=1e-6, rtol=1e-5)
            self.assertAlmostEqual(a, b)
        torch.testing.assert_close(torch.stack(ref), torch.stack(split), atol=1e-6, rtol=1e-5)
        self.assertEqual(sum(z is not None for _, z, _ in marks), 1)
        for (i, z, wav), (j, s, audio) in zip(marks, closures, strict=True):
            self.assertEqual(i, j)
            self.assertEqual(z is None, s is None)
            if z is not None:
                torch.testing.assert_close(z, s, atol=1e-6, rtol=1e-5)
                np.testing.assert_array_equal(wav, audio)
                np.testing.assert_array_equal(wav[:len(pcm)], pcm.mean(1))

    def test_delay_and_level_keep_their_sign_at_the_terminal_and_in_memory(self):
        band = 8
        ear = SoundStream(self.b)
        hz = ear.cochlea.hz[band]
        x = .25*np.sin(2*np.pi*hz*self.t)
        delayed = .25*np.sin(2*np.pi*hz*(self.t - 7/SR))
        odd = self.b.medium.wire(ear.projection[:, band].conj().sgn(), EAR)
        sites = self.b.medium.sites[EAR]
        for right, axis in ((.25*x, 1.), (delayed, 1j)):
            response = []
            for left, other, sign in ((x, right, 1), (right, x, -1)):
                b = BeliefCore(512, k_bonds=16)
                current = []
                grains, _ = SoundStream(b).listen(np.column_stack((left, other)), currents=current)
                for (wave, a), j in zip(grains, current, strict=True):
                    b.incident(wave, a, fresh=j)
                    b.live_to(b.lived_to + GRAIN_S)
                for base, field in ((odd[sites], b.H[sites]), (b._lat.hop(odd), b.sensory_front())):
                    self.assertGreater(sign * float(torch.vdot(axis * base, field).real), 0.)
                response.append((a, b._ME_tot))
            self.assertEqual(response[0][0], response[1][0])
            self.assertGreater(float((response[0][1]-response[1][1]).norm()), 0.)
