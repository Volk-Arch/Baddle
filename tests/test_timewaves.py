"""Разные часы, один фазовый ход. Никаких реальных файлов пользователя."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from house.device import torch_device
from memory.crystal import lattice
from memory.field import BeliefCore, GRAIN_S, THING, WORD
from memory.night import DAY_S, Night
from memory.timewaves import BODY_RATES, observe, phase, view_power, week_seconds
from scripts.bench_turn import image


class TimeTests(TestCase):
    def test_body_reconstructs_week_across_rollovers(self):
        for t in (0, 5399.99, 86400, 3.5*DAY_S, 7*DAY_S-0.02, 700*DAY_S, 117*DAY_S+1):
            self.assertAlmostEqual(week_seconds(phase(BODY_RATES, t)), t % (7*DAY_S), places=6)
        clock = Night(7*DAY_S-0.02)
        for _ in range(200):
            clock.moment(0, True, .03)
        self.assertAlmostEqual(clock.week_s, 5.98)
        clock.entrain(3*DAY_S+10800)
        self.assertTrue(clock.in_night())
        clock.moment(0, True, 9*3600)
        self.assertFalse(clock.in_night())
        self.assertAlmostEqual(clock.week_s, 3.5*DAY_S)

    def test_exposure_is_independent_of_partition(self):
        torch, _ = torch_device()
        wave = torch.tensor([1j, -1, 1], dtype=torch.complex64)
        full = observe(None, wave, 3., .3)
        split = observe(observe(None, wave, 3., .12), wave, 3., .18)
        torch.testing.assert_close(full[1], split[1])
        _, motion = view_power(split, wave, 3.)
        self.assertLess(float(motion), 1e-6)

    def test_static_grain_after_half_precision_storage(self):
        torch, _ = torch_device()
        wave = torch.exp(1j * torch.arange(512))
        dt, modes = observe(None, wave, 3., GRAIN_S)
        loaded = torch.view_as_complex(torch.view_as_real(modes).half().float())
        _, motion = view_power((dt, loaded), wave, 3.)
        self.assertLess(float(motion), 1e-3)

    def test_free_field_composes_and_reverses(self):
        torch, _ = torch_device()
        bc = BeliefCore(512, k_bonds=16)
        x = bc._z(np.arange(bc.n))
        short = bc._lat.step
        long = lattice(bc.n, 16, dt=2*GRAIN_S).step
        torch.testing.assert_close(short(short(x)), long(x))
        torch.testing.assert_close(short(short(x), backward=True), x)

    def test_retarded_fourier_and_adjoint(self):
        torch, _ = torch_device()
        bc = BeliefCore(512, k_bonds=16)
        lat = bc._lat
        x, y = map(bc._z, np.random.default_rng(0).uniform(0, 2*np.pi, (2, bc.n)))
        for rate in (0., .37, -1.9):
            history = [x] + [torch.zeros_like(x)] * (lat.delays[-1]-1)
            total = x.clone()
            for tick in range(1, bc.n+1):
                new = lat.arrive(history)
                history = [new] + history[:-1]
                total += new * phase(-rate, tick)
                if not any(h.any() for h in history):
                    break
            response = lat.order(x, rate=rate)
            torch.testing.assert_close(response, total, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(torch.vdot(response, y),
                                       torch.vdot(x, lat.order(y, True, rate=rate)), atol=2e-5, rtol=2e-5)


class ViewTests(TestCase):
    def setUp(self):
        bc = self.bc = BeliefCore(2048, k_bonds=32)
        bc._use_labels = False
        rng = np.random.default_rng(18)
        a, b = rng.uniform(-.70, .70, (2, 24, 4))
        b[:12] = a[:12]
        steps = np.arange(-40, 41, 10)
        dt = 3 * GRAIN_S
        self.word = bc.input(WORD, rng.uniform(0, 2*np.pi, bc.n), 0, len(steps)*dt)
        for i, angle in enumerate(steps):
            z = bc.project(image(a, angle))
            self.key = bc.input(THING, z, i*dt, (i+1)*dt, onset=i == 0)
            bc.live_to((i+1)*dt)
        self.views = [bc._z(bc.project(image(a, angle))) for angle in steps]
        self.new = bc.project(image(a, 15))
        self.other = bc.project(image(b, 15))

    def test_held_out_view_and_sibling_without_labels(self):
        bc = self.bc
        self.assertTrue(bc.explain(THING, self.new)[2])
        self.assertFalse(bc.explain(THING, self.other)[2])
        k = bc.input(THING, self.new, bc.lived_to, bc.lived_to + GRAIN_S)
        bc.live_to(bc.lived_to + GRAIN_S)
        self.assertEqual(bc.now().name_of(k)[::2], (self.word, True))
        bc._views.clear()
        self.assertFalse(bc.now().name_of(k)[2])

    def test_time_order_matters_but_direction_does_not(self):
        bc = self.bc
        r = bc._r(self.key)
        duration, _ = bc._views[r]
        self.assertAlmostEqual(duration, len(self.views)*3*GRAIN_S)
        for indices, expected in ((range(8, -1, -1), True), ([0, 8, 1, 7, 2, 6, 3, 5, 4], False)):
            trace = None
            for i in indices:
                trace = observe(trace, self.views[i], bc._lat.omega, 3*GRAIN_S)
            bc._views[r] = trace
            self.assertEqual(bc.explain(THING, self.new)[2], expected)

    def test_replay_and_gap_are_not_continuous_motion(self):
        bc = self.bc
        r = bc._r(self.key)
        duration, modes = bc._views[r]
        t = bc.lived_to + GRAIN_S
        bc.input(THING, self.other, t, t + GRAIN_S, key=self.key, replay=True)
        bc.live_to(t + GRAIN_S)
        self.assertEqual(bc._views[r][0], duration)
        self.assertIs(bc._views[r][1], modes)
        t = bc.lived_to + GRAIN_S
        bc.input(THING, self.new, t, t + GRAIN_S, key=self.key)
        bc.live_to(t + GRAIN_S)
        self.assertEqual(bc._views[r][0], GRAIN_S)

    def test_view_survives_binary_bundle_and_releases_slot(self):
        from house.bundle import _pack_binary, _unpack_binary
        bc = self.bc
        bc.wake_at(0, slept=8*3600)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "view.baddle"
            with path.open("wb") as f:
                _pack_binary({"soul": {"belief_core": bc.to_dict()}, "hearing": {"codes": {}}}, f)
            restored = BeliefCore.from_dict(_unpack_binary(path)["soul"]["belief_core"])
        self.assertTrue(restored.explain(THING, self.new)[2])
        self.assertFalse(restored.explain(THING, self.other)[2])
        r = restored._r(self.key)
        restored._release([r])
        self.assertNotIn(r, restored._views)
