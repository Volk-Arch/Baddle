"""Разные часы, один фазовый ход. Никаких реальных файлов пользователя."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from house.device import torch_device
from memory.crystal import lattice
from memory.field import BeliefCore, GRAIN_S, PLACE, THING, WORD
from memory.night import DAY_S, Night
from memory.perirhinal import Familiarity
from memory.things import ThingFloor
from memory.timewaves import BODY_RATES, observe, phase, view_power, week_seconds


def image(points, angle):
    """Ортографическая проекция 3D облака с мягкими пятнами разной яркости."""
    x, y = np.mgrid[-1:1:24j, -1:1:24j]
    u, v, d, w = points.T
    a = np.radians(angle)
    j = u * np.cos(a) + d * np.sin(a)
    gray = (np.exp(-((x[..., None]-j)**2 + (y[..., None]-v)**2) / .035) * w).sum(-1)
    return gray.ravel()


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

    def test_local_rate_and_motion_of_one_field(self):
        torch, _ = torch_device()
        lat = lattice(512, 16)
        rate = lat.local_rate()
        rows = torch.stack((rate.argmin(), rate.argmax()))
        impulses = torch.zeros((2, lat.n), device=rows.device, dtype=torch.complex128)
        impulses[0, rows[0]] = impulses[1, rows[1]] = 1
        torch.testing.assert_close(lat.velocity(impulses).norm(dim=1), rate[rows].double())
        self.assertLess(rate.min().item(), rate.max().item())
        # Производная в том же состоянии, без второго поля и выбора времени запуска.
        dt = .001
        tiny = lattice(512, 16, dt=dt)
        slope = (tiny.step(impulses) - tiny.step(impulses, backward=True)) / (2*dt)
        torch.testing.assert_close(slope, lat.velocity(impulses), atol=1e-6, rtol=1e-5)

    def test_new_pulse_cannot_supply_its_own_slope(self):
        torch, _ = torch_device()
        bc = BeliefCore(512, k_bonds=16)
        lat = bc._lat
        ports = torch.stack([bc._z(a) for a in np.random.default_rng(17).uniform(0, 2*np.pi, (12, bc.n))])
        old, new = ports[7], ports[3]
        h = old
        for _ in range(32):
            h = lat.step(h)
        for gain in (.25, 1., 2.):
            field = h + gain*new
            slope = (ports.conj() @ lat.velocity(field)).real / bc.n
            torch.testing.assert_close(slope[3], (new.conj() @ lat.velocity(h)).real / bc.n)
            first = slope.argmin()
            self.assertEqual(int(first), 7)
            residue = bc._residual(ports[first], field)
            self.assertEqual(int((ports.conj() @ residue).real.argmax()), 3)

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


def roundtrip(bc):
    from house.bundle import _pack_binary, _unpack_binary
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "view.baddle"
        with path.open("wb") as f:
            _pack_binary({"soul": {"belief_core": bc.to_dict()}, "hearing": {"codes": {}}}, f)
        return BeliefCore.from_dict(_unpack_binary(path)["soul"]["belief_core"])


class FixationTests(TestCase):
    def test_background_has_one_vote_per_fixation(self):
        torch, _ = torch_device()
        # Единичные контрасты с нулевым общим уровнем.
        a, b, c = (np.eye(3) - 1/3) * np.sqrt(1.5)
        eye = Familiarity()
        eye.code(a, dt=.1)
        for _ in range(8):
            eye.code(a, continuing=True, dt=.1)
        x = eye.code(b, continuing=True, dt=.3)
        torch.testing.assert_close(x, torch.as_tensor(b, device=x.device))
        self.assertEqual(eye.to_dict()["n"], 1)
        np.testing.assert_allclose(eye.to_dict()["mean"], .75*a + .25*b)
        eye.code(c)
        np.testing.assert_allclose(eye.to_dict()["mean"], .375*a + .125*b + .5*c)
        restored = Familiarity()
        restored.restore(eye.to_dict())
        torch.testing.assert_close(restored.code(b, continuing=True), eye.code(b))

    def test_change_of_level_and_gain_preserves_the_observed_history(self):
        torch, _ = torch_device()
        first, shifted = Familiarity(), Familiarity()
        views = np.random.default_rng(5).normal(size=(12, 64))
        for i, v in enumerate(views):
            x = first.code(v, continuing=i % 3 != 0)
            y = shifted.code((i+1)*v - 7*i, continuing=i % 3 != 0)
            torch.testing.assert_close(x, y)
        shifted.restore(shifted.to_dict())
        torch.testing.assert_close(first.codes(views), shifted.codes(3*views+12))

    def test_missing_or_uniform_view_has_no_contrast(self):
        bc = BeliefCore(512, k_bonds=16)
        floor = ThingFloor(SimpleNamespace(substrate=SimpleNamespace(belief_core=bc)))
        for v in (None, np.empty(0), np.zeros(8), np.full(8, 2.)):
            self.assertIsNone(floor.moment(v, (0., 0.), True, np.zeros_like))
        self.assertEqual(bc._m, 0)
        self.assertEqual(floor.cortex.to_dict()["n"], 0)

    def test_repeated_fixations_keep_the_direction_of_a_constant_view(self):
        torch, _ = torch_device()
        for v in (np.eye(3)[0], np.random.default_rng(10).standard_normal(4096)):
            eye = Familiarity()
            original = eye.code(v)
            for _ in range(4):
                x = eye.code(v)
                torch.testing.assert_close(x / x.norm(), original)
                probe, = eye.codes([v])
                torch.testing.assert_close(probe / probe.norm(), original)

    def test_live_exposure_survives_roundtrip_without_a_second_copy(self):
        torch, _ = torch_device()
        bc = BeliefCore(512, k_bonds=16)
        key = bc.input(THING, np.arange(bc.n, dtype=float), 0., .09)
        bc.live_to(.09)
        restored = roundtrip(bc)
        self.assertNotIn("episodes", restored.to_dict())
        torch.testing.assert_close(restored._views[restored._r(key)][1], bc._views[bc._r(key)][1],
                                   atol=.0001, rtol=.001)

    def test_place_reads_solid_angle_and_returns_error_to_the_eye(self):
        from memory.places import PlaceFloor, layout
        from vision.eye import ORIENTS, RINGS, SPOKES, default_eye
        amp = np.zeros((RINGS, SPOKES, ORIENTS))
        back = np.arange(RINGS * SPOKES).reshape(RINGS, SPOKES)
        head = SimpleNamespace(amp=amp, hue=np.zeros_like(back, complex), back=back)
        # Обе детали внутри узкого кадра, на разных кольцах.
        amp[2, 0, 0] = amp[5, 0, 0] = 1.
        head.hue[2, 0] = head.hue[5, 0] = 1j
        want = layout(head)
        self.assertEqual(want.size, PlaceFloor.layout_width())
        area = default_eye().area()
        for channel in (want[:amp.size].reshape(amp.shape)[:, 0, 0], want[-back.size:].reshape(back.shape)[:, 0]):
            self.assertGreater(channel[2], 0.)
            self.assertAlmostEqual((channel[5] / channel[2])**2, area[5] / area[2])
        amp *= 2
        np.testing.assert_allclose(PlaceFloor.mismatch(head, want), 0., atol=1e-12)
        amp[5, 0, :2] = (0., 2.)
        back[3, 1], back[5, 0] = back[5, 0], -1
        error = np.zeros_like(back, float)
        error[3, 1] = 4.
        np.testing.assert_allclose(PlaceFloor.mismatch(head, want), error, atol=1e-12)

    def test_surround_predicts_hidden_center_after_sleep(self):
        # По кругу четыре вида. Напротив те же соседи в обратном порядке.
        bc = BeliefCore(512, k_bonds=16)
        rng = np.random.default_rng(72)
        views = rng.standard_normal((4, 64))
        centers = bc.project_rows(views).cpu().numpy()

        def surround(i):
            return bc.project(np.concatenate([views[(i-1) % 4], views[(i+1) % 4]]))

        for i, center in enumerate(centers):
            t = bc.lived_to
            bc.input(PLACE, surround(i), t, t+.18)
            bc.input(THING, center, t, t+.18)
            bc.live_to(t+.18)
        bc.wake_at(0, slept=28800)
        bc._sweep()
        bc = roundtrip(bc)
        self.assertFalse(bool((bc.area == THING).any()))

        def read(layout):
            bc.wake_at(0)
            bc.input(PLACE, layout, 0, GRAIN_S)
            bc.live_to(GRAIN_S)
            return bc.orient(centers)

        for i in range(4):
            weights = read(surround(i))
            self.assertGreater(weights[i], max(np.delete(weights, i)))
        bc.MA.zero_()
        bc._refresh()
        np.testing.assert_allclose(read(surround(0)), 1.)

    def test_two_nights_without_a_visual_address_or_replay(self):
        bc = BeliefCore(512, k_bonds=16)
        view, voice, foreign = np.random.default_rng(37).random((3, bc.n)) * 6
        key = bc.input(THING, view, 0, .30)
        word = bc.input(WORD, voice, 0, .30)
        bc.live_to(.30)
        bc.wake_at(0)
        bc._sweep()
        for _ in range(2):
            bc.wake_at(0, slept=28800)
            bc = roundtrip(bc)
            self.assertNotIn(key, bc)
            self.assertFalse(bc._views)
            self.assertNotIn("crystal_views", bc.to_dict())
            self.assertEqual(bc.now().name_for(view)[::2], (word, True))
            self.assertIsNone(bc.now().name_for(foreign)[0])
            self.assertEqual(list(bc._row), [word])
        bc.MA.zero_()
        bc._refresh()
        self.assertIsNone(bc.now().name_for(view)[0])

    def test_stationary_view_is_familiar_without_proving_a_turn_or_a_name(self):
        bc = BeliefCore(2048, k_bonds=32)
        bc._use_labels = False
        view, other = np.random.default_rng(73).uniform(0, 2*np.pi, (2, bc.n))
        bc.input(THING, view, 0, .30)
        bc.live_to(.30)
        self.assertLess(bc.now().view_familiarity(), .1)
        bc.wake_at(0, slept=28800)
        bc._sweep()
        bc = roundtrip(bc)
        self.assertIsNone(bc.now().view_familiarity())
        key, familiar, same = bc.explain(THING, view)
        self.assertIsNone(key)
        self.assertGreater(familiar, .9)
        self.assertFalse(same)
        self.assertLess(bc.explain(THING, other)[1], .1)
        self.assertIsNone(bc.now().name_for(view)[0])
        bc.input(THING, view, 0, .30)
        self.assertGreater(bc.now().view_familiarity(), .9)

    def test_unlabelled_turn_survives_without_an_episode(self):
        bc = BeliefCore(2048, k_bonds=32)
        rng = np.random.default_rng(18)
        a, b = rng.uniform(-.70, .70, (2, 24, 4))
        b[:12] = a[:12]
        rt = SimpleNamespace(substrate=SimpleNamespace(belief_core=bc), _frame_dt=.09)
        floor = ThingFloor(rt)
        for i, angle in enumerate(range(-40, 41, 10)):
            rt._clock = bc.lived_to
            k = floor.moment((1+i) * image(a, angle) + 10*i, (0., 0.), i == 0, np.zeros_like)
            bc.live_to(rt._clock + rt._frame_dt)
        self.assertEqual(floor.cortex.to_dict()["n"], 1)
        own, other = bc.project_rows(floor.cortex.codes([image(a, 15) - 20, image(b, 15) - 20]))
        for _ in range(40):
            bc.input(WORD, rng.random(bc.n)*6, bc.lived_to, bc.lived_to+.30)
            bc.live_to(bc.lived_to+.30)
            if k not in bc:
                break
        self.assertNotIn(k, bc)
        self.assertFalse(bc._views)
        self.assertNotIn("episodes", bc.to_dict())
        restored = roundtrip(bc)
        restored.wake_at(0, slept=28800)
        key, _, same = restored.explain(THING, own)
        self.assertIsNone(key)
        self.assertTrue(same)
        self.assertFalse(restored.explain(THING, other)[2])
        self.assertFalse(restored.explain(THING, -restored._cue(own))[2])
        restored.MK.zero_()
        restored._refresh()
        self.assertFalse(restored.explain(THING, own)[2])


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
        self.sibling = b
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
        self.assertNotIn(bc._r(self.key), bc._views)
        bc.MK.zero_()
        bc._refresh()
        self.assertEqual(bc.now().name_of(k)[::2], (self.word, False))

    def test_two_familiar_turns_only_one_named(self):
        bc = self.bc
        bc.wake_at(0)
        bc._sweep()
        for i, angle in enumerate(range(-40, 41, 10)):
            t = bc.lived_to
            bc.input(THING, bc.project(image(self.sibling, angle)), t, t + .09, onset=i == 0)
            bc.live_to(t + .09)
        # Живой сосед не получает адрес ранее увиденной вещи.
        self.assertEqual(bc.explain(THING, self.new)[::2], (None, True))
        bc.wake_at(0)
        bc._sweep()
        bc = roundtrip(bc)
        self.assertTrue(bc.explain(THING, self.other)[2])
        self.assertEqual(bc.now().name_for(self.new)[::2], (self.word, True))
        self.assertEqual(bc.now().name_for(self.other)[::2], (self.word, False))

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
        t = bc.lived_to + GRAIN_S
        bc.input(THING, self.other, t, t + GRAIN_S, key=self.key, replay=True)
        bc.live_to(t + GRAIN_S)
        self.assertNotIn(r, bc._views)
        self.assertGreater(bc._motion_return(bc._cue(self.new)), .5)
        t = bc.lived_to + GRAIN_S
        bc.input(THING, self.new, t, t + GRAIN_S, key=self.key)
        bc.live_to(t + GRAIN_S)
        self.assertEqual(bc._views[r][0], GRAIN_S)

    def test_local_exchange_remembers_order_and_spares_quadrature(self):
        torch, _ = torch_device()
        bc = self.bc
        r = bc._r(self.key)
        dt, modes = bc._views[r]

        def encounter(phase):
            bc._views[r] = dt, phase * modes
            bc._fold_views([r])
            return bc._MK_tot.clone()

        bc.MK.zero_()
        bc._refresh()
        first = encounter(1)
        self.assertGreater(bc._motion_return(bc._cue(self.new)), .5)
        torch.testing.assert_close(encounter(1), first)
        # Разная предыстория в разных узлах. Одна общая проекция её не вычтет.
        bc.MK[0, ::2] = 1j * first[::2]
        bc.MK[0, 1::2] = (2 + 1j) * first[1::2]
        bc._refresh()
        torch.testing.assert_close(encounter(1), (1 + 1j) * first)
        torch.testing.assert_close(encounter(-1), (-1 + 1j) * first)
        torch.testing.assert_close(encounter(1), (1 + 1j) * first)
        torch.testing.assert_close(bc._water(bc.MK), bc._MK_tot)

    def test_adjoint_measures_change_under_a_shift_of_visual_frame(self):
        # Вход поворачивается на d, сравниваемый с ним квадрат фазы — на 2d.
        bc = self.bc
        bc.wake_at(0, slept=28800)
        bc._sweep()
        z = bc._cue(self.new)
        d = (z.conj() * bc._cue(self.other)).angle()
        y = bc._read_hop(bc._MK_tot, z)
        back = bc._bond_read_back(bc._MK_tot, z.square())
        score = (z.conj() @ back).real / bc.n
        self.assertAlmostEqual(float(score), bc._motion_return(z), places=5)
        slope = (2*z.conj().square()*y + z.conj()*back).imag @ d / bc.n
        turn = (1j * .001 * d).exp()
        change = bc._motion_return(z * turn) - bc._motion_return(z * turn.conj())
        self.assertAlmostEqual(float(slope), change / .002, delta=3e-4)

    def test_motion_in_bonds_needs_no_rows_and_distinguishes_order(self):
        for indices, expected in ((range(9), True), (range(8, -1, -1), True), ([0, 8, 1, 7, 2, 6, 3, 5, 4], False)):
            bc = BeliefCore(2048, k_bonds=32)
            for j, i in enumerate(indices):
                t = bc.lived_to
                bc.input(THING, self.views[i].angle().cpu().numpy(), t, t + .09, onset=j == 0)
                bc.live_to(t + .09)
            bc.wake_at(0)
            bc._sweep()
            bc = roundtrip(bc)
            self.assertEqual(bc._m, 0)
            self.assertFalse(bc._views)
            self.assertEqual(bc.explain(THING, self.new)[2], expected)
            self.assertFalse(bc.explain(THING, self.other)[2])

    def test_view_survives_binary_bundle_and_releases_slot(self):
        self.bc.wake_at(0, slept=8*3600)
        restored = roundtrip(self.bc)
        self.assertTrue(restored.explain(THING, self.new)[2])
        self.assertFalse(restored.explain(THING, self.other)[2])
        r = restored._r(self.key)
        restored._release([r])
        self.assertNotIn(r, restored._views)
