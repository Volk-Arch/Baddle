"""Задержка ребра, причинность и непрерывность входа независимо от транспорта."""
from unittest import TestCase

import numpy as np

from hearing.stream import SoundStream
from house.device import torch_device
from memory.field import BeliefCore, GRAIN_S, THING


class AnatomyTests(TestCase):
    def setUp(self):
        from body.anatomy import Anatomy
        from memory.crystal import CrystalBody
        self.body = CrystalBody(5)
        self.organs = Anatomy(self.body)

    def test_contacts_preserve_neighbours_and_do_not_overlap(self):
        a, xyz = self.organs, self.body.xyz
        self.assertEqual(self.body.shadow.shape, xyz.shape)
        self.assertFalse(self.body.shadow.flags.writeable)
        np.testing.assert_allclose((self.body.shadow**2).sum(1), self.body._spatial)
        sites = np.concatenate(list(a.inputs.values()) + list(a.outputs.values()))
        self.assertEqual(len(np.unique(sites)), len(sites))
        ear = a.inputs['ear']
        self.assertTrue((np.diff(a.cochlea.hz) > 0).all())
        for i, j in zip(ear, ear[1:]):
            self.assertTrue(np.any(np.all(self.body.edges == sorted((i, j)), axis=1)))
        np.testing.assert_equal(xyz[ear, 1:], xyz[a.outputs['voice'], 1:])
        np.testing.assert_equal(xyz[a.inputs['eye']][:, [0, 2]], xyz[a.outputs['gaze'], :2])

    def test_retinal_position_phase_and_visibility(self):
        from types import SimpleNamespace
        a = self.organs
        z = np.zeros(a.pixel.shape + (8,), complex)
        seen = np.zeros(a.pixel.shape, bool)
        z[-1, 0, 0], z[-1, 13, 0] = 1j, -1j
        sight = SimpleNamespace(z=z, seen=seen, fine=None)
        seen[-1, 0] = True
        right = a.retina(sight)
        seen[-1, 13] = True
        both = a.retina(sight)
        x = self.body.xyz[a.inputs['eye'], 0]
        self.assertEqual(np.count_nonzero(right), 1)
        self.assertGreater(x[right.imag.argmax()], 0)
        self.assertLess(x[both.imag.argmin()], 0)
        self.assertAlmostEqual(both.sum(), 0)

    def test_foveal_orientation_turns_at_double_angle_and_keeps_periphery(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from vision.eye import ORIENTS, VIEW_PARTS
        a = self.organs
        z = np.zeros((*a.pixel.shape, ORIENTS), complex)
        z[-1, 0, 0] = 1j
        sight = SimpleNamespace(z=z, seen=np.ones(a.pixel.shape, bool), gaze=(0., 0.), fine=None)
        outer = a.retina(sight)
        sight.fine = object()
        modes = np.zeros((np.prod(VIEW_PARTS), ORIENTS))
        self.assertEqual(len(set(a.fovea)), len(modes)+1)
        for k in range(ORIENTS):
            modes[:] = 0
            modes[0, k] = 1
            view = np.r_[modes.ravel(), .2, .3]
            with patch('body.anatomy.view_at', return_value=view[None]):
                got = a.retina(sight)
            expected = outer.copy()
            expected[a.fovea[0]] = np.exp(2j*np.pi*k/ORIENTS) / np.sqrt(ORIENTS)
            expected[a.fovea[-1]] = .2+.3j
            np.testing.assert_allclose(got, expected)

    def test_stepped_surface_and_batched_probe_match_one_physical_source(self):
        from body.anatomy import Anatomy
        from memory.crystal import CrystalBody
        from scripts.bench_stream import body_atlas

        body = CrystalBody(4)
        a = Anatomy(body)
        self.assertGreater(np.ptp(body.xyz[a.inputs['ear'], 0]), 0)
        atlas = body_atlas(extent=4, start=2, duration=14, pulse=(1j, -.5))
        emitted = np.zeros(3)
        for i, name in enumerate(a.outputs):
            def capture(t, k, z, row=i):
                emitted[row] += abs(z)**2
            a.outlet(name, capture)
        while body._head[0] < 2:
            next(body)
        site, = a.inputs['heart']
        body.connect(site, (1j, -.5))
        power = np.zeros(len(body.xyz))
        last = np.full_like(power, 2)
        while body._head[0] < 16:
            t, i = body._head
            power[i] += (t-last[i])*abs(body.read(i))**2
            last[i] = t
            next(body)
        power += (16-last)*abs(body.read())**2
        np.testing.assert_allclose(atlas.incoming[-1], power, atol=1e-14)
        np.testing.assert_allclose(atlas.outgoing[:, site], emitted, atol=1e-14)

    def test_each_contact_takes_each_impulse_once_on_its_own_clock(self):
        rows = np.arange(18).reshape(6, 3) + 1j
        self.organs.drive('balance', iter(rows), start=1., period=.25)
        f, g, h = [self.body._sources[i] for i in self.organs.inputs['balance']]
        self.assertEqual(f(.5), 0)
        self.assertEqual(g(1), rows[0, 1])
        self.assertEqual(g(1.1), 0)
        self.assertEqual(f(1.5), rows[:3, 0].sum())
        self.assertEqual(g(3), rows[1:, 1].sum())
        self.assertEqual(f(4), rows[3:, 0].sum())
        self.assertEqual(h(5), rows[:, 2].sum())
        self.assertRaises(StopIteration, h, 6)

    def test_untimed_scene_follows_contact_events_even_after_relabelling_time(self):
        a = self.organs
        rows = np.arange(12).reshape(3, 4) + 1j
        for stamps in ((0., .1, 25.), (4., 200., 201.)):
            a.drive(('balance', 'heart'), iter(rows))
            sites = np.r_[a.inputs['balance'], a.inputs['heart']]
            x, y, z, heart = [self.body._sources[i] for i in sites]
            first, second, third = stamps
            self.assertEqual(heart(first), rows[0, 3])
            self.assertEqual(x(first), rows[0, 0])
            self.assertEqual(y(second), rows[:2, 1].sum())
            self.assertEqual(heart(second), rows[1, 3])
            self.assertEqual(z(third), rows[:, 2].sum())
            self.assertEqual(x(third), rows[1:, 0].sum())
            self.assertRaises(StopIteration, x, third + 1)

    def test_cochlea_packet_boundaries_are_inaudible_at_all_outlets(self):
        from body.anatomy import Anatomy
        from memory.crystal import CrystalBody

        def run(packets):
            body = CrystalBody(5)
            a = Anatomy(body)
            a.hear(packets)
            values = {key: np.zeros(len(sites)) for key, sites in a.outputs.items()}
            for key, energy in values.items():
                def collect(t, k, z, dest=energy):
                    dest[k] += abs(z)**2
                a.outlet(key, collect)
            body.advance(64)
            self.assertFalse(body._sources)
            self.assertTrue(all(np.all(y > 0) for y in values.values()))
            return np.concatenate([body.read(), *values.values()])

        x = np.sin(np.arange(32))
        np.testing.assert_equal(run([x]), run([x[:3], [], x[3:19], x[19:]]))

    def test_high_tone_survives_in_its_own_carrier_frame(self):
        from hearing.stream import Cochlea
        from house.laws import BODY_HZ
        for sr in (8000, 22050, 48000):
            ear = Cochlea(sr)
            t = np.arange(sr//10) / sr
            drive = np.empty((BODY_HZ//10, len(ear.hz)), complex)
            list(ear.bands(np.sin(2*np.pi*ear.hz[-1]*t), drive))
            steady = abs(drive[len(drive)//2:].mean(0))
            self.assertEqual(steady.argmax(), len(ear.hz)-1)
            self.assertGreater(steady[-1], .45)

    def test_open_body_accounts_for_every_emission_even_within_one_ms(self):
        from body.anatomy import BodyStream
        a = BodyStream()
        a.body.push(a.inputs['ear'][0], 1j)
        a.advance(.400)
        emitted = sum(a.window(k, energy=True).sum() for k in a.outputs)
        balance = a.body.energy()
        self.assertAlmostEqual(sum(balance.values()) + emitted, 1.)
        self.assertGreater(balance['trapped'], 0.)
        self.assertGreater(abs(a.movement(.1)).max(), 0.)
        before = a.body.snapshot()
        self.assertGreater(abs(a.voice()[1]).max(), 0.)
        self.assertEqual(before, a.body.snapshot())
        a.advance(.8)
        self.assertAlmostEqual(a.body.energy()['trapped'], balance['trapped'])

    def test_opposite_waves_on_identical_routes_cannot_reach_the_outputs(self):
        from memory.crystal import CrystalBody
        from body.anatomy import Anatomy
        body = CrystalBody(5, probes=3)
        ports = Anatomy(body)
        heard = []
        for site in np.concatenate(list(ports.outputs.values())):
            body.outlet(site, lambda t, z: heard.append(z.copy()))
        ear = ports.inputs['ear'][0]
        body.push(ear, [1., 1., 0.])
        body.advance(128.)
        heard.clear()
        # Вторая копия теряет только разность лучей с одинаковым будущим.
        a, b = np.split(body.flight, 2)
        x, y = np.split(body._dst, 2)
        t, u = np.split(body._sent, 2)
        same = (x == y) & (t == u)
        self.assertGreater(np.linalg.norm(a[same, 1]-b[same, 1]), .1)
        a[same, 1] = b[same, 1] = (a[same, 1]+b[same, 1])/2
        body.push(ports.inputs['eye'][0], [1., 1., 0.])
        body.advance(400.)
        body.push(ear, [0., 0., 1.])
        body.advance(800.)
        first, second, late = np.array(heard).T
        self.assertGreater(abs(late).max(), 0.)
        np.testing.assert_allclose(first, second, rtol=0, atol=1e-14)
        np.testing.assert_equal(a[same, 2], b[same, 2])

    def test_overlapping_voice_windows_keep_carrier_phase(self):
        from body.anatomy import BodyStream
        a = BodyStream()
        a.advance(.2)
        a.body.push(a.inputs['ear'][4], 1j)
        a.advance(.6)
        sr, first = a.voice()
        a.advance(.8)
        _, second = a.voice()
        trim = sr // 20
        self.assertGreater(np.linalg.norm(first), 0)
        np.testing.assert_allclose(first[sr//5 + trim:-trim], second[trim:-sr//5-trim], atol=1e-7)

    def test_delayed_signals_cancel_at_the_boundary_without_replaying_any_future(self):
        from body.anatomy import BodyStream
        a = BodyStream()
        x = np.ones((32, 24), complex)
        a.sound(x)
        a.sound(-x)
        a.advance(.050)
        self.assertEqual(sum(a.body.energy().values()), 0)
        a.sense(dict(g_lat=1., g_lon=-1., gravity=10.), True)
        a.advance(.0713)
        a.body.push(a.inputs['heart'], 1.)
        b = BodyStream.from_snapshot(a.snapshot())
        for t in (.073, .100, .250):
            a.advance(t)
            b.advance(t)
            self.assertEqual(a.body.time, b.body.time)
            self.assertEqual(a.body.snapshot(), b.body.snapshot())
            for name in a.outputs:
                np.testing.assert_equal(a.window(name, .001), b.window(name, .001))


class OrderTests(TestCase):
    def test_clock_counts_open_diamonds_without_moving_the_body(self):
        from itertools import islice
        from memory.crystal import CrystalBody, crystal, proper_ticks
        for r in (1.3, 1.5):
            body = CrystalBody(2, radius=r)
            body.advance(3.)
            before = body.time, body.snapshot()
            events = crystal([(0., 24.)] + [(-2., 2.)]*3, r)
            rho = np.pi**2 * r**4 / 50
            for site in (body.contact(0, 0, 0), body.contact(2, 1, 1)):
                visits = np.flatnonzero((events[:, 1:] == body.xyz[site]).all(1))
                for span in (1, 4):
                    ids = visits[::span]
                    self.assertGreater(len(ids), 1)
                    t, tau = np.array(list(islice(body.proper_clock(site, span), len(ids)))).T
                    np.testing.assert_equal(t, events[ids, 0])
                    ticks = proper_ticks(events, ids[:-1], ids[1:])
                    np.testing.assert_allclose(np.diff(tau), ticks * (12/(np.pi*rho))**.25)
            self.assertEqual(before, (body.time, body.snapshot()))
            self.assertRaises(ValueError, next, body.proper_clock(0, 0))
            self.assertRaises(IndexError, next, body.proper_clock(-1))

    def test_causal_mass_counts_strict_past_and_composes_across_a_gap(self):
        from scripts.bench_stream import causal_mass, order_parts, window_overlap
        x = np.array([0., 1., 2.5])
        d = abs(x[:, None]-x)
        e = np.arange(15).reshape(5, 3) % 4
        exact = sum(np.outer(a, b) * (t-s > d)
                    for t, a in enumerate(e) for s, b in enumerate(e))
        np.testing.assert_equal(causal_mass(e, d), exact)
        np.testing.assert_equal(causal_mass(e[::-1], d), exact.T)
        a, b = e[:2], e[2:]
        joined = np.vstack([a, np.zeros((3, 3)), b])
        cross = np.outer(b.sum(0), a.sum(0))
        np.testing.assert_equal(causal_mass(joined, d), causal_mass(a, d)+causal_mass(b, d)+cross)
        together, turn = order_parts(np.stack([exact, exact.T, 0*exact]))
        np.testing.assert_allclose((together+turn)*together, 2*np.stack([exact, exact.T, 0*exact]))
        np.testing.assert_equal(together[0], together[1])
        np.testing.assert_equal(turn[0], -turn[1])
        np.testing.assert_equal(turn[2], 0.)
        overlap = window_overlap(x[:, None], 1.)
        np.testing.assert_equal(overlap[0], [1., .3125, 0.])

    def test_equal_pair_counts_can_hide_different_interior_events(self):
        from scripts.bench_stream import causal_mass, energy_path
        x = np.eye(2)[[0, 0, 1, 1, 0, 0]]
        y = np.eye(2)[[0, 1, 0, 0, 1, 0]]
        d = np.zeros((2, 2))
        np.testing.assert_equal(causal_mass(x, d), causal_mass(y, d))
        np.testing.assert_allclose(energy_path(x, 6, 'energy'), x/np.sqrt(6))
        self.assertFalse(np.allclose(energy_path(x, 6), energy_path(y, 6)))
        split = np.vstack([x[:2], np.zeros((8, 2)), x[2:]])
        np.testing.assert_allclose(energy_path(7*split, 6), energy_path(x, 6))
        self.assertFalse(np.allclose(energy_path(split, 6, 'clock'), energy_path(x, 6, 'clock')))
        np.testing.assert_equal(energy_path(0*x, 3), np.zeros((3, 2)))
        # Каждая полоса проходит половину общей шкалы даже при разнице в 16 раз.
        e = np.array([[16., 0., 0.], [0., 1., 0.]])
        np.testing.assert_allclose(energy_path(e, 2)**2, e/17)
        np.testing.assert_allclose(energy_path(np.repeat(e/2, 2, axis=0), 2)**2, e/17)

    def test_continuation_matches_sequential_projection_of_retinal_error(self):
        from scripts.bench_stream import continuation
        from house.laws import unit_rows
        rng = np.random.default_rng(55)
        v, a, y, q, b = (unit_rows(rng.normal(size=shape)) for shape in
                         [(11, 3), (11, 4), (11, 5), (2, 3), (6, 4)])
        w = np.zeros((12, 5))
        history = []
        for view, sound, target in zip(v, a, y):
            key = np.kron(view, sound)
            w += np.outer(key, target-key @ w)
            history.append([[np.kron(i, j) @ w for j in b] for i in q])
        expected = np.stack([history[-1], np.mean(history, axis=0)])
        np.testing.assert_allclose(continuation(v, a, y, q, b), expected, atol=1e-12)
        # Явная сумма по цепочкам до любой длины, включая одиночную сцену.
        past = np.tril((v @ v.T) * (a @ a.T), -1)
        links = (q @ v.T)[:, None, :] * (b @ a.T)[None, :, :]
        forecast = np.zeros_like(expected[0])
        for _ in range(len(y)):
            forecast += links @ y
            links = -links @ past
        np.testing.assert_equal(links, 0.)
        np.testing.assert_allclose(forecast, expected[0], atol=1e-12)

    def test_held_out_labels_only_score_their_own_fold(self):
        from scripts.bench_stream import transfer_trials
        folds = np.repeat([0, 1, 2], 2)
        labels = np.arange(6) % 2
        audio = np.eye(2)[labels]
        def run(truth):
            return transfer_trials(np.eye(4), audio, truth, folds, range(3))[:2, :, 0]
        self.assertTrue((run(labels) > .9).all())
        np.testing.assert_allclose(run(labels) + run(labels ^ (folds == 0)), 1.)
        np.testing.assert_allclose(transfer_trials(np.eye(4), np.ones((6, 1)), labels,
                                                   folds, range(3))[:, :, 0].mean(0), .5)

    def test_recurring_order_equals_explicit_past_and_retarded_inverse(self):
        from scripts.bench_stream import arrival_order, order_predictions
        rng = np.random.default_rng(208)
        # Две несравнимые ветви и их общий приёмник. Есть совпадения и повторы.
        src, dst = np.array([0, 0, 1, 2]), np.array([1, 2, 3, 3])
        times = rng.integers(-2, 3, (6, 4))[rng.integers(0, 6, 31)]
        stars, signs = arrival_order(times, src, dst)
        actual = np.stack(list(order_predictions(stars, signs)))[:, -1]
        # Явно строим множества всех повторённых отрезков по каждому месту.
        past, histories = set(), []
        g = np.zeros((len(times), len(times)))
        for t in range(len(times)):
            intervals = {(v, tuple(map(tuple, signs[s:t+1, dst == v])))
                         for v in set(dst) for s in range(t+1)}
            h = intervals & past
            for s, old in enumerate(histories):
                if old:
                    g[t, s] = len(h & old) / len(old)
            histories.append(h)
            past.update(intervals)
        y = np.roll(signs, -1, axis=0)
        y[-1] = 0
        residual = np.linalg.solve(np.eye(len(times)) + g, y)
        np.testing.assert_allclose(actual, y-residual, atol=1e-12)
        self.assertGreater(np.linalg.norm(actual), 1.)

    def test_order_ignores_clock_scale_and_future_outcomes(self):
        from scripts.bench_stream import arrival_order, order_predictions
        src, dst = np.array([0, 1]), np.array([2, 2])
        t = np.tile([[0, 1, 0], [2, 0, 1], [1, 0, 2]], (6, 1))
        stars, signs = arrival_order(t, src, dst)
        shifted, same = arrival_order(t**3 + 10*np.arange(len(t))[:, None], src, dst)
        np.testing.assert_array_equal(stars, shifted)
        np.testing.assert_array_equal(signs, same)
        a = np.stack(list(order_predictions(stars, signs, freeze=9)))
        other = signs.copy()
        other[9:] *= -1
        b = np.stack(list(order_predictions(stars, other, freeze=9)))
        np.testing.assert_array_equal(a, b)
        # Одинаковая история по всем часам предсказывает только последний вход.
        blind = np.stack(list(order_predictions(np.zeros_like(stars), signs)))
        np.testing.assert_allclose(blind[2:, -1], signs[2:])

    def test_next_wave_matches_explicit_histories_and_minimum_correction(self):
        from scripts.bench_stream import next_wave
        torch, dev = torch_device()
        lat = BeliefCore(512, k_bonds=16)._lat
        rng = np.random.default_rng(683)
        frames = torch.as_tensor(np.exp(1j*rng.normal(size=(10, 2, lat.n))),
                                 dtype=torch.complex64, device=dev)
        frames[5, 0] = 0
        result = torch.stack(list(next_wave(lat, frames, depth=3)))
        # Независимая проверка одной истории. Составляем ключ сразу по трём
        # кадрам и суммируем отклики всех прошлых поправок, без матрицы весов.
        for b in range(2):
            z = frames[:, b]
            u = lat.hop(z)
            keys, updates = [], []
            for t, current in enumerate(u):
                zero = torch.zeros_like(current)
                pair = current*u[t-1].conj() if t else zero
                triple = pair*u[t-2] if t >= 2 else zero
                key = torch.stack([current, pair, triple], 1)[lat.nbr].flatten(1)
                expected, mean = zero, zero
                for i, (past, error) in enumerate(zip(keys, updates)):
                    energy = past.abs().square().sum(1)
                    weight = (past.conj()*key).sum(1) / energy.masked_fill(energy == 0, 1)
                    expected = expected + weight*error
                    mean = mean + (t-i)/t * weight*error
                torch.testing.assert_close(result[t, b, -2], expected)
                torch.testing.assert_close(result[t, b, -1], mean)
                keys.append(key)
                if t+1 < len(z):
                    updates.append(z[t+1]-expected)

    def test_unseen_outcomes_are_invisible_and_depth_limits_the_key(self):
        from scripts.bench_stream import next_scores, next_wave, next_world, order_scores
        torch, dev = torch_device()
        lat = BeliefCore(512, k_bonds=16)._lat
        rng = np.random.default_rng(202)
        x = torch.as_tensor(np.exp(1j*rng.uniform(0, 2*np.pi, (30, lat.n))),
                            dtype=torch.complex64, device=dev)
        world = next_world(x[:8], x[8:16, None], 402, 'novel', x[16:], count=12)
        seq, targets, labels = world
        other = seq.clone()
        other[12:, -1] = x[0]
        scores = next_scores(lat, [world, (other, targets, labels)], freeze=12)
        np.testing.assert_allclose(scores[0, :, :, :2], scores[1, :, :, :2], atol=1e-6)
        np.testing.assert_array_equal(order_scores(lat.layers, world, freeze=12),
                                      order_scores(lat.layers, (other, targets, labels), freeze=12))
        frames = x[:, None].repeat(1, 2, 1)
        frames[20, 1] = x[0]
        out = torch.stack(list(next_wave(lat, frames, depth=4, freeze=20)))
        torch.testing.assert_close(out[:20, 0], out[:20, 1])
        self.assertGreater(float((out[23, 0, -2] - out[23, 1, -2]).norm()), 0.)
        torch.testing.assert_close(out[24:, 0], out[24:, 1])

    def test_history_delay_matches_two_finite_lossless_turns(self):
        from body.anatomy import Anatomy
        from memory.crystal import CrystalBody
        from scripts.bench_stream import history_response
        body = CrystalBody(5, probes=7)
        a = Anatomy(body)
        rng = np.random.default_rng(123)
        ear, eye = [np.exp(2j*np.pi*rng.random((2, len(a.inputs[k]))))/np.sqrt(len(a.inputs[k]))
                    for k in ('ear', 'eye')]
        expected = history_response(ear, eye, start=17, pause=60)
        step = 1e-5
        ports = []
        for site in np.concatenate(list(a.outputs.values())):
            body.outlet(site, lambda t, z: ports.append(z))
        mass = np.zeros(len(body.xyz))
        body.advance(17)
        for i, stop in enumerate((127, 187)):
            for k, pair in [('ear', ear), ('eye', eye)]:
                body.push(a.inputs[k], pair[i, :, None]*[1, 1, 0, 0, 0, 0, k == 'ear'])
            while body.time < stop:
                _, ids = body.step()
                # Грани перпендикулярны. Независимо от разложения по нормалям
                # можно выделить смешанный член отдельным проходом одного входа.
                total, sound = body.read(ids)[:, [0, 6]].T
                mass[ids] += 2*(sound.conj()*(total-sound)).real
        ports.clear()
        body.push(a.inputs['ear'], (ear[0]-ear[1])[:, None]*[0, 1, 1, 1, 1, 0, 0])
        body.push(a.inputs['eye'], (eye[0]-eye[1])[:, None]*[0, 0, 0, 0, 0, 1, 0])
        end = body.time + 125
        while body.time < end:
            _, ids = body.step()
            body._field[ids, 3:5] *= np.exp(-1j*step*mass[ids, None]*[1, -1])
        out = np.stack(ports)
        full = np.vstack((out, body.read(), body.flight))
        # В неизменной геометрии вычитание остатка даёт ровно чистую пробу.
        np.testing.assert_allclose(full[:, 1]-full[:, 0], full[:, 2], atol=1e-13)
        np.testing.assert_allclose(np.linalg.norm(full[:, 2:5], axis=0), np.linalg.norm(ear[0]-ear[1]))
        self.assertGreater(abs(expected[0, 3]), 1e-8)
        for z, score in zip((full, out), expected[:, 3]):
            slope = (z[:, 3]-z[:, 4])/(2*step)
            self.assertAlmostEqual(-np.vdot(z[:, 5], slope).imag, score, places=8)

    def test_slice_matches_single_events_including_flight_and_outlets(self):
        from body import wire
        from memory.crystal import CrystalBody
        a, b = CrystalBody(), CrystalBody()
        received = [], []
        for body, samples in zip((a, b), received):
            p = wire(body, ear=[1j, 1, -1j], eye=[-.5], voice=lambda t, z, dst=samples: dst.append((t, z)))
            body.push([p.skin, p.skin], [1j, 2])
            self.assertFalse(body.read().any())
        next(a)
        a.advance(48)
        while b.time < 48:
            next(b)
        np.testing.assert_equal(a.read(), b.read())
        np.testing.assert_equal(a.flight, b.flight)
        np.testing.assert_equal(a._sent, b._sent)
        np.testing.assert_equal(received[0], received[1])
        self.assertRaises(ValueError, a.advance, np.inf)

    def test_first_causal_receiver_is_determined_by_the_departure_event(self):
        from memory.crystal import CrystalBody
        body = CrystalBody()
        body.step()
        seen = np.zeros(len(body.flight), bool)
        while not seen.all():
            distance = np.linalg.norm(body.xyz[body._dst] - body.xyz[body._src], axis=1)
            allowed = body._active[body._dst] & (body.time - body._sent > distance)
            before = body._sent.copy()
            t, _ = body.step()
            np.testing.assert_equal(body._sent, np.where(allowed, t, before))
            seen |= allowed

    def test_shared_reflection_only_changes_pairs_at_one_event(self):
        from scripts.bench_stream import scatter_pair
        rng = np.random.default_rng(37)
        x = rng.normal(size=(7, 7)) + 1j*rng.normal(size=(7, 7))
        paths = np.array([4, 1, 3, 0, 6])
        sites = np.array([2, 1, 1, 2, 1])
        actual = scatter_pair(x, paths, sites)
        separate = scatter_pair(x, paths, sites, shared=False)
        sequential = x
        for site in (1, 2):
            p = paths[sites == site]
            block = np.ix_(p, p)
            np.testing.assert_allclose(actual[block], 2*x[block].mean()-x[block])
            separate[block] = actual[block]
            sequential = scatter_pair(sequential, p, sites[sites == site])
        np.testing.assert_allclose(actual, separate)
        np.testing.assert_allclose(actual, sequential)
        self.assertAlmostEqual(np.linalg.norm(actual), np.linalg.norm(x))
        np.testing.assert_allclose(scatter_pair(actual, paths, sites), x, atol=1e-13)

    def test_pair_uses_live_routes_and_reverse_capture_is_attainable(self):
        from memory.crystal import CrystalBody
        from scripts.bench_stream import pair_layers, scatter_pair
        body = CrystalBody(1, probes=2)
        body.advance(40)
        n = len(body.xyz)
        fields = np.random.default_rng(38).normal(size=(n, 2))
        body.push(np.arange(n), fields)
        x = np.vstack([fields, body.flight])
        free = np.outer(*x.T)
        layers = []
        for _, paths, sites in pair_layers(body, 56):
            layers.append((paths, sites))
            free = scatter_pair(free, paths, sites, shared=False)
            live = np.vstack([body.read(), body.flight])
            np.testing.assert_allclose(free, np.outer(*live.T), atol=1e-12)
        center = body.contact(0, 0, 0)
        back = np.zeros_like(free)
        back[center, center] = 1.
        for layer in reversed(layers):
            back = scatter_pair(back, *layer)
        block = np.ix_(np.flatnonzero(body.xyz[:, 0] < 0), np.flatnonzero(body.xyz[:, 0] > 0))
        u, s, vh = np.linalg.svd(back[block], full_matrices=False)
        self.assertGreater(s[0], 0.)
        pair = np.zeros_like(back)
        pair[block] = np.outer(u[:, 0], vh[0])
        for layer in layers:
            pair = scatter_pair(pair, *layer)
        self.assertAlmostEqual(pair[center, center].real, s[0])
        body.outlet(center, lambda t, z: None)
        self.assertRaises(ValueError, next, pair_layers(body, 60))

    def test_open_pair_matches_explicit_storage_of_every_departed_wave(self):
        from scripts.bench_stream import scatter_pair, open_step
        rng = np.random.default_rng(81)
        full = rng.normal(size=(5, 5)) + 1j*rng.normal(size=(5, 5))
        pair = full / np.linalg.norm(full)
        full = pair.copy()
        single = (np.zeros_like(full), np.zeros_like(full))
        emitted = np.zeros(2)
        for _ in range(8):
            inside = rng.permutation(5)[:4]
            sites = np.array([0, 1, 1, 0, 0, 1])
            # Каждому ушедшему пути даём навсегда отдельный неподвижный канал.
            new = np.arange(2)+len(full)
            full = scatter_pair(np.pad(full, ((0, 2),)*2), np.r_[inside, new], sites)
            pair, single, flux = open_step(pair, single, np.r_[inside, 5, 6], sites)
            np.testing.assert_allclose(pair, full[:5, :5], atol=1e-13)
            a, b = full[:5, 5:], full[5:, :5]
            np.testing.assert_allclose(single[0], a @ a.conj().T, atol=1e-13)
            np.testing.assert_allclose(single[1], b.T @ b.conj(), atol=1e-13)
            np.testing.assert_allclose(flux[:, 0], (abs(full[new])**2).sum(1))
            np.testing.assert_allclose(flux[:, 1], (abs(full[:, new])**2).sum(0))
            emitted += flux.sum(0)
            solo = np.array([s.trace().real for s in single])
            np.testing.assert_allclose(emitted + np.vdot(pair, pair).real + solo, 1., atol=1e-13, rtol=0)
            self.assertAlmostEqual(1 - np.vdot(pair, pair).real - solo.sum(), (abs(full[5:, 5:])**2).sum())

    def test_third_wave_matches_explicit_joint_reflection_with_empty_exit(self):
        from scripts.bench_stream import probe_shadow
        rng = np.random.default_rng(55)
        x = rng.normal(size=(6, 6)) + 1j*rng.normal(size=(6, 6))
        y = rng.normal(size=6) + 1j*rng.normal(size=6)
        ports = np.array([0, 1, 2, 6])
        both, one = probe_shadow(x, np.outer(y, y.conj()), ports)
        for state, loss in [(x, both), (y, one)]:
            # Выход и вход пробы добавляются явно. Вне встречи остальные пути неподвижны.
            wave = np.zeros((7,)*state.ndim+(4,), complex)
            wave[..., 0] = np.pad(state, ((0, 1),)*state.ndim)
            from itertools import product
            for block in product([ports, [3], [4], [5]], repeat=state.ndim):
                indices = np.ix_(*block, np.arange(4))
                wave[indices] = 2*wave[indices].mean()-wave[indices]
            emitted = (abs(wave[..., -1])**2).sum()
            self.assertAlmostEqual(emitted, (np.vdot(state, state).real-loss)*4/len(ports)**2)

    def test_cube_symmetry_predicts_survival_and_the_probe_has_a_free_control(self):
        from memory.crystal import CrystalBody
        from scripts.bench_stream import protected_fraction, read_history
        b = CrystalBody(2, probes=2)
        r = abs(b.xyz).max()
        outlets = [b.contact(*p) for p in [(0, r, 0), (0, -r, 0), (0, 0, r), (0, 0, -r)]]
        source = b.contact(-r, 1, 0)
        self.assertAlmostEqual(protected_fraction(b.xyz, outlets, source), 2/3)
        self.assertAlmostEqual(protected_fraction(b.xyz, outlets, b.contact(-r, 0, 0)), .5)
        observed = []
        b.advance(400.)
        for site in outlets:
            b.outlet(site, lambda t, z: observed.append(abs(z)**2))
        b.push(source, [1j, 0])
        b.advance(3600.)
        self.assertAlmostEqual(sum(b.energy().values()), 2/3, places=8)
        observed.clear()
        probe = np.zeros(len(b.xyz), complex)
        probe[b.contact(0, 0, 0)] = 1j
        result, _ = read_history(b, probe, 3620., shared=False)
        self.assertGreater(result.sum(), 0.)
        np.testing.assert_allclose(result, observed, atol=1e-13)

    def test_two_protected_waves_can_escape_together_only_with_even_total_parity(self):
        from memory.crystal import CrystalBody
        from scripts.bench_stream import release_trial
        b = CrystalBody(2)
        r = abs(b.xyz).max()
        outlets = [b.contact(*p) for p in [(0, 0, r), (0, 0, -r), (0, r, 0), (0, -r, 0)]]
        left, right = np.eye(len(b.xyz))[[b.contact(-r, 0, 0), b.contact(r, 0, 0)]]
        odd, even = (left-right)/np.sqrt(2), (left+right)/np.sqrt(2)
        _, together, free, both_gone, _ = release_trial(odd, odd, outlets, duration=30)
        np.testing.assert_allclose(free, 0., atol=1e-25)
        self.assertTrue((together.sum(0) > 0.001).all())
        self.assertGreater(both_gone, 0.001)
        _, mixed, _, gone, _ = release_trial(odd, even, outlets, duration=30)
        self.assertAlmostEqual(gone, 0.)
        # На выходах две чётности ортогональны. Фаза меняет их доли без смены контактов.
        angled = (left+np.exp(1j*np.pi/3)*right)/np.sqrt(2)
        for probe, share in [(left, .5), (angled, .25)]:
            _, flux, _, gone, _ = release_trial(odd, probe, outlets, duration=30)
            np.testing.assert_allclose(flux, (1-share)*mixed+share*together, atol=1e-13)
            self.assertAlmostEqual(gone, share*both_gone)

    def test_repeated_symmetry_constraints_do_not_change_the_protected_projection(self):
        from body.anatomy import Anatomy
        from memory.crystal import CrystalBody
        from scripts.bench_stream import protected_fraction
        b = CrystalBody(5)
        plane = np.flatnonzero(b.xyz[:, 0] == 0)
        outlets = plane[np.argsort(-(b.xyz[plane]**2).sum(1), kind='stable')[:64]]
        anatomy = Anatomy(b)
        source = anatomy.inputs['ear'][13]
        self.assertAlmostEqual(protected_fraction(b.xyz, outlets, source), .5)
        self.assertAlmostEqual(protected_fraction(b.xyz, outlets[::-1], source), .5)
        actual = np.concatenate(list(anatomy.outputs.values()))
        self.assertAlmostEqual(protected_fraction(b.xyz, actual, source), 0.)

    def test_body_atlas_preserves_mirror_symmetry_without_routing(self):
        from scripts.bench_stream import body_atlas
        a = body_atlas(extent=2, duration=16, distributed=False)
        np.testing.assert_allclose(a.incoming[0].sum(), a.incoming[1].sum())
        np.testing.assert_allclose(a.outgoing[:, a.inputs[:3]],
                                   a.outgoing[:, a.inputs[:3]].T, atol=1e-13)
        self.assertTrue((a.outgoing.sum(1) > 0).all())
        self.assertLessEqual(a.outgoing.sum(0).max(), 1 + 1e-12)

    def test_external_channel_carries_away_exactly_the_missing_energy(self):
        from itertools import islice
        from body import wire
        from memory.crystal import CrystalBody

        body = CrystalBody()
        received = [[], [], []]

        def sink(index):
            return lambda t, value: received[index].append((t, value))

        p = wire(body, ear=[1j], voice=sink(0), motor=sink(1), gaze=sink(2))
        for _ in islice(body.listen(p.ear, p.voice), 64):
            pass
        for channel in received:
            self.assertTrue(any(value != 0 for _, value in channel))
            self.assertTrue(all(a[0] < b[0] for a, b in zip(channel, channel[1:])))
        emitted = sum(abs(value)**2 for channel in received for _, value in channel)
        moving = np.sum(abs(body.flight)**2)
        self.assertAlmostEqual(emitted + moving + np.sum(abs(body.read())**2), 1)
        body.outlet(p.voice, None)
        count = len(received[0])
        next(body.listen(p.ear, p.voice))
        self.assertEqual(len(received[0]), count)

    def test_work_at_one_contact_accounts_for_the_whole_body(self):
        from itertools import islice
        from body import wire
        from memory.crystal import CrystalBody

        def energy():
            moving = np.sum(abs(body.flight)**2)
            return moving + np.sum(abs(body.read())**2)

        for sign in (1, -1):
            body = CrystalBody()
            p = wire(body, ear=[sign * (1+1j)])
            listen = body.listen(p.ear, p.ear)
            local = next(listen)
            before = energy()
            pulse = .25j
            body.connect(p.ear, [pulse])
            for _ in islice(listen, 32):
                pass
            work = energy() - before
            self.assertAlmostEqual(work, abs(local + pulse)**2 - abs(local)**2)
            self.assertLess(sign * work, 0)

    def test_touch_reveals_antisymmetric_history_at_opposite_outputs(self):
        from itertools import islice
        from body import wire
        from memory.crystal import CrystalBody

        def observe(history, touch):
            body = CrystalBody()
            p = wire(body, ear=[history], eye=[-history])
            signals = body.listen(p.ear, [p.voice, p.motor, body.contact(0, 0, 0)])
            for _ in islice(signals, 64):
                pass
            body.connect(p.skin, [touch])
            return np.stack(list(islice(signals, 64)))

        past, probe = observe(1, 0), observe(0, 1)
        np.testing.assert_allclose(past[:, 2], 0, atol=1e-13)
        np.testing.assert_allclose(past[:, 0], -past[:, 1], atol=1e-13)
        np.testing.assert_allclose(probe[:, 0], probe[:, 1], atol=1e-13)
        plus, minus = observe(1, 1), observe(-1, 1)
        # Один и тот же вклад касания при разной мощности на выходах.
        np.testing.assert_allclose(plus - past, probe, atol=1e-13)
        np.testing.assert_allclose(minus + past, probe, atol=1e-13)
        a, b = (np.sum(abs(y[:, :2])**2, axis=0) for y in (plus, minus))
        self.assertNotAlmostEqual(a[0], a[1])
        np.testing.assert_allclose(a, b[::-1])

    def test_contacts_share_the_full_slice_without_feeding_the_outputs_back(self):
        from itertools import groupby, islice
        from body import wire
        from memory.crystal import CrystalBody
        a, b = CrystalBody(), CrystalBody()
        inputs = dict(ear=[1j, 2], eye=[-1], skin=[2j, 1], balance=[3], heart=[1, 0, 1])
        ports = wire(a, **inputs)
        wire(b, **inputs)
        self.assertEqual(len(set(vars(ports).values())), 8)
        shots = list(islice(a.listen(ports.ear, slice(None)), 32))
        # Собираем те же срезы из одиночных событий, включая соседей после уха.
        field = np.zeros(len(b.xyz), complex)
        index = 0
        for _, events in groupby(b, lambda event: event[0]):
            layer = {site: wave for _, site, wave in events}
            field[list(layer)] = list(layer.values())
            if ports.ear in layer:
                np.testing.assert_array_equal(shots[index], field)
                index += 1
                if index == len(shots):
                    break
        for name in inputs:
            self.assertNotEqual(shots[0][getattr(ports, name)], 0)
        for site in (ports.voice, ports.motor, ports.gaze):
            self.assertEqual(shots[0][site], 0)
            self.assertTrue(any(row[site] != 0 for row in shots))
        with self.assertRaises(IndexError):
            next(a.listen(-1, ports.voice))

    def test_body_enumerates_the_same_crystal_without_a_frame_clock(self):
        from memory.crystal import CrystalBody, crystal
        body = CrystalBody(extent=2., radius=1.5)
        expected = crystal([(0., 6.)] + [(-2., 2.)] * 3, 1.5)
        actual = []
        for t, site, _ in body:
            if t > 6.:
                break
            actual.append([t, *body.xyz[site]])
        np.testing.assert_allclose(actual, expected)

    def test_body_contacts_are_local_and_reading_is_passive(self):
        from memory.crystal import CrystalBody
        body = CrystalBody()
        ear = body.contact(-2, 0, 0)
        mouth = body.contact(2, 0, 0)
        body.connect(ear, iter([1j]))
        distance = np.linalg.norm(body.xyz[ear] - body.xyz[mouth])
        for t, site, wave in body:
            if t > distance:
                break
            self.assertEqual(body.read(mouth), 0j)
            if site == ear and t == 0:
                self.assertNotEqual(wave, 0j)
                body.read()[:] = 0
                self.assertEqual(body.read(ear), wave)

    def test_direction_matches_retarded_minus_advanced_on_each_prefix(self):
        from scripts.bench_stream import OrderEcho
        torch, dev = torch_device()
        # Два общих следствия с разными наборами входов. На каждом свои часы.
        events = np.array([[0, -2], [0, 0], [0, 2], [2, -1], [2, 1], [5, 0]], float)
        field = OrderEcho(events, np.arange(3)[:, None])
        frames = torch.tensor([[1, 0, 0], [0, 1j, 1], [0, 0, 0], [.5j, 0, -1],
                               [1j, 1, 0], [0, -1j, .5]], device=dev)
        ports = field.ports.flatten()
        a = frames.new_zeros(field.size, field.size)
        a[field.j, field.i] = field.w.to(a.dtype)
        x = frames.new_zeros(len(frames), field.size)
        x[:, ports] = frames
        y = x @ a.T
        degree = (a[:, ports] != 0).sum(1).clamp_min(1)
        p = (x.abs().square() @ (a.T != 0).float()) / degree
        for t, actual in enumerate(field.direction(frames[:, None, :, None])):
            # Только s < r < t. Между соседями ни одного другого прихода.
            d = torch.zeros_like(a)
            for r in range(t):
                for s in range(r):
                    weight = p[r] * p[s] * (1 - p[s+1:r]).prod(0)
                    d += weight[:, None] * (torch.outer(y[r], x[s].conj()) - torch.outer(y[s], x[r].conj()))
            scale = torch.outer(y[:t].norm(dim=0), x[:t].norm(dim=0))
            d = a * d / scale.masked_fill(scale == 0, 1)
            expected = (a.mH @ d - d.mH @ a) @ x[t]
            torch.testing.assert_close(actual[0, :, 0], expected[ports])

    def test_reversing_history_flips_direction_but_not_simultaneous_overlap(self):
        from scripts.bench_stream import OrderEcho
        torch, dev = torch_device()
        field = OrderEcho(np.array([[0, -1], [0, 1], [2, 0]], float), np.array([[0], [1]]))
        a, b, quiet = torch.tensor([[1, 0], [0, 1], [0, 0]], dtype=torch.complex64,
                                   device=dev)[:, None, :, None]

        def read(history):
            return list(field.direction([*history, a]))[-1]

        forward = read([a, b])
        self.assertGreater(float(forward[0, 1, 0].real), 0)
        torch.testing.assert_close(read([a] + [quiet] * 6 + [b]), forward)
        torch.testing.assert_close(read([b, a]), -forward)
        torch.testing.assert_close(read([a, b, a]), quiet)
        x = a.new_tensor([[1, 0, 0], [0, 1, 0], [0, 0, 0]])
        pairs = list(zip(x[:, None], field.walk(x)[:, None]))
        torch.testing.assert_close(field.overlap(pairs), field.overlap(reversed(pairs)))

    def test_stream_matches_explicit_growing_modes_and_energy_balance(self):
        from scripts.bench_stream import OrderEcho
        torch, dev = torch_device()
        events = np.array([[0, 0], [0, 2], [2, -1], [2, 1], [5, 0], [5, 2]], float)
        field = OrderEcho(events, np.array([[0], [1]]))
        self.assertEqual(field.depth, 2)
        # В эталоне храним поле на каждом ребре за все прошедшие такты.
        frames = torch.tensor([[1, 1j], [2j, -1], [-1j, 1], [1, 0], [0, 0], [2, 1j]],
                              device=dev, dtype=torch.complex128).repeat(3, 1)[:, None, :, None]
        sent, received = [], []

        def modes(path, ends):
            h = torch.stack(path)
            basis = torch.nn.functional.one_hot(ends, field.size)
            p = (basis * (h - h.mean(0)).conj()[:, None]).flatten(0, 1)
            return p / p.norm(dim=0).clamp_min(1e-12)

        wave = frames.new_zeros(0)
        forward = frames.new_zeros(field.size)
        p = q = frames.new_zeros(0, field.size)
        outputs = []
        for frame, actual in zip(frames, field.stream(frames), strict=True):
            x = forward.clone()
            x[field.ports] += frame[0]
            back = p.mH @ wave
            sent.append(x)
            received.append(field.walk(x-back))
            power = wave.norm().square() + (p @ x).norm().square()
            wave = wave + p @ (x-back)
            forward = q.mH @ wave
            wave = q @ forward - wave
            torch.testing.assert_close(wave.norm().square() + forward.norm().square()
                                       + back.norm().square(), power)
            wave = torch.nn.functional.pad(wave, (0, len(field.i)))
            p, q = modes(sent, field.i), modes(received, field.j)
            torch.testing.assert_close(q.mH @ wave, torch.zeros_like(forward))
            torch.testing.assert_close(actual[0], (p.mH @ wave)[field.ports], atol=1e-6, rtol=1e-6)
            outputs.append(actual)
        self.assertGreater(float(torch.stack(outputs)[3, 0, 1, 0].abs()), 0.)

    def test_record_matches_centered_lagged_correlation(self):
        from scripts.bench_stream import OrderEcho
        torch, dev = torch_device()
        field = OrderEcho(np.array([[0, 0], [1, 0]], float), np.array([[0], [1]]), "direct")
        frames = torch.tensor([[1, 1j], [2j, 3j], [-1, 2], [1j, 4j]], device=dev)
        departure = torch.cat((frames.new_zeros(1), frames[:-1, 0]))
        arrival = frames[:, 1]
        x, y = departure - departure.mean(), arrival - arrival.mean()
        expected = (x.conj() * y).sum() / (x.norm() * y.norm())
        self.assertGreater(float(expected.imag.abs()), .1)
        # Постоянный отклик на приёмнике не меняет связь.
        for offset in (0, 7-3j):
            signals = frames.clone()
            signals[:, 1] += offset
            trace = field.overlap(field.fields(signals[:, None, :, None]))
            torch.testing.assert_close(trace.squeeze(), expected)
        frames[:, 1] = 1j
        self.assertFalse(field.record(frames[:, None, :, None]).any())

    def test_closed_return_matches_reflections_on_all_ordered_intervals(self):
        from scripts.bench_stream import OrderEcho
        torch, dev = torch_device()
        # У входов один общий потомок и один частный. Степени различаются.
        field = OrderEcho(np.array([[0, 0], [0, 2], [2, -1], [2, 1]], float),
                          np.array([[0], [1]]))
        frames = torch.tensor([[1, 1j], [2j, 3j], [-1, 2], [1j, 4j]], device=dev)[:, None, :, None]
        stream = [*frames, None]
        old, new = zip(*field.circulate(stream))
        a, b = torch.triu_indices(len(stream), len(stream), 1, device=dev)

        def embedding(path, ends):
            h = torch.cat(path)
            delta = (h[b] - h[a]).conj()
            legs = torch.nn.functional.one_hot(ends, field.size)
            modes = (legs * delta[:, None]).flatten(0, 1)
            return modes / modes.norm(dim=0).clamp_min(1e-12)

        # Явное поле на (пара тактов, ребро) без вычисления ковариации.
        p, q = embedding(old, field.i), embedding(new, field.j)
        trace = field.overlap(field.circulate(stream))
        torch.testing.assert_close((q.mH @ p)[field.j, field.i], trace[0] * field.w)
        cue = frames.new_tensor([[[[1j], [0]]]])
        wave = p[:, field.ports.flatten()] @ cue.flatten()
        closed = field.closed(trace, cue)
        power = wave.norm()
        for _ in range(64):
            wave = 2 * q @ (q.mH @ wave) - wave
            wave = 2 * p @ (p.mH @ wave) - wave
            torch.testing.assert_close(wave.norm(), power, atol=5e-5, rtol=0)
            actual = next(closed)[0, 0]
            torch.testing.assert_close(actual, (p.mH @ wave)[field.ports], atol=5e-5, rtol=0)

    def test_return_during_perception_separates_histories_with_same_transitions(self):
        from scripts.bench_stream import OrderEcho
        torch, dev = torch_device()
        field = OrderEcho(np.array([[0, 0], [0, 2], [2, -1], [2, 1]], float),
                          np.array([[0], [1]]))
        a, b, c = torch.tensor([[1, 1j], [2j, -1], [-1j, 1]], device=dev)[:, None, :, None]
        first = [a, b, a, c, a]
        second = [a, c, a, b, a]
        x, y = (torch.stack(seq).repeat_interleave(6, 0) for seq in (first, second))
        torch.testing.assert_close(field.overlap(field.fields(x)), field.overlap(field.fields(y)))
        left, right = (field.overlap(field.circulate(s)) for s in (x, y))
        self.assertGreater(float((left-right).norm()), 1e-3)
        # Для обеих историй один внешний импульс. Их отклики должны разойтись.
        trace = torch.cat((left, right))
        response = field.closed(trace, a)
        first = next(response)
        self.assertEqual(first.shape, (2, 1, 2, 1))
        self.assertGreater(float((first[0] - first[1]).norm()), 1e-3)
        quiet = field.closed(trace, torch.zeros_like(a))
        self.assertFalse(any(next(quiet).any() for _ in range(8)))

    def test_whole_recording_does_not_seek_to_the_loudest_sample(self):
        from unittest.mock import patch
        from scripts import bench_stream
        pcm = np.arange(1200, dtype=np.int16)
        with patch.object(bench_stream.wavfile, "read", return_value=(1000, pcm)), \
                patch.object(bench_stream, "SoundStream") as ear:
            ear.return_value.feed.return_value = []
            list(bench_stream.sound_frames(None, "sample.wav", whole=True))
            np.testing.assert_array_equal(ear.return_value.feed.call_args.args[0], pcm/32768.)

    def test_reachable_edges_keep_external_degree(self):
        from scripts.bench_stream import OrderEcho
        # Третья точка не подключена, но участвует в весе общего узла.
        points = np.array([[0, -1], [0, 1], [0, 0], [2, 0]], dtype=float)
        field = OrderEcho(points, np.array([[0], [1]]))
        self.assertEqual(field.depth, 1)
        self.assertEqual(len(field.i), 2)
        torch, _ = torch_device()
        torch.testing.assert_close(field.w, torch.full_like(field.w, 1/np.sqrt(3)))

    def test_echo_of_static_cue_is_flat_away_from_its_edges(self):
        from scripts.bench_stream import OrderEcho
        torch, dev = torch_device()
        # До последнего события можно дойти напрямую из правой точки
        # и через посредника из левой. Длины путей отличаются на такт.
        points = np.array([[0, -1], [0, 1], [1, -1], [3, 0]], dtype=float)
        field = OrderEcho(points, np.array([[0], [1]]))
        self.assertEqual(field.depth, 2)
        # При одинаковом следе на обеих ветвях отклики в середине взаимно гасятся.
        trace = (field.i == field.ports[1, 0]).float()[None]
        cue = torch.zeros(1, 9, 2, 1, device=dev, dtype=torch.complex64)
        cue[:, :, 0] = 1
        reply = field.echo(trace, cue)[0, 0, :, 1, 0]
        self.assertGreater(float(reply[4].abs()), 0.)
        torch.testing.assert_close(reply[1:-1], reply[4].expand(7))
        cue[:, 1:-1] = 0
        self.assertFalse(field.echo(trace, cue)[0, 0, 2:-2, 1, 0].any())

    def test_stream_matches_adjoint_and_only_waits_for_causal_depth(self):
        from scripts.bench_stream import OrderEcho
        torch, dev = torch_device()
        field = OrderEcho(np.array([[0, -1], [0, 1], [1, -1], [3, 0]], float),
                          np.array([[0], [1]]))
        trace = torch.arange(1, 1+len(field.i), device=dev).float()[None]
        x = torch.tensor([[1, 2j], [0, 1j], [2j, 1], [1j, 0]], device=dev)[:, None, :, None]
        frames = list(x) + [torch.zeros_like(x[0])] * (field.depth + 1)
        fields = [h for _, h in field.fields(frames)]
        g = torch.zeros_like(fields[0])
        expected = []
        for t in reversed(range(len(fields)-1)):
            g = field.walk(g, reverse=True)
            if t:
                g.index_add_(-1, field.j, 1j*trace*fields[t-1][:, field.i])
            g.index_add_(-1, field.i, -1j*trace*fields[t+1][:, field.j])
            if t < len(x):
                expected.append(g[:, field.ports])
        consumed = []

        def source():
            for frame in frames:
                consumed.append(frame)
                yield frame

        for i, wave in enumerate(field.read(trace, source())):
            self.assertEqual(len(consumed), i + field.depth + 2)
            torch.testing.assert_close(wave[0], expected.pop())
        self.assertFalse(expected)

    def test_translating_input_translates_reply_without_a_new_clock(self):
        from scripts.bench_stream import OrderEcho, phases
        torch, dev = torch_device()
        field = OrderEcho(np.array([[0, -1], [0, 1], [1, -1], [3, 0]], float),
                          np.array([[0], [1]]))
        trace = (field.i == field.ports[1, 0]).float()[None]
        x = torch.tensor([[[1], [2j]]], device=dev)
        zero = torch.zeros_like(x)

        def reply(frames):
            return torch.stack(list(field.read(trace, phases(frames))))
        stream = [x, x, -x, 2*x, x] + [zero]*8
        original = reply(stream)
        self.assertTrue(original.any())
        for wait in (1, 7):
            torch.testing.assert_close(reply([zero]*wait + stream)[wait:], original)

    def test_phase_is_local_but_changes_encode_the_predecessor(self):
        from scripts.bench_stream import changes, phases
        torch, dev = torch_device()
        x = torch.tensor([3+4j, 3-4j, 0j], device=dev)
        expected = x.new_tensor([.6+.8j, .6-.8j, 0j])
        torch.testing.assert_close(torch.stack(list(phases(x))), expected)
        torch.testing.assert_close(torch.stack(list(phases(7*x[1:]))), expected[1:])
        torch.testing.assert_close(torch.stack(list(changes(x))), x.new_tensor([1+1j, -1j, -1+1j]))

    def test_per_history_streams_match_independent_reads(self):
        from scripts.bench_stream import OrderEcho
        torch, dev = torch_device()
        field = OrderEcho(np.array([[0, -1], [0, 1], [2, 0]], float), np.array([[0], [1]]))
        frame = torch.tensor([[[1], [1j]], [[2j], [1]]], device=dev)
        trace = field.record([frame, None])
        probes = frame[:, None, None].repeat(1, 2, 4, 1, 1)
        probes[..., 1, :] = 0
        probes[:, 1, 1:3] *= -1
        joint = field.echo(trace, probes)
        self.assertEqual(joint.shape, (2, 2, 4, 2, 1))
        for i in range(len(trace)):
            separate = field.echo(trace[i:i+1], probes[i])
            torch.testing.assert_close(joint[i], separate[0])

    def test_order_echo_requires_a_shared_future_on_one_slice(self):
        from scripts.bench_stream import OrderEcho
        torch, dev = torch_device()
        # Два одновременных входа и одна встреча. Между входами нет ребра.
        events = np.array([[0, -1], [0, 1], [2, 0]], dtype=float)
        ports = np.array([[0], [1]])
        frame = torch.tensor([[[1], [1j]]], device=dev)
        cue = frame[:, None].clone()
        cue[:, :, 1] = 0
        for links in ("all", "indirect", "direct"):
            channel = OrderEcho(events, ports, links)
            trace = channel.record([frame, None])
            echo = channel.echo(trace, cue)
            self.assertEqual(channel.depth, int(links != "direct"))
            expected = 0j if links == "direct" else 1j
            torch.testing.assert_close(echo[0, 0, 0, 1, 0], frame.new_tensor(expected))
            self.assertFalse(channel.record([frame]).any())

    def test_direct_contact_trace_needs_no_propagation(self):
        from scripts.bench_stream import OrderEcho
        torch, dev = torch_device()
        events = np.array([[0, 0], [1, 0]], dtype=float)
        ports = np.array([[0], [1]])
        x = torch.tensor([[[[1], [0]], [[0], [1j]]]], device=dev)
        for links in ("indirect", "direct"):
            channel = OrderEcho(events, ports, links)
            trace = channel.record(x.unbind(1))
            cue = x.clone()
            cue[:, :, 1] = 0
            echo = channel.echo(trace, cue)
            expected = 1j if links == "direct" else 0j
            torch.testing.assert_close(echo[0, 0, 1, 1, 0], x.new_tensor(expected))

    def test_coordinates_and_galois_shadow(self):
        from memory.crystal import TAU, crystal
        shift = np.array([.25, -.5])
        box = [(-4., 4.), (-3., 3.)]
        p, s = crystal(box, 1.4, shift, shadow=True)
        np.testing.assert_array_equal(p, crystal(box, 1.4, shift))
        self.assertTrue((np.linalg.norm(s - shift, axis=1) <= 1.4).all())
        # Обе проекции восстанавливают одну целочисленную пару (a,b).
        b = (p / [TAU**.5, 1] - s * [TAU**.5, 1]) / np.sqrt(5)
        a = p / [TAU**.5, 1] - TAU * b
        np.testing.assert_allclose([a, b], np.rint([a, b]), atol=1e-12)

    @staticmethod
    def full_order():
        from memory.crystal import cut, causal_layers, proper_ticks
        torch, dev = torch_device()
        # Полный порядок 3+1. Для достижимости достаточно одной точки на проекцию.
        p = np.unique(cut(2048)[0][:, :4], axis=0)
        src, dst, depth = causal_layers(p, np.broadcast_to(np.arange(len(p)), (len(p), len(p))))
        direct = proper_ticks(p, src, dst) == 1

        def layers(mask):
            return tuple(tuple(torch.as_tensor(v[mask & (depth == d)], device=dev) for v in (src, dst))
                         for d in np.unique(depth))

        return p, layers(direct), layers(np.ones_like(direct))

    def test_same_pairs_different_joint_histories(self):
        from itertools import product
        from memory.crystal import meeting_trace, continuations, later
        torch, dev = torch_device()
        p, links, _ = self.full_order()
        boundary = ~later(torch.ones(len(p), dtype=torch.bool, device=dev), links)
        roots = boundary.nonzero().flatten()
        indices = np.random.default_rng(8807).choice(len(roots), 7, replace=False)
        inputs = torch.arange(len(p), device=dev) == roots[indices, None]
        # При обеих чётностях каждая пара входов встречается ровно один раз.
        # Меняется только их совместность. В след не входят даже места самих входов.
        histories = [[], []]
        for i, j, k in product(range(2), repeat=3):
            active = inputs[i] | inputs[2+j] | inputs[4+k]
            histories[i ^ j ^ k].append(meeting_trace(active, links))
        for parity, rows in enumerate(histories):
            history = torch.stack(rows)
            self.assertFalse(history[:, boundary].any())
            for ix, (i, j) in enumerate(product(range(2), repeat=2)):
                cue = inputs[i] | inputs[2+j]
                possible = continuations(cue, history, links) & boundary
                torch.testing.assert_close(possible, inputs[4+(i ^ j ^ parity)])
                left = torch.cat((history[:ix], history[ix+1:]))
                self.assertFalse((continuations(cue, left, links) & boundary).any())
            self.assertFalse((continuations(inputs[6] | inputs[2], history, links) & boundary).any())

        # При накоплении противоположных историй обе ветви остаются возможны.
        cue = inputs[0] | inputs[2]
        both = torch.stack(histories[0] + histories[1])
        for trace in (both, both.flip(0)):
            torch.testing.assert_close(continuations(cue, trace, links) & boundary, inputs[4] | inputs[5])
        self.assertFalse(continuations(cue, both[:0], links).any())

    def test_two_internal_meetings_have_a_common_future_in_silence(self):
        from memory.crystal import TAU, confluence, later
        torch, dev = torch_device()
        p, links, full = self.full_order()
        # Четыре несравнимых начала, два места встречи и их общий потомок.
        t = TAU**.5
        sample = [[-t, -TAU, 0, 0], [-t, 0, -TAU, 0], [-t, -1, 0, -1], [-t, 0, -1, -1],
                  [0, -1, -1, 0], [0, -1, -1, -1], [t, -1, -1, 0]]
        ix = np.linalg.norm(p[:, None] - sample, axis=-1).argmin(0)
        np.testing.assert_allclose(p[ix], sample)
        seeds = torch.arange(len(p), device=dev) == torch.as_tensor(ix[:4, None], device=dev)
        count, gain = confluence(seeds.any(0), links)
        self.assertEqual(count[ix].tolist(), [1, 1, 1, 1, 2, 2, 4])
        self.assertEqual(gain[ix].tolist(), [1, 1, 1, 1, 1, 1, 2])
        # Только фронт предыдущего такта, без повторной подачи начал.
        wave = seeds
        for expected in ([2, 2, 0], [0, 0, 4]):
            arrival = torch.zeros_like(wave, dtype=torch.long)
            for i, j in links:
                arrival.index_add_(1, j, wave[:, i].long())
            wave = arrival.bool()
            self.assertEqual(wave[:, ix[-3:]].sum(0).tolist(), expected)

        # Замыкание порядка и повторное чтение занятой области не добавляют событий.
        torch.testing.assert_close(confluence(count > 0, full), (count, gain))
        self.assertEqual(int(confluence(seeds[:2].any(0), links)[1][ix[-1]]), 0)

        def first(region):
            return region & ~later(region, links)

        a, b, c, d = seeds | later(seeds, links)
        left, right = first(a & b), first(c & d)
        both = (left | later(left, links)) & (right | later(right, links))
        torch.testing.assert_close(both, count == 4)
        self.assertTrue(first(both)[ix[-1]])

    def test_reciprocity_requires_two_independent_probes(self):
        from memory.crystal import encounters
        # Общая волна в обоих потоках сохраняется даже при разрыве обеих связей.
        u, v, other, common = np.random.default_rng(817).choice([-1., 1.], (4, 4096, 1))
        a, b = common + u, common + v
        a[2:] += v[:-2]
        b[2:] += u[:-2]

        def response(probe, received):
            return encounters(probe, received, [0], [0], [2])[0] / (len(probe) - 2)

        self.assertAlmostEqual(response(u, b), 1, delta=.08)
        self.assertAlmostEqual(response(v, a), 1, delta=.08)
        self.assertAlmostEqual(response(v, common + u), 0, delta=.08)
        self.assertAlmostEqual(response(other, b), 0, delta=.08)  # старая запись, новая проба
        self.assertEqual(response(u, b) + response(u, -b), 0)


class StreamTests(TestCase):
    def setUp(self):
        self.bc = BeliefCore(n_units=512, k_bonds=16)

    def test_pair_counts_agree_with_the_live_delayed_front(self):
        from memory.crystal import encounters
        torch, _ = torch_device()
        lat = self.bc._lat
        rng = np.random.default_rng(310)
        x, y = (rng.normal(size=(2, 12, lat.n)) + 1j*rng.normal(size=(2, 12, lat.n))).astype('complex64')
        src, dst = lat.past.cpu().numpy(), lat.future.cpu().numpy()
        # Раскрываем прямые переходы для независимого счёта на каждой паре.
        cone = lat.layers
        site = cone.site.cpu().numpy()
        direct = np.zeros((cone.size, cone.size), dtype=bool)
        direct[cone.src.cpu().numpy(), cone.dst.cpu().numpy()] = True
        i, j = np.nonzero(direct[site[:, None], site])
        share = np.bincount(site)
        w = np.r_[np.ones(len(src)), 1 / (share[site[i]] * share[site[j]])]
        src, dst = np.r_[src, i], np.r_[dst, j]
        edges = encounters(x, y, src, dst, np.r_[lat.ticks, np.ones(len(i))])
        weight = w / np.sqrt(np.bincount(src, w)[src] * np.bincount(dst, w)[dst])
        history = [torch.zeros_like(self.bc.H)] * lat.delays[-1]
        total = 0
        for a, b in zip(x, y):
            total += np.vdot(lat.arrive(history).cpu().numpy(), b)
            history = [torch.as_tensor(a, device=self.bc.H.device)] + history[:-1]
        np.testing.assert_allclose(edges @ weight, total, rtol=1e-5, atol=1e-5)

    def test_diamond_clock_and_delayed_front(self):
        from memory.crystal import proper_ticks
        torch, _ = torch_device()
        # Две тонкие копии одной проекции. Последнее событие на световой границе.
        p = np.array([[0,0,0,0,0], [1,0,0,0,0], [1,0,0,0,1], [2,0,0,0,0], [1,1,0,0,0]])
        ticks = proper_ticks(p, [0,0], [1,3])
        np.testing.assert_allclose(ticks, [1, 5**.25])
        np.testing.assert_allclose(proper_ticks(3*p, [0,0], [1,3]), ticks)
        lat = self.bc._lat
        length = lat.delays[-1]
        self.assertGreater(length, 1)
        impulse = torch.ones_like(self.bc.H)
        zero = torch.zeros_like(impulse)
        ring = [impulse] + [zero] * (length-1)
        total = impulse.clone()
        for _ in range(self.bc.n):
            y = lat.arrive(ring)
            ring = [y] + ring[:-1]
            total += y
            if not any(z.any() for z in ring):
                break
        torch.testing.assert_close(total, lat.order(impulse))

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

    def test_same_world_in_one_call_and_irregular_calls(self):
        from memory.field import WORD
        torch, _ = torch_device()
        view, sound, name, feel = np.random.default_rng(503).uniform(0, 2*np.pi, (4, 512))

        def live(cuts):
            bc = BeliefCore(512, k_bonds=16)
            bc.input(THING, view, 0, 10*GRAIN_S)
            bc.input(WORD, name, 0, 8*GRAIN_S)
            bc.feel("тело:0", feel, 2*GRAIN_S, 9*GRAIN_S, 6.)
            bc._bond_write_both(bc.MA[0], bc._MA_tot, bc._z(sound), bc._z(view))
            bc.incident(bc._z(sound), 1.)
            events = [event for t in cuts for event in bc.live_to(t*GRAIN_S)]
            return bc, events

        whole, events = live([39])
        for cuts in (range(1, 40), [1, 5, 7, 13, 30, 39]):
            split, other = live(cuts)
            self.assertEqual(other, events)
            for attr in ("H", "x", "Z", "lex", "trace", "_pending", "_absorbed", "ME", "MA", "MK"):
                torch.testing.assert_close(getattr(split, attr), getattr(whole, attr), atol=0, rtol=0, msg=attr)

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

    def test_coherence_tracks_phase_continuity_across_a_grain(self):
        from unittest.mock import patch
        torch, _ = torch_device()
        rate = 16000
        n = round(rate * GRAIN_S)
        # У всех полос одинаковая постоянная огибающая. Меняется только фаза второго зерна.
        def listen(second):
            ear = SoundStream(self.bc, rate)
            carrier = np.r_[np.ones(n, complex), second]
            with patch("hearing.stream.sosfilt", side_effect=lambda f, x, zi: (carrier, zi)):
                return torch.stack([z for z, _ in ear.feed(np.zeros(2*n))])

        steady = listen(np.ones(n))
        shifted = listen(np.full(n, 1j))
        broken = listen((-1.)**np.arange(n))
        torch.testing.assert_close(steady, shifted)
        torch.testing.assert_close(steady[0], broken[0])
        self.assertGreater(float((steady[1]-broken[1]).norm()), 0.)

    def test_recording_boundaries_are_independent_of_packets(self):
        torch, _ = torch_device()
        sr = 22050
        t = np.arange(int(sr*.22))/sr
        sound = np.sin(2*np.pi*610*t)
        x = np.r_[sound, np.zeros(int(.55*sr)), sound, .2]
        full, packets = SoundStream(self.bc), SoundStream(self.bc)
        grains, marks = full.listen(x, final=True)
        parts, saved, contacts = [], [], []
        for packet in [*np.array_split(x, 37), []]:
            waves, closures = packets.listen(packet, final=not len(packet))
            contacts.append(packets.contacts)
            saved.extend((len(parts)+i, z, wav) for i, z, wav in closures)
            parts.extend(waves)
        self.assertEqual(len(parts), len(grains))
        np.testing.assert_allclose(np.concatenate(contacts), full.contacts, atol=1e-6)
        self.assertEqual(len(saved), len(marks))
        self.assertEqual(sum(z is not None for _, z, _ in marks), 2)
        for (i, z, wav), (j, y, audio) in zip(marks, saved):
            self.assertEqual(i, j)
            self.assertEqual(z is None, y is None)
            if z is not None:
                torch.testing.assert_close(z, y, atol=1e-5, rtol=1e-4)
                np.testing.assert_array_equal(wav, audio)
        other = BeliefCore(self.bc.n, k_bonds=16)
        for bc, signal in ((self.bc, grains), (other, parts)):
            for wave, level in signal:
                bc.incident(wave, level)
                bc.live_to(bc.lived_to + GRAIN_S)
        self.assertGreater(float(self.bc.ME.norm()), 0.)
        self.assertLess(float((self.bc.ME - other.ME).norm()), 1e-4 * float(self.bc.ME.norm()))
        _, silence = SoundStream(self.bc).listen(np.zeros(sr), final=True)
        self.assertFalse(any(z is not None for _, z, _ in silence))

    def test_exchanging_inputs_moves_the_learned_response_after_reset(self):
        from memory.crystal import cut
        from memory.core import TAU_S
        torch, dev = torch_device()
        x = torch.as_tensor(cut(self.bc.n)[0][:, 1], device=dev, dtype=torch.float32)
        phase = np.random.default_rng(17).uniform(0, 2*np.pi, (4, self.bc.n))
        a, b, c, d = map(self.bc._z, phase)
        keep = np.exp(-GRAIN_S / TAU_S)
        for side in (1, -1):
            bc = BeliefCore(self.bc.n, k_bonds=16)
            # Две истории одновременно. При чтении на входе один и тот же полный образ.
            mask = .5 * (1 + side*x/x.abs().max())
            raw = 0
            for u, v in ((a, c), (b, d)):
                raw = keep*raw + mask*u + (1-mask)*v
                bc.incident(raw, 1.)
                bc.live_to(bc.lived_to + GRAIN_S)
            bc.wake_at(0)
            self.assertFalse(bc.H.any())
            before = bc._ME_tot.clone()
            for u, v, sign in ((a, b, side), (c, d, -side)):
                reply = bc._reflection(bc._lat.hop(u), 1., 1.)
                work = (reply * v.conj()).real
                self.assertGreater(float(work[sign*x > 0].mean()), float(work[sign*x < 0].mean()))
            torch.testing.assert_close(bc._ME_tot, before)

    def test_local_storage_preserves_full_cones_without_counting_meetings(self):
        from memory.crystal import cut, later, meeting_trace, continuations
        torch, dev = torch_device()
        lat = self.bc._lat
        p = cut(lat.n)[0][:, :4]
        full = p[None, :, 0] - p[:, None, 0] > np.linalg.norm(p[None, :, 1:] - p[:, None, 1:], axis=2)
        seeds = torch.eye(lat.n, dtype=torch.bool, device=dev)
        actual = later(seeds, lat.layers)
        np.testing.assert_array_equal(actual.cpu().numpy(), full)
        torch.testing.assert_close(later(seeds, lat.layers, True), actual.T)
        # Считываем две независимые ветви. Две копии одной проекции не различимы.
        roots = (~actual.any(0) & actual.any(1)).nonzero().flatten()
        a, b = roots[0], roots[-1]
        trace = meeting_trace(seeds[a] | seeds[b], lat.layers)
        self.assertEqual(trace.dtype, torch.bool)
        torch.testing.assert_close(trace | later(trace, lat.layers), actual[a] & actual[b])
        possible = continuations(seeds[a], trace, lat.layers)
        equivalent = ((actual[roots] & actual[a]) == (actual[b] & actual[a])).all(1)
        equivalent[0] = False
        torch.testing.assert_close(possible[roots], equivalent)

    def test_a_split_history_does_not_meet_itself(self):
        from memory.crystal import confluence, later
        torch, dev = torch_device()
        lat = self.bc._lat
        initial = torch.zeros(lat.n, dtype=torch.bool, device=dev)
        self.assertFalse(confluence(initial, lat.layers)[0].any())
        # Находим развилку со слиянием в самой локальной сети.
        roots = torch.where((torch.bincount(lat.past, minlength=lat.n) > 0)
                            & (torch.bincount(lat.future, minlength=lat.n) == 0))[0]
        sparks = torch.arange(lat.n, device=dev) == roots[:, None]
        area = sparks | later(sparks, lat.layers)
        incoming = torch.zeros_like(area, dtype=torch.long).index_add_(1, lat.future, area[:, lat.past].long())
        i = (incoming > 1).any(1).nonzero()[0, 0]
        count, gain = confluence(area[i], lat.layers)
        torch.testing.assert_close(count, area[i].long())
        torch.testing.assert_close(gain, sparks[i].long())

    def test_contact_order_changes_reciprocity_without_adding_energy(self):
        from memory.crystal import Resonator
        from scripts.bench_stream import ring
        lat = self.bc._lat
        sites = np.arange(16)[:, None]
        medium = Resonator(lat, sites)
        self.assertEqual(len(np.unique(sites)), sites.size)
        pulse = medium.field.new_zeros(sites.shape)
        pulse[0, 0] = 1
        self.assertTrue(medium.step(pulse).equal(pulse))
        self.assertFalse(medium.area.any())
        for frame in range(1, len(sites)):
            pulse.zero_()
            pulse[frame, 0] = 1
            medium.step(pulse[frame], ports=frame)
        self.assertFalse(medium.area[lat.weights == 0].any())
        frozen = medium.area.clone()
        h = medium.field
        medium.step(write=False)
        self.assertTrue(medium.area.equal(frozen))
        self.assertAlmostEqual(float(h.norm()), float(medium.field.norm()), places=5)
        recovered = lat.step(medium.field, backward=True, area=frozen)
        self.assertLess(float((recovered - h).norm()), 1e-5)
        medium.field.zero_()
        self.assertFalse(medium.step().any())
        power, _ = ring(lat, sites, 20, frozen)
        reverse, _ = ring(lat, sites, 20, -frozen)
        bare, _ = ring(lat, sites, 20)
        np.testing.assert_allclose(power, reverse.T, atol=1e-6)
        np.testing.assert_allclose(bare, bare.T, atol=1e-6)
        self.assertGreater(np.max(abs(power - power.T)), 1e-5)
        self.assertFalse(Resonator(lat, sites).area.any())

    def test_atlas_spacing_and_independent_stream_control(self):
        from memory.crystal import contact_sites
        from scripts.bench_stream import regions, ring, replay_pairs, regional_response
        lat = self.bc._lat
        near = contact_sites(lat.n, 2)
        far = contact_sites(lat.n, 2, spread=True)
        p, overlap = ring(lat, near, 20)
        q, separate = ring(lat, far, 20)
        pairs = np.triu_indices(len(near), 1)
        self.assertGreater(np.median(p[pairs]), np.median(q[pairs]))
        self.assertGreater(np.median(overlap[pairs]), np.median(separate[pairs]))
        # При одинаковых видах перестановка видов ничего не меняет.
        signals = self.bc.H.new_ones((2, 3, 3, 2))
        signals[1, :, 1] = 1j
        self.assertEqual(replay_pairs(lat, near, signals, pause=3), (0., 0))
        signals[1, :, 0] = -1
        self.assertGreater(replay_pairs(lat, near, signals, pause=3)[0], 0)
        # Порядок имён не меняет физику прозвонки.
        perm = np.random.default_rng(42).permutation(len(near))
        swapped, _ = ring(lat, near[perm], 20)
        np.testing.assert_allclose(swapped, p[np.ix_(perm, perm)], atol=1e-6)
        energy = regional_response(lat, near, signals, ticks=10)
        roots = regions(lat, near, energy)
        self.assertTrue((roots[near] == -1).all())
        self.assertTrue((roots >= 0).any())
        peaks = np.unique(roots[roots >= 0])
        np.testing.assert_array_equal(roots[peaks], peaks)
        np.testing.assert_array_equal(regions(lat, near[perm], energy[perm]), roots)

    def test_interference_records_only_relative_phase_on_existing_edges(self):
        from scripts.bench_stream import phase_record
        torch, dev = torch_device()
        lat = self.bc._lat
        j = int(lat.neighbors[0, 0])
        sites = torch.as_tensor([[0], [j]], device=dev)
        frame = self.bc.H.new_tensor([[1], [1j]])
        flux = phase_record(lat, sites, [frame], .98)
        self.assertAlmostEqual(float(flux[0, 0]), -1.)
        self.assertEqual(int(flux.count_nonzero()), 2)
        self.assertFalse(flux[lat.weights == 0].any())
        torch.testing.assert_close(phase_record(lat, sites, [frame.conj()], .98), -flux)
        a = phase_record(lat, sites, [frame, None, frame.conj()], .98)
        b = phase_record(lat, sites, [2j*frame, None, 2j*frame.conj()], .98)
        torch.testing.assert_close(a, b)
        self.assertLessEqual(float(a.abs().max()), 1.000001)
        # Первый поворот возникает после встречи. На свободном такте он уже действует.
        h = self.bc.H.new_zeros(lat.n)
        h[sites] = frame
        full = torch.arange(lat.n, device=dev)[:, None]
        after = .98 * lat.step(h, area=flux)
        expected = phase_record(lat, full, [h[:, None], after[:, None]], .98)
        actual = phase_record(lat, sites, [frame, None], .98, feedback=1.)
        torch.testing.assert_close(actual, expected)

    def test_contact_echo_matches_forward_interference_including_pause(self):
        from scripts.bench_stream import phase_record, phase_echo
        torch, dev = torch_device()
        lat, sites = self.bc._lat, self.bc.medium.sites
        phases = np.random.default_rng(321).uniform(0, 2*np.pi, (3, 5, *sites.shape))
        x, y, frames = torch.exp(1j*torch.as_tensor(phases, device=dev)).to(self.bc.H.dtype)
        J = phase_record(lat, sites, frames, .98)
        # Независимая проверка F†. В прямом ходе сравниваем волны внутри кристалла.
        a, b = self.bc.H.clone(), self.bc.H.clone()
        overlap = 0
        for t in range(len(x) + 7):
            a, b = .98*lat.step(a, area=J), .98*lat.step(b, area=J)
            if t < len(x):
                a[sites], b[sites] = x[t], y[t]
            overlap = overlap + (b.conj() * (1j * J * a[lat.neighbors]).sum(1)).sum()
        echo = phase_echo(lat, sites, J, x, 7, .98, area=J)
        torch.testing.assert_close((y.conj()*echo).sum(), overlap, atol=1e-4, rtol=1e-5)
        self.assertFalse(phase_echo(lat, sites, J*0, x, 7, .98).any())

    def test_mirror_cancels_empty_return_and_reverses_with_the_geometry(self):
        from scripts.bench_stream import phase_record, phase_mirror
        torch, dev = torch_device()
        lat, sites = self.bc._lat, self.bc.medium.sites
        phases = np.random.default_rng(78).uniform(0, 2*np.pi, (3, 4, *sites.shape))
        x, y, frames = torch.exp(1j*torch.as_tensor(phases, device=dev)).to(self.bc.H.dtype)
        area = phase_record(lat, sites, frames, .98, feedback=.02)
        # В одной пачке независимые среды получают одну и ту же пробу.
        empty, reply = phase_mirror(lat, sites, torch.stack([0*area, area]), x, 6)
        torch.testing.assert_close(empty, torch.zeros_like(x), atol=1e-5, rtol=0)
        self.assertGreater(float(reply.norm()), 1e-3)
        reverse = phase_mirror(lat, sites, -area, y, 6)
        torch.testing.assert_close((y.conj()*reply).sum(), -(reverse.conj()*x).sum(),
                                   atol=1e-4, rtol=1e-5)

    def test_opposed_waves_conserve_power_and_cancel_on_an_empty_lattice(self):
        from scripts.bench_stream import cavity, paired_step, phase_record
        torch, dev = torch_device()
        lat, sites = self.bc._lat, self.bc.medium.sites
        phases = np.random.default_rng(45).uniform(0, 2*np.pi, (8, *sites.shape))
        x = torch.exp(1j*torch.as_tensor(phases, device=dev)).to(self.bc.H.dtype)
        trace = phase_record(lat, sites, x, .98, paired=True)
        torch.testing.assert_close(trace, phase_record(lat, sites, x, .98), atol=1e-5, rtol=1e-4)
        area = .02 * phase_record(lat, sites, x, .98, feedback=.02, paired=True)
        step = paired_step(lat, area)
        h = x.new_zeros(2, lat.n)
        emitted = 0
        for frame in x:
            h = step(h)
            emitted = emitted + h[:, sites].abs().square().sum()
            h[:, sites] = frame / np.sqrt(2)
        power = h.abs().square().sum()
        torch.testing.assert_close(power + emitted, x.abs().square().sum())
        for _ in range(8):
            h = step(h)
        torch.testing.assert_close(h.abs().square().sum(), power)
        # Обмен слоями сохраняет вход, меняет знак разностного выхода.
        empty, result, reverse = cavity(lat, sites, torch.stack([0*area, area, -area]), x, 8)
        self.assertFalse(empty.any())
        self.assertGreater(float(result.norm()), 1e-6)
        torch.testing.assert_close(result, -reverse)

    def test_cut_is_reversible_and_does_not_change_shared_geometry(self):
        torch, _ = torch_device()
        bc = self.bc
        lat = bc._lat
        wave = bc._z(np.arange(lat.n))
        active = lat.step(wave)
        blocked = torch.zeros_like(wave.real, dtype=torch.bool)
        blocked[bc.medium.sites[0]] = True
        split = lat.step(wave, blocked=blocked)
        self.assertGreater(float((active - split).norm()), 0)
        torch.testing.assert_close(split[blocked], wave[blocked])
        torch.testing.assert_close(lat.step(split, backward=True, blocked=blocked), wave)
        torch.testing.assert_close(lat.step(wave), active)

    def test_motor_read_observes_without_teaching_or_exploration(self):
        bc = self.bc
        channels = ["руль", "газ"]
        bc.H.copy_(bc._z(np.arange(bc.n)))
        bc.motor_step(channels)
        bc.motor_step(channels, reward=1.)
        predicted = bc.motor_read(channels)
        self.assertTrue(any(predicted.values()))
        self.assertIsNone(bc._EM)
        self.assertEqual(predicted, bc.motor_step(channels, explore=0.))
        before = bc._EM.clone()
        bc.motor_read(channels, cue=bc.H.conj())
        self.assertTrue(before.equal(bc._EM))

    def test_contact_readout_recovers_each_driven_view(self):
        bc = self.bc
        phases = np.random.default_rng(13).uniform(0, 2*np.pi, (8, bc.n))
        for i, p in enumerate(phases):
            bc._alloc(f"вещь:{i}", p)
        for i, p in enumerate(phases):
            bc.wake_at(0)
            bc.input(THING, p, 0, 3*GRAIN_S, key=f"вещь:{i}")
            bc.live_to(3*GRAIN_S)
            scores = bc.x[:len(phases)].cpu().numpy()
            self.assertGreater(scores[i], np.delete(scores, i).max())

    def test_live_contacts_leave_geometry_in_the_binary_bundle(self):
        import io
        from house.bundle import _pack_binary, _unpack_binary
        bc = self.bc
        a, b = np.random.default_rng(12).uniform(0, 2*np.pi, (2, bc.n))
        eye, ear, skin = bc.medium.sites
        bc.incident(bc._z(a), 1.)
        bc.live_to(GRAIN_S)
        self.assertEqual(int(bc.H.count_nonzero()), len(ear))
        self.assertTrue(bc.H[ear].abs().all())
        bc.input(THING, b, GRAIN_S, 2*GRAIN_S)
        bc.live_to(2*GRAIN_S)
        self.assertTrue(bc.H[eye].abs().all())
        bc.feel("тело:бок", a, 2*GRAIN_S, 3*GRAIN_S, 10.)
        bc.live_to(3*GRAIN_S)
        self.assertTrue(bc.H[skin].abs().all())
        before = bc.medium.area.clone()
        self.assertGreater(float(before.norm()), 0)
        file = io.BytesIO()
        _pack_binary({"soul": {"belief_core": bc.to_dict()}, "hearing": {"codes": {}}}, file)
        state = _unpack_binary(file)["soul"]["belief_core"]
        loaded = BeliefCore.from_dict(state)
        self.assertFalse(loaded.H.any())
        self.assertTrue(loaded.medium.area.equal(before))
        probe = bc._z(a)
        learned = loaded._lat.step(probe, area=loaded.medium.area)
        self.assertGreater(float((learned - loaded._lat.step(probe)).norm()), 0)
        state.pop("crystal_area")
        self.assertFalse(BeliefCore.from_dict(state).medium.area.any())

    def test_contact_spreads_before_a_local_trace_can_form(self):
        from memory.crystal import contact_sites
        torch, dev = torch_device()
        bc = self.bc
        sites = contact_sites(bc.n, spread=True)
        self.assertEqual(len(np.unique(sites)), 3)
        outside = torch.ones(bc.n, dtype=torch.bool, device=dev)
        outside[torch.as_tensor(sites, device=dev)] = False
        phases = np.random.default_rng(13).uniform(0, 2*np.pi, (1, 3, 3, bc.n))
        signals = torch.exp(1j * torch.as_tensor(phases, device=dev)).to(bc.H.dtype)
        for pulse in signals[0]:
            front = torch.zeros_like(pulse)
            for row, site in enumerate(sites[:, 0]):
                front[row, site] = pulse[row, site] / np.sqrt(3)
            bc.incident(front.sum(0), 1.)
            bc.live_to(bc.lived_to + GRAIN_S)
        bc.wake_at(0)
        self.assertGreater(bc._ME_tot.norm().item(), 0)
        self.assertFalse(bc._ME_tot[outside].any())
        # Сырой ME видит вход, а поворот живого поля остаётся и в глубине.
        outside[bc.medium.sites] = False
        self.assertGreater(float(bc.medium.area[outside].norm()), 0)
        # При замороженных связях ход суммы равен сумме свободных ходов.
        parts = signals[0, 0].clone()
        parts[:, outside] = 0
        total = parts.sum(0)
        for _ in range(32):
            parts = bc._lat.step(parts, area=bc.medium.area)
            total = bc._lat.step(total, area=bc.medium.area)
        torch.testing.assert_close(parts.sum(0), total)
        self.assertGreater(float(total[outside].norm()), 0)

    def test_one_field_retains_pairing_until_reset(self):
        from memory.crystal import lattice
        from scripts.bench_stream import port_echo
        torch, _ = torch_device()
        bc = self.bc
        lat = lattice(bc.n, 16, omega=24., order=12)
        self.assertIsNot(lat, lattice(bc.n, 16, omega=24., order=6))
        rng = np.random.default_rng(42)
        ports = torch.stack([bc._z(row) for row in rng.uniform(0, 2*np.pi, (8, bc.n))])
        for pairs in ([1, 3, 0, 2], [3, 0, 2, 1]):
            h = torch.zeros_like(bc.H)
            for i, gap in enumerate((27, 19, 32, 100)):
                h = h + ports[i] + ports[4 + pairs[i]]
                for _ in range(gap):
                    h = lat.step(h)
            # Считывание получает только поле и выходы. Моменты входа ему неизвестны.
            trace = port_echo(lat, h, ports, 256)
            # Сопряжённый ход используется только как независимая проверка.
            ref = h
            for tick in range(16):
                torch.testing.assert_close(trace[:, tick] / bc.n, ports.conj() @ ref / bc.n)
                ref = lat.step(ref, backward=True)
            trace = trace / trace.norm(dim=1, keepdim=True)
            same = (trace[:4] @ trace[4:].conj().T).real
            self.assertEqual(same.argmax(1).tolist(), pairs)
        self.assertFalse(port_echo(lat, h*0, ports, 8).any())

    def test_later_pulse_catches_up_and_transfers_energy(self):
        from memory.crystal import lattice
        torch, _ = torch_device()
        lat = lattice(self.bc.n, 16, omega=24., order=12)
        pulse = self.bc._z(np.random.default_rng(19).uniform(0, 2*np.pi, lat.n))
        # Одна и та же слабая связь всё время. Знак второго входа меняет направление тока.
        c, s = np.cos(.001), np.sin(.001)
        for delay, sign in ((32, 1), (91, -1)):
            a, b = pulse, pulse * 0
            flow = []
            for t in range(1, 3*delay + 1):
                if t == delay + 1:
                    b = b + sign * pulse
                    energy = a.norm()**2 + b.norm()**2
                u, v = lat.step(a), lat.step(lat.step(b))
                a, b = c*u - s*v, s*u + c*v
                flow.append(b.norm()**2 - v.norm()**2)
            torch.testing.assert_close(a.norm()**2 + b.norm()**2, energy, rtol=3e-5, atol=0)
            self.assertEqual(int((sign * torch.stack(flow)).argmax()) + 1, 2*delay)

    def test_a_meeting_can_be_a_parent_until_paths_end(self):
        from itertools import product
        from scripts.bench_stream import Meetings
        torch, dev = torch_device()
        lat = self.bc._lat
        # У двух групп с противоположным произведением знаков совпадают все
        # распределения на любом неполном наборе тактов. Выделяем вклад всей цепи.
        signs = torch.tensor(list(product((-1., 1.), repeat=6)), device=dev)
        for cls in (SoundStream, Meetings):
            stream = cls(self.bc)
            silence = torch.zeros_like(self.bc.H)
            stream.history = [silence.expand(len(signs), -1)] * lat.delays[-1]
            expected = torch.ones_like(silence)
            for k, j in enumerate(signs.T, 1):
                event = stream.interfere(j[:, None])
                if k == 1:
                    continue
                expected = lat.arrive([expected] + [silence] * (lat.delays[-1]-1))
                joint = (event * signs[:, :k].prod(1, keepdim=True)).mean(0)
                torch.testing.assert_close(joint, expected if cls is Meetings or k == 2 else silence)
                self.assertEqual(bool(expected.any()), k <= 5)

    def test_direction_in_a_single_real_channel(self):
        from memory.crystal import encounters

        def read(signal):
            a = np.sign(np.diff(np.abs(signal)))[:, None]
            k = np.arange(1, 6)
            i = np.zeros_like(k)
            pair = encounters(a, a, i, i, k)
            chain = encounters(a[:-1], a[:-1]*a[1:], i, i, k)
            return pair, chain

        signal = np.array([0., 3., 2., -1., 6., 7., 8., 9., 4., 2.])
        pair, chain = read(signal)
        back, reverse = read(signal[::-1])
        np.testing.assert_array_equal(pair, back)
        self.assertFalse(np.array_equal(chain, reverse))
        np.testing.assert_array_equal(chain, read(-signal)[1])

        from scripts.bench_stream import Meetings, order_readout
        torch, _ = torch_device()
        batch = np.stack((signal, signal[::-1], -signal))
        a, b, _ = order_readout(SoundStream(self.bc), batch, 5)
        torch.testing.assert_close(a, b)
        a, b, inverted = order_readout(Meetings(self.bc), batch, 5)
        torch.testing.assert_close(a, inverted)
        self.assertGreater(float((a-b).norm()), 0.)

    def test_direction(self):
        torch, _ = torch_device()
        a, b = SoundStream(self.bc), SoundStream(self.bc)
        i, j = self.bc._lat.past[0], self.bc._lat.future[0]
        u, v = torch.zeros_like(a.trace), torch.zeros_like(a.trace)
        u[i], v[j] = 1, 1
        self.assertFalse(a.interfere(u).any())
        self.assertTrue(a.interfere(v).any())
        self.assertFalse(b.interfere(v).any())
        self.assertFalse(b.interfere(u).any())

    def test_order_without_rows_or_boundaries(self):
        from memory.core import TAU_S
        torch, _ = torch_device()
        z, y = [self.bc._z(p) for p in np.random.default_rng(52).uniform(0, 2*np.pi, (2, self.bc.n))]
        keep = np.exp(-GRAIN_S / TAU_S)

        def run(x, target, gap=False):
            bc = BeliefCore(self.bc.n, k_bonds=16)
            bc.incident(x, 1.)
            bc.live_to(GRAIN_S)
            self.assertEqual(bc.now().mass(), 0.)
            if gap:
                bc.live_to(2*GRAIN_S)
            bc.incident(target + keep*x, 1.)
            bc.live_to(bc.lived_to + GRAIN_S)
            self.assertEqual(bc._m, 0)
            return bc

        bc = run(z, y)
        self.assertGreater(float((y.conj() @ bc._bond_read(bc._ME_tot, z)).real), 0.)
        torch.testing.assert_close(bc._ME_tot, -run(y, z)._ME_tot)
        torch.testing.assert_close(run(z, z)._ME_tot, bc.ME[0]*0)
        self.assertEqual(run(z, y, gap=True).now().mass(), 0.)
        old = bc.ME.clone()
        bc.wake_at(0)
        bc.incident(z, 1.)
        bc.live_to(GRAIN_S)
        torch.testing.assert_close(bc.ME, old)

    def test_order_returns_in_the_field_without_rows_or_new_input(self):
        from memory.core import TAU_S
        torch, _ = torch_device()
        keep = np.exp(-GRAIN_S / TAU_S)
        bc = self.bc
        a, b = [bc._z(p) for p in np.random.default_rng(17).uniform(0, 2*np.pi, (2, bc.n))]

        def hear(bc, front):
            bc.incident(front, 1.)
            bc.live_to(bc.lived_to + GRAIN_S)

        def response(bc):
            bc.wake_at(0)
            hear(bc, a)
            old = bc.ME.clone()
            free = bc._lat.step(bc.H, area=bc.medium.area)
            bc.live_to(2 * GRAIN_S)
            change = bc.H - keep * free
            self.assertTrue(bool((bc.H.abs() <= free.abs() + 1e-6).all()))
            # Без нового входа фронт проходит один раз и не пишет сам себя.
            tail = bc._lat.step(bc.H, area=bc.medium.area) * keep
            bc.live_to(3 * GRAIN_S)
            torch.testing.assert_close(bc.H, tail)
            torch.testing.assert_close(bc.ME, old)
            return float((b.conj() @ change).real)

        self.assertEqual(response(bc), 0.)
        for x, y, sign in ((a, b, 1), (b, a, -1)):
            bc = BeliefCore(self.bc.n, k_bonds=16)
            for repeat in range(3):
                bc.wake_at(0)
                hear(bc, x)
                hear(bc, keep*x + y)
                if repeat == 0:
                    first = sign * response(bc)
                    self.assertGreater(first, 0.)
            bc.wake_at(0, slept=28800)
            self.assertGreater(sign * response(bc), first)
            self.assertEqual(bc._m, 0)

    def test_familiarity_ignores_the_return_path_of_the_lattice(self):
        bc = BeliefCore(512, k_bonds=16)
        rng = np.random.default_rng(20261219)
        waves = [bc._z(ph) for ph in rng.uniform(0, 2*np.pi, (256, bc.n))]
        for z in waves[:128]:
            bc._bond_write_both(bc.MK[0], bc._MK_tot, z, z)
        self.assertFalse(bc.familiarity(waves[0])["deja_vu"])
        bc.wake_at(0, slept=28800)
        first = [bc.familiarity(z) for z in waves]
        self.assertGreater(sum(x["deja_vu"] for x in first[:128]), 96)
        self.assertFalse(any(x["deja_vu"] for x in first[128:]))
        # Добавить только геометрию возврата. После загрузки ответ должен сохраниться.
        bc.MK[1] += 2 * bc._lat.reverse
        restored = BeliefCore.from_dict(bc.to_dict())
        np.testing.assert_allclose([restored.familiarity(z)["z_score"] for z in waves],
                                   [x["z_score"] for x in first], atol=1e-4)

    def test_fast_noise_and_sleep_on_the_same_bonds(self):
        from memory.night import Night
        torch, _ = torch_device()
        bc = self.bc
        for _ in range(24):
            bc._deposit(bc.ME[0], bc._ME_tot, torch.ones_like(bc._ME_tot))

        def sensitivity():
            before = bc._ME_tot.clone()
            bc._deposit(bc.ME[0], bc._ME_tot, torch.ones_like(before))
            return float((bc._ME_tot - before).real.mean())

        self.assertLess(sensitivity(), .5)
        mass = bc.now().mass()
        bc = BeliefCore.from_dict(bc.to_dict())
        bc.wake_at(0, slept=8*3600)
        self.assertGreater(bc.now().mass(), .95*mass)
        self.assertGreater(sensitivity(), .95)
        torch.testing.assert_close(bc._ME_tot, bc._water(bc.ME))
        clock = Night(0)
        clock.woke(bc.now().mass())
        self.assertEqual(clock.pressure(bc.now().mass()), 0.)
        saved = clock.to_dict()
        clock = Night(0)
        clock.wake(saved)
        self.assertEqual(clock.mass_waking, bc.now().mass())

    def test_simultaneous_waves_see_the_same_field(self):
        torch, _ = torch_device()
        a, b = np.random.default_rng(24).uniform(0, 2*np.pi, (2, self.bc.n))
        waves = [(self.bc._z(a), 0.8), (self.bc._z(a + b/4), 0.6)]
        other = BeliefCore(n_units=self.bc.n, k_bonds=16)
        for bc, inputs in ((self.bc, waves), (other, waves[::-1])):
            for _ in range(3):
                for wave, strength in inputs:
                    bc.incident(wave, strength)
                bc.live_to(bc.lived_to + GRAIN_S)
        self.assertGreater(float(other.H.norm()), 0)
        for name in ("H", "_MA_tot", "_ME_tot", "_forecast", "_pending"):
            torch.testing.assert_close(getattr(self.bc, name), getattr(other, name))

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
