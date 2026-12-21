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

    def test_turns_are_local_and_confirmed_without_looking_ahead(self):
        from body.anatomy import turns
        rows = np.array([[0, 0], [1, 0], [2, 1j], [2, 1j], [3, -1j], [1, 0]])
        expected = [[0, 0], [1, 0], [0, 1], [0, 0], [0, 1], [1, 1]]
        for n in range(1, len(rows)+1):
            np.testing.assert_equal(list(turns(iter(rows[:n] * [7, .5]))), expected[:n])

    def test_pcm_and_video_return_from_the_same_order_without_timestamps(self):
        from heapq import merge
        from body.anatomy import EventPort
        audio = EventPort(self.body, self.organs.inputs['ear'][:3])
        eye = EventPort(self.body, self.organs.inputs['eye'][:13], (1, 2, 3))
        wave = np.array([0, 0, -12, -12, 9, -4, 0, 0], np.int16)
        frames = np.array([[[[255, 1, 0], [0, 0, 1]]], [[[1, 2, 3], [4, 5, 6]]]], np.uint8)
        frames = np.repeat(frames, 2, axis=0)
        events = list(merge(audio.encode(wave), eye.encode(frames)))
        self.assertEqual(len(events), len(set(events)))
        only_places = [(None, i) for _, i in events]
        np.testing.assert_equal(list(audio.decode(only_places)), wave)
        np.testing.assert_equal(list(eye.decode(only_places)), frames)
        self.assertEqual(list(audio.decode(audio.encode([]))), [])
        self.assertRaises(ValueError, list, audio.decode(list(audio.encode(wave[:3]))[:-1]))

    def test_exchange_occupies_first_available_events_inside_each_cone(self):
        from body.anatomy import EventPort
        b = self.body
        port = EventPort(b, self.organs.inputs['eye'][:5], (2,))
        src, up, down, right, left = port.sites
        rows = np.array([[3, -2], [3, -2], [1, 1]], np.int16)
        actual = list(port.encode(rows))
        dist = np.linalg.norm(b.xyz - b.xyz[src], axis=1)
        layers = b._layers()
        start = next(t for t, sites in layers if src in sites)
        expected = [(start, src)]
        for needed in ({up: 3, left: 2}, {}, {down: 2, right: 3}):
            packet = []
            for t, sites in layers:
                if not any(needed.values()) and src in sites and all(t-s > dist[i] for s, i in packet):
                    break
                for i in needed:
                    if needed[i] and t-start > dist[i] and i in sites:
                        packet.append((t, i))
                        needed[i] -= 1
            expected.extend(packet)
            expected.append((t, src))
            start = t
        self.assertEqual(actual, expected)
        arrivals = [len(seen) for _, seen in b.arrivals(actual, src)]
        self.assertEqual(arrivals, [0, 5, 0, 5])
        self.assertEqual(self.body.time, 0)

    def test_static_sight_does_not_keep_firing(self):
        from types import SimpleNamespace
        a = self.organs
        z = np.zeros((*a.pixel.shape, 1), complex)
        z[0, 0] = 1
        sight = SimpleNamespace(z=z, seen=np.ones(a.pixel.shape, bool), fine=None)
        a.see([sight]*10)
        self.assertEqual(list(self.body.impulses()), [(0., a.inputs['eye'][a.pixel[0, 0]])])

    def test_same_cue_after_a_different_past_on_every_ear_eye_pair(self):
        from memory.crystal import _covers
        b, a = self.body, self.organs
        ear, eye = a.inputs['ear'], a.inputs['eye']
        gaze = a.outputs['gaze'][len(a.outputs['gaze'])//2]
        visits = {i: [] for i in [*ear, *eye, gaze]}
        for t, i, _ in b:
            if t > 120:
                break
            if i in visits:
                visits[i].append((t, i))

        def after(i, event):
            t, j = event
            d = np.linalg.norm(b.xyz[i] - b.xyz[j])
            return next(p for p in visits[i] if p[0] - t > d)

        def depths(events):
            # Только подмножество входов и одна точка чтения на выходе.
            points = np.array([[t, *b.xyz[i]] for t, i in events])
            sites, _, _, _, depth = _covers(points)
            return depth[sites].ravel().tolist()

        for x in ear:
            mid = len(visits[x])//2
            late, repeat = visits[x][mid:mid+2]
            tail = [late, repeat, after(gaze, repeat)]
            for y in eye:
                before = visits[y][0]
                sound = after(x, before)
                # Один ранний вход в том же месте или на другой грани.
                # Сколько добавляет звук к глубине одного и того же выхода?
                for cue, expected in ((visits[x][1], [1, 0]), (sound, [1, 1])):
                    out = max(after(gaze, before), after(gaze, cue))
                    gain = [depths([h, cue, out])[-1] - depths([h, out])[-1]
                            for h in (visits[x][0], before)]
                    self.assertEqual(gain, expected)

                # Зрительное событие либо до первого звука, либо после.
                between = after(y, sound)
                first = after(x, between)
                for image, new in ((before, set()), (between, {between})):
                    history = sorted([image, sound])
                    self.assertEqual(depths(history + tail), [0, 1, 2, 3, 4])
                    for cue in (first, late):
                        heard = list(b.arrivals(history + [cue, repeat], x))
                        self.assertEqual(heard[-2:], [(cue[0], new), (repeat[0], set())])
                    # Непрерывный наблюдатель видит ровно то же событие раньше.
                    all_visits = sorted([image, *visits[x]])
                    seen = [(t, s) for t, s in b.arrivals(all_visits, x) if s]
                    self.assertEqual(seen, [(after(x, image)[0], {image})])
                # Два несравнимых события. Сортировка по t не даёт причинности.
                for k in (0, 1):
                    image = visits[y][k]
                    history = sorted([image, visits[x][1-k]])
                    self.assertEqual(list(b.arrivals(history + [late], x))[-1][1], {image})
                    self.assertEqual(depths(history + tail), [0, 0, 1, 2, 3])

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
            self.assertEqual(np.count_nonzero(xyz[i] != xyz[j]), 1)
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

    def test_cochlea_packet_boundaries_do_not_change_contact_events(self):
        from itertools import islice
        from body.anatomy import Anatomy
        from memory.crystal import CrystalBody

        def run(packets):
            body = CrystalBody(5)
            organs = Anatomy(body)
            organs.hear(packets)
            samples = []
            while body._sources:
                t, i, value = next(body)
                if value:
                    self.assertIn(i, organs.inputs['ear'])
                    samples.append((t, i, value))
            self.assertTrue(samples)
            self.assertTrue(all(z == 0 for _, _, z in islice(body, len(body.xyz))))
            return samples

        x = np.sin(np.arange(32))
        self.assertEqual(run([x]), run([x[:3], [], x[3:19], x[19:]]))

    def test_ear_events_are_independent_of_each_bands_phase_and_gain(self):
        from unittest.mock import patch
        rng = np.random.default_rng(64)
        z = rng.normal(size=(2, 48, 5))
        wave = z[0] + 1j*z[1]
        scale = np.exp(rng.normal(size=5) + 1j*rng.uniform(-np.pi, np.pi, 5))

        def read(packets):
            with patch.object(self.organs.cochlea, 'bands', lambda x: x.T):
                return np.array(list(self.organs.ear_events(packets)))

        baseline = read([wave])
        self.assertTrue(baseline.any() and not baseline.all())
        np.testing.assert_equal(read(np.split(wave*scale, [1, 15, 15, 39])), baseline)

    def test_ear_ringdown_does_not_keep_firing_in_silence(self):
        sr = self.organs.cochlea.sr
        tone = np.sin(2*np.pi*440*np.arange(sr//10)/sr)
        silence = np.zeros(sr//2)
        events = np.array(list(self.organs.ear_events([tone, silence])))
        self.assertTrue(events[:len(tone)].any())
        self.assertTrue(events[len(tone):].any())
        self.assertFalse(events[-sr//4:].any())

    def test_high_tone_survives_in_its_own_carrier_frame(self):
        from hearing.stream import Cochlea
        from hearing.cochlea import PICKUP_HZ
        for sr in (8000, 22050, 48000):
            ear = Cochlea(sr)
            t = np.arange(sr//10) / sr
            drive = np.empty((PICKUP_HZ//10, len(ear.hz)), complex)
            list(ear.bands(np.sin(2*np.pi*ear.hz[-1]*t), drive))
            steady = abs(drive[len(drive)//2:].mean(0))
            self.assertEqual(steady.argmax(), len(ear.hz)-1)
            self.assertGreater(steady[-1], .45)


class OrderTests(TestCase):
    def test_single_impulse_has_no_automatic_retransmission(self):
        from itertools import islice
        from memory.crystal import CrystalBody
        b = CrystalBody(.1, 1.1)
        self.assertEqual(len(b.xyz), 1)
        # На цепи есть единственная прямая связь к следующему событию.
        response = b.propagate([(0., 0)]*2)
        np.testing.assert_equal([y.item() for _, _, _, y in islice(response, 12)], [1, 1] + [0]*10)

    def test_wavecore_is_a_window_of_the_stream_including_shadow(self):
        from memory.crystal import CrystalBody, crystal, cut, N_UNITS
        from body.anatomy import Anatomy
        body = CrystalBody.wavecore()
        p, star = crystal([(-3.2, 3.2)]*4 + [(-1., 1.)]*6, 1.98, shadow=True)
        rank = np.argsort(np.linalg.norm(p, axis=1))[:N_UNITS]
        actual, shadow = cut(N_UNITS)
        np.testing.assert_array_equal(actual, p[rank])
        np.testing.assert_array_equal(shadow, star[rank])
        for t, sites in body._layers():
            if t > 3.2:
                break
            np.testing.assert_array_equal(body.places[sites], p[p[:, 0] == t, 1:])
        organs = Anatomy(body)
        contacts = np.concatenate([*organs.inputs.values(), *organs.outputs.values()])
        self.assertEqual(len(np.unique(contacts)), len(contacts))
        self.assertFalse(body.places[contacts, 3:].any())
        self.assertEqual(len(body.central), 565)

    def test_stream_matches_empty_intervals_in_the_full_order(self):
        from itertools import islice
        from memory.crystal import CrystalBody
        for inner in (0., 1.):
            b = CrystalBody(1., 1.1, inner=inner)
            layers = list(islice(b._layers(), 18))
            events = [(t, j) for t, sites in layers for j in sites]
            t, sites = map(np.array, zip(*events))
            xyz = b.xyz[sites]
            # Независимый перебор, включая молчащие события и тонкие копии.
            before = t[None, :] - t[:, None] > np.linalg.norm(xyz[:, None] - xyz, axis=2)
            direct = before & ~(before @ before)
            source = [0, len(layers[0][1])-1, len(events)//2]
            response = b.propagate([events[k] for k in source])
            actual = np.vstack([y-x for _, _, x, y in islice(response, len(layers))])
            np.testing.assert_equal(actual[:, 0], direct[source].sum(0))

    def test_coincident_sources_are_distinct_and_have_identical_successors(self):
        from itertools import islice
        from memory.crystal import CrystalBody
        b = CrystalBody.wavecore(256)
        c = b.contact(0, 0, 0)
        other = np.flatnonzero(~b.xyz.any(1) & b.places[:, 3:].any(1))[0]
        first = [(0., c), (0., other)]
        scalar = b.propagate(first)
        split = b.propagate(first, inputs=[c, other])
        arrived = False
        for (t, i, _, y), (s, j, _, z) in islice(zip(scalar, split), 30):
            self.assertEqual(t, s)
            np.testing.assert_array_equal(i, j)
            np.testing.assert_allclose(y[:, 0], z.sum(1), atol=1e-14)
            if t == 0:
                np.testing.assert_array_equal(z[i == other], [[0, 1]])
                np.testing.assert_array_equal(z[i == c], [[1, 0]])
            else:
                np.testing.assert_array_equal(z[:, 0], z[:, 1])
                arrived |= bool(z.any())
        self.assertTrue(arrived)

    def test_two_loops_and_one_connection_form_a_four_step_orbit(self):
        from memory.crystal import CrystalBody
        from scripts.bench_stream import Circulation
        b = CrystalBody(1., 1.5, inner=1.)
        cell = Circulation(b)
        # Оставляем по одной петле с каждой стороны центральной линии.
        center = np.flatnonzero(~b.xyz.any(axis=1))
        rank = np.count_nonzero(b.places[center, 3:], axis=1)
        link, outer, inner = (center[rank == k][0] for k in range(3))
        sites = np.array([link, outer, inner])
        cell.motion[outer, 0] = 1.
        for t, target in enumerate((cell.partner[link], inner, link, outer)):
            cell.scatter(t, sites, [])
            np.testing.assert_equal(np.flatnonzero(cell.motion[:, 0]), [target])
            self.assertEqual(cell.motion[target, 0], 1.)

    def test_exchange_requires_two_unique_choices_in_strict_future(self):
        from scripts.bench_stream import Circulation
        x = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        v = np.array([[.5, 0., 0.], [-.5, 0., 0.], [0., -.5, 0.]])

        def pairs(times):
            return list(zip(*Circulation._pairs(x, v, np.array(times))))

        self.assertEqual(pairs([2., 2., 2.]), [(0, 1)])
        v[1, 0] = -1.
        self.assertFalse(pairs([2., 1., 2.]))  # граница второго конуса
        v[0, 1] = .5
        self.assertFalse(pairs([2., 2., 2.]))  # два равноправных продолжения
        v[0, 0] = 0.
        self.assertEqual(pairs([2., 2., 2.]), [(0, 2)])

    def test_circulation_exchanges_only_existing_motion_between_cells(self):
        from memory.crystal import CrystalBody
        from scripts.bench_stream import Circulation
        b = CrystalBody(1., 1.5, inner=1.)
        cells = Circulation(b)
        x, y = b.contact(0, 0, 0), b.contact(1, 0, 0)
        sites = np.array([x, y])
        cells.scatter(0., sites, [])
        cells.motion[sites, 0] = [.5, -.5]
        cells.scatter(2., sites, [])
        self.assertEqual(len(cells.contacts[0]), 1)
        np.testing.assert_equal(cells.motion[cells.partner[sites], 0], [-.5, .5])
        self.assertEqual((cells.motion**2).sum(), .5)
        cells.scatter(4., sites, [])
        self.assertEqual(len(cells.contacts[0]), 0)

    def test_circulation_balances_internal_and_external_motion(self):
        from itertools import islice
        from memory.crystal import CrystalBody
        from scripts.bench_stream import Circulation
        b = CrystalBody(1., 1.5, inner=1.)
        cell = Circulation(b)
        xyz, _ = b.projection
        events = [(0., i) for i in b.central]
        for t, sites, _, links in islice(b.links(events), 20):
            before = (cell.motion**2).sum()
            twice = cell.scatter(t, sites, links)
            after = (cell.motion**2).sum()
            for s, source, dst in links:
                incoming = (xyz[dst] - b.xyz[source]) / (t - s)
                before += (incoming**2).sum()
                after += ((twice[dst] - incoming)**2).sum()
            self.assertAlmostEqual(before, after)

    def test_circulation_moves_in_silence_and_changes_the_same_probe(self):
        from itertools import islice
        from memory.crystal import CrystalBody
        from scripts.bench_stream import Circulation
        b = CrystalBody(1., 1.5, inner=1.)
        src = b.contact(-1, 0, 0)
        visits = [(t, src) for k, (t, i) in enumerate(islice(b._layers(), 90))
                  if src in i and (k < 10 or k >= 75)]
        history, free, blank = (Circulation(b) for _ in range(3))
        xyz, _ = b.projection
        point = history.node % len(xyz)
        moved = changed = False
        for k, (t, sites, _, links) in enumerate(islice(b.links(visits), 95)):
            history.scatter(t, sites, links)
            if k == 34:
                saved = history.motion.copy()
                free.motion[:] = saved
                free.last[:] = history.last
            elif 35 <= k < 75:
                self.assertFalse(links)
                moved |= not np.allclose(history.motion, saved)
                # Без обмена обе величины сохраняются и локально.
                self.assertFalse(len(history.contacts[0]))
                delta = np.zeros((len(xyz), 4))
                np.add.at(delta, point, np.c_[history.motion - saved,
                          (history.motion**2 - saved**2).sum(axis=1)])
                np.testing.assert_allclose(delta, 0., atol=1e-12)
                free.scatter(t, sites, [])
            elif k >= 75:
                free.scatter(t, sites, [])
                blank.scatter(t, sites, links)
                changed |= not np.allclose(history.motion - free.motion, blank.motion)
                # На этом малом примере вклад прошлого частично уходит в пробу.
                self.assertLessEqual(np.linalg.norm(history.motion - blank.motion),
                                     np.linalg.norm(saved) + 1e-12)
        self.assertTrue(moved and changed)

    def test_output_sums_only_coincident_lines_without_merging_internal_paths(self):
        from itertools import islice
        from types import SimpleNamespace
        from memory.crystal import CrystalBody
        from scripts.bench_stream import path_response
        for inner in (0., 1.):
            b = CrystalBody(1., 1.1, inner=inner)
            src = b.contact(0, 0, 0)
            inputs = [src, b.contact(-1, 0, 0)]
            organs = SimpleNamespace(body=b, inputs=dict(enumerate(inputs)), outputs={'all': b.central})
            events = [(0., site) for site in inputs]
            raw = b.propagate(events, inputs=inputs)
            read = path_response(organs, organs.inputs, events)
            joint = np.zeros((2, 2))
            for (t, sites, _, y), (s, outputs, total, _) in islice(zip(raw, read), 12):
                self.assertEqual(t, s)
                joint += y.T @ y
                np.testing.assert_allclose(total, joint)
                ports, values = outputs['all']
                np.testing.assert_array_equal(ports, np.intersect1d(sites, b.central))
                for port, value in zip(ports, values):
                    same = (b.xyz[sites] == b.xyz[port]).all(axis=1)
                    np.testing.assert_allclose(value, y[same].sum(0))

    def test_joint_paths_and_direction_from_one_pass_through_the_organs(self):
        from itertools import islice
        from memory.crystal import CrystalBody
        from body.anatomy import Anatomy
        from scripts.bench_stream import path_response
        body = CrystalBody.wavecore()
        a = Anatomy(body)
        ear, eyes = a.inputs['ear'][0], a.inputs['eye']
        eye = eyes[np.argmin(np.linalg.norm(body.xyz[eyes]-body.xyz[ear], axis=1))]
        times = [t for t, i in islice(body._layers(), 32) if ear in i and eye in i]

        def read(first, second, gap):
            events = [(0., first), (gap, second)]
            response = path_response(a, ('ear', 'eye'), events)
            for t, outputs, joint, direction in islice(response, 32):
                np.testing.assert_equal(direction, -direction.T)
            return joint[0, 1], direction[0, 1]

        # Две ветви уже встретились, но ни один вход не был в прошлом другого.
        overlap, turn = read(ear, eye, times[1])
        self.assertGreater(overlap, 0.)
        self.assertEqual(turn, 0.)
        gap = next(t for t in times if t > np.linalg.norm(body.xyz[ear]-body.xyz[eye]))
        overlap, turn = read(ear, eye, gap)
        self.assertGreater(overlap, 0.)
        self.assertLess(turn, 0.)
        np.testing.assert_allclose(read(eye, ear, gap), [overlap, -turn])
        # После промежуточного события прямой связи уже нет.
        np.testing.assert_equal(read(ear, eye, times[16]), (0., 0.))

    def test_live_input_and_replayed_crossings_share_the_same_propagator(self):
        from itertools import islice
        from body.anatomy import EventPort
        from memory.crystal import CrystalBody
        b = CrystalBody.wavecore(256)
        sites = b.central[:3]
        port = EventPort(b, sites)
        events = list(port.encode(np.array([1, -2, 0], np.int16)))
        emitted = set(events)
        for site in sites:
            b.connect(site, lambda t, i=site: (t, i) in emitted)
        replay = b.propagate(events)
        live = b.propagate(inputs=[sites])
        for (t, ids, x, y), (s, js, u, v) in islice(zip(replay, live), 80):
            self.assertEqual(t, s)
            np.testing.assert_array_equal(ids, js)
            np.testing.assert_array_equal(x, u)
            np.testing.assert_allclose(y, v, atol=1e-14)
        self.assertGreater(t, events[-1][0])

    def test_slice_reaches_observer_only_after_every_exposed_contact(self):
        from memory.crystal import CrystalBody
        b = CrystalBody(2)
        observer = b.contact(2, 0, 0)
        sites = [b.contact(0, 0, 0), b.contact(-2, 0, 0)]
        b.connect(sites[0], [7j, 2, 3, 0])
        arrivals = list(b.sections(observer, sites))
        self.assertTrue(arrivals)
        dist = np.linalg.norm(b.xyz[sites] - b.xyz[observer], axis=1)
        first = {}
        for now, s, present, values in arrivals:
            first[s] = values[0]
            expected = next(t for t, layer in b._layers()
                            if observer in layer and np.all(t - s > dist[present]))
            self.assertEqual(now, expected)
            self.assertEqual(values[1], 0)
        self.assertEqual(len(first), len(arrivals))
        self.assertEqual([first[t] for t in sorted(first) if first[t]], [7j, 2, 3])
        self.assertGreater(arrivals[0][0], 0)

    def test_repeated_read_keeps_the_joint_pattern_and_uses_only_the_past(self):
        from memory.crystal import Incidence
        state = Incidence(2, 2)
        both = [True, True]
        np.testing.assert_equal(state.read([4, 1], both, [1, 0]), [0, 0])
        np.testing.assert_equal(state.read([1, 4], both, [0, 1]), [0, 0])
        for _ in range(3):
            response = state.read([4, 1], both, [0, 0])
            self.assertGreater(response[0], 0)
            self.assertLess(response[1], 0)
        np.testing.assert_equal(state.mean[1], [[4, 1], [1, 4]])
        self.assertRaises(ValueError, state.read, [0, 0], [0, 0], [1, 0])

    def test_ordered_flux_matches_all_strict_pairs_after_any_prefix(self):
        from copy import deepcopy
        from memory.crystal import OrderedFlux
        x = np.random.default_rng(45).integers(0, 9, (13, 2, 5))
        state = OrderedFlux(x.shape[1:])
        prefixes = []
        for row in x:
            prefixes.append(deepcopy(state))
            state.add(row)
        for k, prefix in enumerate(prefixes):
            m = np.einsum('tki,ts,skj->kij', x[k:], np.triu(np.ones((len(x)-k,)*2), 1), x[k:])
            np.testing.assert_equal(state.since(prefix), m.sum(2) - m.sum(1))
        reverse = OrderedFlux(x.shape[1:])
        for row in reversed(x):
            reverse.add(row)
        np.testing.assert_equal(state.mass, reverse.mass)
        np.testing.assert_equal(state.turn, -reverse.turn)
        np.testing.assert_equal(state.middle, reverse.middle)

    def test_flux_profile_matches_all_triples_with_ties_and_multiplicity(self):
        from itertools import product
        from memory.crystal import OrderedFlux
        x = np.array([[2, 1, 0], [0, 2, 1], [1, 0, 0], [0, 1, 2]])
        state = OrderedFlux(3)
        for row in x:
            state.add(row)
        for start, row in enumerate(x):
            events = [(t, i) for t, v in enumerate(x[start:])
                      for i, n in enumerate(v) for _ in range(n)]
            counts = np.zeros((3, 3))
            for triple in product(events, repeat=3):
                for j, (_, i) in enumerate(sorted(triple, key=lambda e: e[0])):
                    counts[j, i] += 1
            mass, direction, middle = state.profile()
            a, b = direction / np.sqrt(3), middle / np.sqrt(5)
            order = np.stack(((3*a-b)/2, b, (-3*a-b)/2))
            np.testing.assert_allclose(mass + order, counts / len(events)**3, atol=1e-14)
            state.remove_first(row)
        for v in (state.mass, state.turn, state.middle):
            np.testing.assert_equal(v, 0)

    def test_profile_integrates_each_slice_over_its_share_of_mass(self):
        from memory.crystal import OrderedFlux
        rows = np.array([[2, 3], [4, 0], [0, 1]])
        path = OrderedFlux(2)
        self.assertRaises(ValueError, path.profile)
        for row in rows:
            path.add(row)
        u = np.r_[0, rows.sum(1).cumsum()] / rows.sum()
        integral = np.stack((u, np.sqrt(3)*(u-u**2), np.sqrt(5)*(3*u**2-2*u**3-u)))
        expected = np.diff(integral) @ (rows / rows.sum(1, keepdims=True))
        np.testing.assert_allclose(path.profile(), expected, atol=1e-14)

    def test_recurrence_distinguishes_abba_from_baab_without_probe_boundaries(self):
        from memory.crystal import Recurrence
        a, b = np.eye(2)
        cell = Recurrence(2)
        for v, touch in zip([a, b, b, a], [True, None, None, True]):
            self.assertEqual(cell.read(v, touch), 0)
        np.testing.assert_equal(cell.path.turn, 0)
        # Пропуск события кожи не продлевает подтверждённое касание.
        cell.read(b, None)
        self.assertEqual([cell.read(v, False) for v in [b, a, a, b]], [0]*4)
        for _ in range(2):
            replies = [cell.read(v, False) for v in [a, b, np.zeros(2), b, a]]
            self.assertEqual(replies, [0, 0, 0, 0, 4])

    def test_stationary_signal_does_not_confirm_order_or_grow_the_tail(self):
        from memory.crystal import Recurrence
        cell = Recurrence(2)
        cell.read([2, 2], True)
        for _ in range(40):
            self.assertEqual(cell.read([1, 1], False), 0)
        self.assertEqual(len(cell.tail), 2)
        self.assertRaises(ValueError, cell.read, [1, -1], False)

    def test_return_uses_the_first_common_future_even_on_a_busy_contact(self):
        from memory.crystal import CrystalBody
        b = CrystalBody(2)
        x, y = b.contact(-2, 0, 0), b.contact(2, 0, 0)
        b.connect(x, [1]*16)
        b.connect(y, [1])
        events = [(t, peers) for t, i, peers in b.returns() if i == x]
        distance = np.linalg.norm(b.xyz[x] - b.xyz[y])
        first = next(t for t, _ in events if t > distance)
        self.assertLess(events[1][0], distance)
        self.assertEqual([(t, p) for t, p in events if p], [(first, {y})])

    def test_same_endpoints_and_cue_after_swapping_the_middle(self):
        from body.anatomy import Anatomy
        from memory.crystal import CrystalBody
        for swap in (False, True):
            b = CrystalBody(5)
            a = Anatomy(b)
            start, end = a.inputs['balance'][:2]
            x, other = a.inputs['ear'][:2]
            y, alt = a.inputs['eye'][:2]
            layers = b._layers()
            width = np.linalg.norm(np.ptp(b.xyz, axis=0))
            for group in ([start], [x, alt if swap else y], [other, y if swap else alt], [end]):
                # Разделяем пары в самом опыте. Наблюдатель границ не получает.
                t = next(s for s, sites in layers if s > b.time + width and set(group) <= set(sites))
                for i in group:
                    def pulse(s, t=t):
                        if s > t:
                            raise StopIteration
                        return s == t
                    b.connect(i, pulse)
                self.assertTrue(all(not seen for _, _, seen in b.returns()))
            for _ in range(100_000):
                next(b)
            b.connect(x, [1, 1])
            self.assertEqual([seen for _, _, seen in b.returns()], [{alt if swap else y}, set()])

    def test_returns_match_the_full_order_of_a_stream(self):
        from memory.crystal import CrystalBody
        b = CrystalBody(1)
        rng = np.random.default_rng(73)
        for i in range(len(b.xyz)):
            b.connect(i, rng.integers(0, 2, size=24))
        stream = list(b.returns())
        times = np.array([t for t, _, _ in stream])
        ids = np.array([i for _, i, _ in stream])
        depths = np.zeros(len(ids), int)
        for k, (t, i, seen) in enumerate(stream):
            distance = np.linalg.norm(b.xyz[ids] - b.xyz[i], axis=1)
            past = t - times > distance
            depths[k] = 1 + depths[past].max(initial=-1)
            prev = times[past & (ids == i)].max(initial=-np.inf)
            new = past & (prev - times <= distance) & (ids != i)
            own = depths[past & (ids == i)]
            expected = set(ids[new & np.isin(depths, own)])
            self.assertEqual(seen, expected)

    def test_streamed_geodesics_match_all_input_intervals(self):
        from itertools import islice
        from memory.crystal import CrystalBody, crystal
        b = CrystalBody(1)
        points = crystal([(0., 22.)] + [(-1., 1.)]*3, 1.5)
        times = np.unique(points[:, 0])
        sites = np.array([b.contact(*p) for p in points[:, 1:]])
        inputs = np.array([0, 7, 23, 38, 105])
        for i in np.unique(sites[inputs]):
            stamps = set(points[inputs[sites[inputs] == i], 0])
            b.connect(i, lambda t, stamps=stamps: t in stamps)

        # Эталон хранит отдельную длину от каждого входа до каждой точки.
        dist = np.full((len(points), len(inputs)), -1)
        dist[inputs, np.arange(len(inputs))] = 0
        for j, (t, *xyz) in enumerate(points):
            past = t - points[:j, 0] > np.linalg.norm(points[:j, 1:] - xyz, axis=1)
            h = dist[:j][past].max(0, initial=-1)
            dist[j] = np.maximum(dist[j], h + (h >= 0))
        best = dist.max(1)
        via = (best[inputs] > 0) & (dist > 0) & (best[inputs] + dist == best[:, None])
        expected = via.any(1)
        self.assertTrue(expected.any())
        self.assertFalse(expected.all())
        for t, ids in islice(b.geodesics(), len(times)):
            np.testing.assert_equal(ids, sites[expected & (points[:, 0] == t)])

    def test_same_input_can_continue_in_different_directions(self):
        from itertools import islice
        from memory.crystal import CrystalBody

        def future(side):
            b = CrystalBody(2)
            x, mid = b.contact(side, 0, 0), b.contact(0, 0, 0)
            t = next(s for s, sites in b._layers() if mid in sites and
                     s > np.linalg.norm(b.xyz[x] - b.xyz[mid]))
            b.connect(x, [1])
            b.connect(mid, lambda s: s == t)
            return {(s, *b.xyz[i]) for s, ids in islice(b.geodesics(), 20) for i in ids}

        left, right = future(-2), future(2)
        self.assertTrue(left - right)
        self.assertEqual({(s, -x, y, z) for s, x, y, z in left}, right)

    def test_clock_counts_open_diamonds_without_moving_the_body(self):
        from itertools import islice
        from memory.crystal import CrystalBody, crystal, proper_ticks
        for r in (1.3, 1.5):
            body = CrystalBody(2, radius=r)
            next(body)
            before = body.time, body._site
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
            self.assertEqual(before, (body.time, body._site))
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

    def test_inputs_only_mark_their_own_events(self):
        from itertools import islice
        from memory.crystal import CrystalBody
        bare, driven = CrystalBody(), CrystalBody()
        site = driven.contact(-2, 0, 0)
        driven.connect(site, [1j, -1j])
        values = []
        for (t, i, _), (u, j, value) in islice(zip(bare, driven), 10 * len(bare.xyz)):
            self.assertEqual((t, i), (u, j))
            if i == site:
                values.append(value)
            else:
                self.assertEqual(value, 0)
        self.assertEqual(values[:2], [1j, -1j])
        self.assertFalse(any(values[2:]))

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
        parts, saved = [], []
        for packet in [*np.array_split(x, 37), []]:
            waves, closures = packets.listen(packet, final=not len(packet))
            saved.extend((len(parts)+i, z, wav) for i, z, wav in closures)
            parts.extend(waves)
        self.assertEqual(len(parts), len(grains))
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
