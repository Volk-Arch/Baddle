"""Обратный ход должен объяснять данные за пределами самого узла."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from house.device import torch_device
from memory.crystal import EAR
from memory.field import BeliefCore, Exposure, GRAIN_S, THING, WORD


class SurfaceTests(TestCase):
    def test_local_motion_does_not_turn_the_world(self):
        from vision.look import Vision
        rng = np.random.default_rng(100)
        target = rng.integers(0, 256, (48, 48, 3), np.uint8)
        background = rng.integers(0, 256, (240, 320, 3), np.uint8)
        pixel = np.tan(np.radians(15)) / 160
        own = dict(turn=(0., 0.), neck=None, ahead=0., step_s=.09)
        for camera, local, eye in [(0, 2, 0), (2, 0, 0), (-2, 2, -1)]:
            vision = Vision()
            for dx, shift, gaze in [(0, 0, 0)] * 4 + [(camera, local, eye)]:
                frame = np.roll(background, dx, axis=1)
                x = 136 + dx + shift
                frame[96:144, x:x+48] = target
                at = (pixel * gaze, 0.)
                m = vision.see(frame, None, at, at, False, own, dict(fov_deg=30), lambda *_: (None, None))
            field = m["field"]
            self.assertAlmostEqual(field.shift_at([[0., 0.]])[0, 0] / pixel, camera, delta=.5)
            self.assertAlmostEqual(field.held_shift()[0] / pixel, camera + local, delta=.5)

    def test_only_visible_texture_can_settle_the_eye(self):
        from vision.standing_field import InnerEye
        torch, dev = torch_device()
        x = torch.tensor([[1., 1.], [1., 1.]], device=dev)
        seen = torch.tensor([1., 0.], device=dev)
        p = torch.tensor([[2., 0.], [9., 9.]], device=dev)
        left = InnerEye._unabsorbed
        self.assertEqual(float(left(x, p, seen)), .5)
        self.assertEqual(float(left(x, 2*x, seen)), 0.)
        self.assertEqual(float(left(x, .5*x, seen)), .25)
        self.assertEqual(float(left(x, 0*x, seen)), 1.)
        self.assertEqual(float(left(0*x, p, seen)), 1.)
        self.assertEqual(float(left(x, x, 0*seen)), 1.)


def evolve(bc, wave, step, count):
    # exp(step K) до пятого порядка для малых шагов теста, без подкачки и нормировки.
    for _ in range(count):
        term = result = wave
        for j in range(1, 6):
            term = bc.free_current(term) * (step / j)
            result = result + term
        wave = result
    return wave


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

    def test_free_current_is_skew_adjoint_with_lived_bonds(self):
        torch, _ = torch_device()
        bc = self.bc
        x, y, a, b = self.z[:4]
        bc._bond_write(bc._ME_tot, a, x + 1j*y)
        bc._bond_write(bc._MA_tot, y, b)
        k = bc.free_current
        torch.testing.assert_close(x.conj() @ k(y) / bc.n, -k(x).conj() @ y / bc.n)
        torch.testing.assert_close(k(1j*x + y), 1j*k(x) + k(y))
        torch.testing.assert_close(evolve(bc, evolve(bc, x, .09, 8), -.09, 8), x)

    def test_empty_crystal_returns_a_mode_after_one_period(self):
        torch, _ = torch_device()
        bc = self.bc
        # Степенной метод только для подготовки начальной моды.
        x = torch.ones_like(bc.H, dtype=torch.complex128)
        for _ in range(128):
            x = bc.free_current(x)
            x = x / x.norm()
        speed = bc.free_current(x).norm().item()
        self.assertGreater(speed, 0.)
        y = x
        for sign in (-1, 1):
            y = evolve(bc, y, np.pi / (32 * speed), 32)
            torch.testing.assert_close(y, sign * x, atol=2e-7, rtol=1e-6)

    def test_goal_needs_a_return_path_even_with_a_weak_shortcut(self):
        torch, _ = torch_device()
        bc = self.bc
        keys = [f"слово:{i}" for i in range(8)]
        for i, key in enumerate(keys):
            bc._alloc(key, self.ph[i])
        for a, b, w in [(0, 1, 1), (1, 2, 1), (2, 3, 1), (1, 3, .04),
                        (0, 4, 1.6), (4, 5, 1), (5, 4, 1), (6, 7, 1)]:
            bc._bond_write(bc._ME_tot, bc.Z[a], w * bc.Z[b])
        before = bc._ME_tot.clone()
        for end, limit in [(3, 2), (7, 8)]:
            plan = bc.goal_plan(keys[0], keys[end], limit)
            self.assertFalse(plan["reached"])
            self.assertFalse(plan["goal_cleared"])
        self.assertEqual(bc.goal_plan(keys[0], keys[3], 3)["path"], keys[:4])
        self.assertIsNone(bc.H_goal)
        self.assertEqual({k for k, _ in bc.bridge(keys[0], keys[3])}, set(keys[1:3]))
        torch.testing.assert_close(bc._ME_tot, before)
        out = bc.x.new_tensor([1.] + [0.] * 7)
        free = bc._wave_feed(out, 8)
        self.assertGreater(float(free[4]), float(free[1]))
        bc.set_goal(keys[2])
        focused = bc._wave_feed(out, 8)
        self.assertGreater(float(focused[1]), float(focused[4]))
        torch.testing.assert_close(focused.sum(), free.sum())

    def test_one_sided_echo_does_not_exhaust_the_first_arrival(self):
        """Отклик 3 → 1 есть, но от 1 прямой ток идёт только в 2."""
        bc = self.bc
        keys = [f"слово:{i}" for i in range(8)]
        for i, key in enumerate(keys):
            bc._alloc(key, self.ph[i])
        for a, b, w in [(0, 1, 1), (1, 2, 3), (2, 3, 1), (1, 3, 1)]:
            bc._bond_write(bc._ME_tot, bc.Z[a], w * bc.Z[b])

        # Одна и та же физическая запись различима при чтении с разных
        # концов по-разному. Проверяем это на самих волнах без имитации ME.
        bc._axes()
        zc = bc._zc_buf
        rows = bc.live[:len(keys)].nonzero().flatten()
        self.assertGreater(float(bc._backward(zc[3], rows)[1]), 0.)
        direct = bc._passage(bc._bond_read(bc._ME_tot, bc.Z[1]), zc[rows])
        self.assertEqual(float(direct[3]), 0.)
        self.assertGreater(float(direct[2]), 0.)

        # Одностороннее эхо не считается переходом ни в начале цепочки,
        # ни внутри неё. Настоящий путь по-прежнему требует все три такта.
        for first in (0, 1):
            with self.subTest(first=first):
                self.assertFalse(bc.goal_plan(keys[first], keys[3], 2 - first)["reached"])
                self.assertEqual(bc.goal_plan(keys[first], keys[3], 3 - first)["path"], keys[first:4])
        self.assertFalse(bc.goal_plan(keys[3], keys[0])["reached"])

    def test_goal_cannot_supply_its_own_evidence(self):
        bc = self.bc
        a = bc._alloc("слово:a", self.ph[0])
        b = bc._alloc("слово:b", self.ph[1])
        bc.set_goal("слово:b")
        self.assertEqual(float(bc._wave_feed(bc.x.new_tensor([1., 0.]), 2).sum()), 0.)
        bc._together([Exposure(b, 0, 1, None, True, None)], {})
        self.assertIsNotNone(bc.H_goal)
        bc._release([b])
        self.assertEqual(bc._alloc("слово:c", self.ph[2]), b)
        bc._together([Exposure(b, 0, 1, None, False, None)], {})
        self.assertIsNotNone(bc.H_goal)
        bc._together([Exposure(a, 0, 1, self.z[1], False, None)], {})
        self.assertIsNone(bc.H_goal)

    def test_feed_cancels_self_echo_before_sharing_current(self):
        torch, _ = torch_device()
        bc = self.bc
        for phase in self.ph[:3]:
            bc.input(WORD, phase, 0, GRAIN_S)
        bc._flow()
        z, a, b = self.z[:3]
        other = bc._residual(z, .8*a + .4*b)
        out = bc.x.new_tensor([1., 0., 0.])
        bc._bond_write(bc._MA_tot, z, .6*z)
        torch.testing.assert_close(bc._wave_feed(out, 3), out*0)
        bc._bond_write(bc._MA_tot, z, other)
        feed = bc._wave_feed(out, 3)
        self.assertGreater(float(feed[1]), float(feed[2]))
        self.assertGreater(float(feed[2]), 0.)
        self.assertLessEqual(float(feed.sum()), 1.)
        sc = bc._response(other, slice(3))
        torch.testing.assert_close(feed / feed.sum(), sc.square() / sc.square().sum())
        bc._MA_tot.zero_()
        bc._bond_write(bc._MA_tot, z, other)
        torch.testing.assert_close(bc._wave_feed(out, 3), feed)

    def test_pending_wave_settles_on_the_expected_view(self):
        self.teach()
        bc = self.bc
        cues = self.ph[[0, 2]]
        for seen in (0, 2):
            bc.wake_at(0)
            bc.incident(self.z[1], 1.)
            bc.live_to(GRAIN_S)
            self.assertTrue(bc.orienting())
            self.assertGreater(*bc.orient(cues))
            bc.input(THING, self.ph[seen], GRAIN_S, 2*GRAIN_S, key=f"вещь:{seen}")
            bc.live_to(2*GRAIN_S)
            if seen == 0:
                # Совпадение снимает вклад ожидания без подъёма противоположного кандидата.
                np.testing.assert_allclose(bc.orient(cues), bc.tuned(THING, cues), atol=1e-6)
            else:
                self.assertGreater(*bc.orient(cues))
        bc.wake_at(0)
        self.assertFalse(bc.orienting())

    def test_seen_source_does_not_silence_another(self):
        self.teach()
        bc = self.bc
        cues = self.ph[[0, 2, 4]]
        for seen in (0, 2):
            bc.wake_at(0)
            for _ in range(4):
                bc.incident(self.z[1], 1.)
                bc.incident(self.z[3], .5)
                bc.live_to(bc.lived_to + GRAIN_S)
            self.assertEqual(bc.orient(cues).argmax(), 0)
            t = bc.lived_to
            bc.input(THING, self.ph[seen], t, t + GRAIN_S, key=f"вещь:{seen}")
            bc.live_to(t + GRAIN_S)
            unseen = 1 - seen//2
            w = bc.orient(cues)
            self.assertGreater(w[unseen], w[seen//2])
            self.assertGreater(w[unseen], w[2])
            self.assertLess(float((bc._pending - bc._absorbed).norm()), float(bc._pending.norm()))

    def test_interference_requires_evidence_and_cannot_double_count_it(self):
        torch, _ = torch_device()
        bc = self.bc
        z = self.z[0]
        for count, dream in ((0, False), (1, True), (1, False), (2, False)):
            bc.wake_at(0)
            bc._pending = z.clone()
            for j in range(count):
                bc.input(THING, self.ph[0], 0, GRAIN_S, key=f"вещь:{j}", replay=dream)
            bc.live_to(GRAIN_S)
            if not count or dream:
                self.assertIsNone(bc._absorbed)
            else:
                torch.testing.assert_close(bc._absorbed, bc._pending, atol=1e-6, rtol=1e-5)
                match = bc._absorbed.clone()
                # Повтор без нового звука сохраняет погашенную часть с тем же затуханием.
                bc.input(THING, self.ph[0], GRAIN_S, 2*GRAIN_S, key="вещь:0")
                bc.live_to(2*GRAIN_S)
                self.assertLess(float(bc._absorbed.norm()), float(match.norm()))
                torch.testing.assert_close(bc._absorbed, bc._pending, atol=1e-6, rtol=1e-5)

    def test_free_front_forgets_in_elapsed_time(self):
        from memory.core import TAU_S
        torch, _ = torch_device()
        self.teach()
        bc = self.bc
        bc.incident(self.z[1], .6)
        bc.live_to(GRAIN_S)
        initial = bc._pending.clone()
        for k in (2, 7, 51):
            bc.live_to(k * GRAIN_S)
            torch.testing.assert_close(bc._pending, initial * np.exp(-(k-1)*GRAIN_S/TAU_S))
        self.assertFalse(BeliefCore.from_dict(bc.to_dict()).orienting())
        bc.wake_at(0)
        # Clear all three routes into expectation. A receptive pattern can
        # survive in the resting displacement after MA and ME are erased.
        bc._ME_tot.zero_()
        bc.ME.zero_()
        bc._MA_tot.zero_()
        bc.MA.zero_()
        bc._imprint = None
        bc.incident(self.z[1], 1.)
        bc.live_to(GRAIN_S)
        self.assertFalse(bc.orienting())
        np.testing.assert_allclose(bc.orient(self.ph[::2]), 1.)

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
            wired = bc.medium.wire(signal, EAR)
            prediction = bc._residual(wired, bc._bond_read(bc._MA_tot, wired))
            r, _, e = bc.counterwave(wired, prediction)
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


PULSE = 8


def train(seed, route):
    bc = BeliefCore(2048, k_bonds=32)
    bc._use_labels = False
    a, b, c = np.random.default_rng(seed).uniform(0, 2*np.pi, (3, 2, bc.n))
    end = PULSE * GRAIN_S
    bridge = set()
    # Одинаковые число, длительность и порядок показов. Быстрое поле между ними погашено.
    for _ in range(4):
        for i in range(2):
            bc.wake_at(0)
            bc.input(WORD, a[i], 0, end, stream="a")
            bridge.add(bc.input(WORD, b[i], 0, end, stream="b"))
            bc.live_to(end)
            bc.wake_at(0)
            bc.input(WORD, b[i ^ route], 0, end, stream="b")
            bc.input(THING, c[i], 0, end)
            bc.live_to(end)
    bc.wake_at(0)
    return bc.to_dict(), a, b, c, bridge


def read(bc, cue, b, c):
    bc.wake_at(0)
    bc.input(WORD, cue, 0, PULSE * GRAIN_S, stream="a")
    rows = []
    for t in range(1, 2*PULSE+1):
        bc.live_to(t * GRAIN_S)
        rows.append([*bc.tuned(WORD, b), *bc.tuned(THING, c)])
    return np.array(rows)


def compare(state, cue, b, c, bridge):
    # Ответ полного поля и два вмешательства при чтении той же памяти.
    full = read(BeliefCore.from_dict(state), cue, b, c)
    bc = BeliefCore.from_dict(state)
    with patch.object(bc, "counterwave", lambda x, prediction: (x, None, x)):
        silent = read(bc, cue, b, c)
    bc = BeliefCore.from_dict(state)
    rows = [bc._r(key) for key in bridge]
    feed = bc._wave_feed

    def cut(out, m):
        v = out.clone()
        v[rows] = 0
        return feed(v, m)

    with patch.object(bc, "_wave_feed", cut):
        blocked = read(bc, cue, b, c)
    return np.stack([full, silent, blocked])


class RelayTests(TestCase):
    def test_free_wave_follows_rewired_bridge_without_active_rows(self):
        torch, _ = torch_device()
        for route in (0, 1):
            state, a, b, c, _ = train(19, route)
            bc = BeliefCore.from_dict(state)
            for i in (0, 1):
                wave = bc._z(a[i])
                for pair, target in ((b, i), (c, i ^ route)):
                    wave = evolve(bc, wave, bc._lat.omega * GRAIN_S, PULSE)
                    torch.testing.assert_close(wave.norm(), bc._z(a[i]).norm())
                    response = (torch.stack([bc._z(p) for p in pair]).conj() @ wave).abs()
                    self.assertGreater(response[target].item(), response[1-target].item())

    def test_confirmation_releases_bridge_and_exposes_next_prediction(self):
        state, a, b, c, _ = train(19, route=1)
        t = PULSE * GRAIN_S
        for heard in (0, 1):
            bc = BeliefCore.from_dict(state)
            bc.wake_at(0)
            bc.input(WORD, a[0], 0, 2*t, stream="a")
            for k in range(1, PULSE+1):
                bc.live_to(k * GRAIN_S)
            self.assertGreater(*bc.tuned(WORD, b))
            bc.input(WORD, b[heard], t, 2*t, stream="b")
            bc.live_to(t + GRAIN_S)
            if heard == 0:
                np.testing.assert_allclose(bc.tuned(WORD, b), 1., atol=1e-6)
                self.assertLess(*bc.tuned(THING, c))
            else:
                self.assertGreater(*bc.tuned(WORD, b))

    def test_indirect_recall_follows_rewired_bridge(self):
        for route in (0, 1):
            state, a, b, c, bridge = train(19, route)
            for i in range(2):
                with self.subTest(route=route, cue=i):
                    full, silent, cut = compare(state, a[i], b, c, bridge)
                    j = i ^ route
                    self.assertGreater(full[PULSE-1, i], full[PULSE-1, 1-i])
                    self.assertGreater(full[-1, 2+j], full[-1, 3-j])
                    np.testing.assert_allclose(cut[-1, 2:], 1.)
                    np.testing.assert_allclose(silent[:PULSE], 1.)
                    np.testing.assert_allclose(silent[PULSE:], full[PULSE:], atol=1e-6)
