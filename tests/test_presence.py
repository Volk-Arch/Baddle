"""Два вида, два звука, два имени и две афферентации. Ключи нужны только наблюдателю."""
from unittest import TestCase

import numpy as np

from memory.field import BeliefCore, GRAIN_S, THING, WORD


class BodyTests(TestCase):
    def test_feedback_leaves_orthogonal_attention_context_unchanged(self):
        bc = BeliefCore(n_units=512, k_bonds=16)
        x, y, z = np.random.default_rng(16).uniform(0, 2*np.pi, (3, bc.n))
        bc.input(WORD, x, 0, .3, key="слово:x")
        bc.input(WORD, y, .3, .6, key="слово:y")
        bc.input(WORD, z, .6, .9, key="слово:z")
        bc.live_to(.9)
        # Give both axes a non-zero, different response to the same cue.
        bc._bond_write_both(bc.ME[0], bc._ME_tot, bc._z(x), bc._z(y))
        bc._bond_write_both(bc.MA[0], bc._MA_tot, bc._z(x), bc._z(z))
        bc.attend("слово:x", area=WORD, mode="auto")
        q = bc._att_last["q"]
        other = bc._residual(bc._cue(q), bc._z(y))
        bc._att_gate[:] = other
        original = bc._att_gate.clone()
        for _ in range(20):
            bc.attend("слово:x", area=WORD, mode="auto")
            bc.attend_feedback(target_key="слово:y")
        difference = bc._att_gate - original
        self.assertGreater(float(difference.norm()), 0.)
        self.assertLess(float((difference.conj() @ other).real.abs().max()) / bc.n, 1e-5)

    def test_missing_view_guides_attention_until_its_return(self):
        # Совместный опыт через зрение и один безымянный рецептор.
        bc = BeliefCore(n_units=512, k_bonds=16)
        a, b, c = np.random.default_rng(13).uniform(0, 2*np.pi, (3, bc.n))
        bc.input(THING, a, 0, .6, key="вещь:a")
        bc.feel("тело:c", c, 0, .6, np.sqrt(bc.n))
        bc.live_to(.6)
        bc.wake_at(0)
        bc.feel("тело:c", c, 0, .3, np.sqrt(bc.n))
        bc.live_to(.3)
        bc.live_to(.6)
        cues = np.stack((a, b))
        expected = bc.orient(cues)
        self.assertGreater(expected[0], expected[1])
        bc.input(THING, a, .6, .9, key="вещь:a")
        bc.live_to(.9)
        self.assertGreater(float(bc._absorbed.norm()), 0)
        self.assertLess(float((bc._pending - bc._absorbed).norm()), float(bc._pending.norm()))
        self.assertIsNone(bc.MM)

    def test_credit_is_computed_before_combining_edges(self):
        from house.laws import Meaning, FATIGUE_KEEP

        def learn(edges, hurt=True):
            m = Meaning(["край"], innate=[.5, .5])
            m.lay(edges, 1.)
            np.testing.assert_array_equal(m.weights(), [.5, .5])
            if hurt:
                m.pain(1., 1.)
            else:
                m.fade(1., 1., 1.)
            return m

        # Слева риск был нулевым, справа удар уже полностью ожидался.
        m = learn([[-1.], [1.]])
        correction = (1. - FATIGUE_KEEP) / 4
        np.testing.assert_allclose(m.weights(), [.5 + correction, .5 - correction])
        np.testing.assert_allclose(learn([[1.], [-1.]] * 2).weights(), m.weights())
        self.assertGreater(learn([[0.]]).weights()[1], m.weights()[1])
        self.assertLess(learn([[1.]], False).weights()[1], .5)
        before = m.weights()
        m.pain(2., 1.)
        np.testing.assert_array_equal(m.weights(), before)
        m.lay([[-1.]], 1.)
        m.restore(m.to_dict())
        m.pain(3., 1.)
        np.testing.assert_array_equal(m.weights(), before)


class PresenceTests(TestCase):
    def setUp(self):
        self.bc = BeliefCore(n_units=512, k_bonds=16)
        self.phases = np.random.default_rng(42).uniform(0, 2*np.pi, (8, self.bc.n))

    def test_unused_rows_cannot_drive_the_field(self):
        import torch
        empty = self.bc
        wave = empty._z(self.phases[1])
        empty.H.copy_(wave)
        empty.live_to(8 * GRAIN_S)
        for release in (False, True):
            bc = BeliefCore(512, k_bonds=16)
            row = bc._alloc("слово:а", self.phases[0])
            if release:
                bc._release([row])
            bc.live_to(8 * GRAIN_S)
            self.assertEqual(float(bc.H.norm()), 0.)
            # Один и тот же импульс без обратного тока затухает свободно.
            bc.H.copy_(wave)
            bc.live_to(16 * GRAIN_S)
            torch.testing.assert_close(bc.H, empty.H)

    def test_joint_prediction_and_next_event_survive_one_pass(self):
        # А и Б всегда вместе. За ними идут либо ВГ, либо ЖЗ.
        phases = np.random.default_rng(122).uniform(-np.pi, np.pi, (8, 512))
        keys = [f"слово:{letter}" for letter in "абвгдежз"]
        for order in ((0, 2, 4, 6), (0, 6, 4, 2)):
            bc = BeliefCore(512, k_bonds=16)
            for pair in order:
                t = bc.lived_to
                for i in (pair, pair + 1):
                    bc.input(WORD, phases[i], t, t+.24, key=keys[i], stream=str(i % 2))
                bc.live_to(t+.24)
            bc.wake_at(0, slept=28800)
            bc.input(WORD, phases[0], 0, .24, key=keys[0], stream="0")
            bc.live_to(.24)

            # По той же подсказке прогноз восстанавливает Б, поле уже идёт дальше.
            prediction = bc.tuned(WORD, phases[1:])
            self.assertGreater(prediction[0], prediction[1:].max())
            active = bc.x[[bc._r(key) for key in keys]].tolist()
            pair = order[1]
            self.assertGreater(min(active[pair:pair+2]), max(active[1:pair] + active[pair+2:]))

    def scene(self, *inputs, replay=False, strength=None):
        bc = self.bc
        t, end = bc.lived_to, bc.lived_to + 8 * GRAIN_S
        for i in inputs:
            ph = self.phases[i]
            if i < 2:
                bc.input(THING, ph, t, end, key=f"вещь:{i}", replay=replay)
            elif i < 6:
                bc.input(WORD, ph, t, end, stream=str(i % 2))
            else:
                bc.feel(f"тело:{i}", ph, t, end, np.sqrt(bc.n) if strength is None else strength)
        bc.live_to(end)
        return bc.tuned(THING, self.phases[:2])

    def response(self, i, j):
        bc = self.bc
        y = bc._bond_read(bc._MA_tot, bc._z(self.phases[i]))
        return float((bc._z(self.phases[j]) @ y.conj()).real / bc.n)

    def learn(self):
        for _ in range(6):
            self.scene(0, 2, 3, 6)
            self.scene(1, 4, 5, 7)

    def test_simultaneous_views_compete_without_a_fixed_number_of_slots(self):
        from memory.field import OTHER
        bc = BeliefCore(4096, k_bonds=32)
        rng = np.random.default_rng(309)
        for i in range(160):
            bc._alloc(str(i), rng.uniform(0, 2*np.pi, bc.n))
        for i in range(80):
            bc.input(OTHER, bc.now().phases(str(i)), 0, GRAIN_S, key=str(i))
        bc.live_to(2 * GRAIN_S)
        self.assertEqual({k for k, _ in bc.now().held()}, {str(i) for i in range(80)})
        rows = bc.live.nonzero().flatten()
        chosen, *_ = bc._settle(rows, bc._cue(bc.Z[:80].sum(0)))
        self.assertGreater(int((chosen < 80).sum()), 64)

    def test_opposite_fronts_cancel_before_competition(self):
        import torch
        bc = self.bc
        z = bc._z(self.phases[0])
        basis = torch.stack([z, z, -z])
        a = z.real.new_tensor([.5, .4, .4])
        u, _ = bc._compete(basis, a, bc.x_min, 1, a)
        # У первой сборки чужое поле в сумме равно нулю.
        self.assertAlmostEqual(float(u[0]), .5, places=6)

    def test_input_relaxes_without_inverting_a_singular_mixture(self):
        import torch
        bc = self.bc
        z = torch.stack([bc._z(p) for p in self.phases])
        quiet = z[0]*0
        torch.testing.assert_close(bc._clamp_wave(quiet, torch.stack([z[0], -z[0]]), 1.), quiet)
        torch.testing.assert_close(bc._clamp_wave(quiet, z[[0, 0]], 1.), z[0])
        wave, error = quiet, 1.
        for _ in range(5):
            wave = bc._clamp_wave(wave, z, 1.)
            left = float(((z.conj() @ wave).real / bc.n - 1).square().mean())
            self.assertLess(left, error)
            error = left
        self.assertLess(error, bc.x_min**2)

    def test_self_echo_cannot_secure_a_new_view(self):
        for i in (0, 1):
            bc = BeliefCore(512, k_bonds=16)
            key = bc.input(THING, self.phases[0], 0, GRAIN_S)
            bc.incident(bc._z(self.phases[i]), 1.)
            bc.live_to(GRAIN_S)
            self.assertEqual(bc.now().labile(key), i == 0)

    def test_retention_is_read_from_the_current_bonds(self):
        bc = self.bc
        key = bc.input(THING, self.phases[0], 0., .30)
        bc.live_to(.30)
        self.assertTrue(bc.now().labile(key))
        z, y = map(bc._z, self.phases[:2])
        bc._bond_write_both(bc.MA[0], bc._MA_tot, z, z)
        self.assertTrue(bc.now().labile(key))
        bc.MA.zero_()
        bc._MA_tot.zero_()
        bc._bond_write_both(bc.MA[0], bc._MA_tot, z, y)
        self.assertTrue(bc.now().labile(key))
        bc._bond_write_both(bc.MA[0], bc._MA_tot, y, z)
        self.assertFalse(bc.now().labile(key))
        saved = bc.to_dict()
        self.assertNotIn("tagged", saved)
        bc = BeliefCore.from_dict(saved)
        self.assertFalse(bc.now().labile(key))
        bc.MA.zero_()
        bc._MA_tot.zero_()
        self.assertTrue(bc.now().labile(key))
        bc.wake_at(0)
        bc._sweep()
        self.assertNotIn(key, bc)
        self.assertNotIn("episodes", bc.to_dict())

    def test_fading_both_directions_does_not_preserve_a_name_by_ratio(self):
        bc = self.bc
        key = bc.input(THING, self.phases[0], 0., .24)
        word = bc.input(WORD, self.phases[2], 0., .24)
        bc.live_to(.24)
        bc.wake_at(0, slept=28800)
        self.assertFalse(bc.now().labile(key))
        self.assertEqual(bc.now().name_of(key)[0], word)
        bc.wake_at(0, slept=30 * 86400)
        self.assertTrue(bc.now().labile(key))
        self.assertIsNone(bc.now().name_of(key)[0])

    def test_forecast_aims_at_external_probes_without_visual_rows(self):
        bc = self.bc
        for i in (0, 1):
            t = bc.lived_to
            bc.input(THING, self.phases[i], t, t + .36)
            bc.input(WORD, self.phases[i + 2], t, t + .36)
            bc.live_to(t + .36)
        bc.wake_at(0)
        bc._sweep()
        bc = BeliefCore.from_dict(bc.to_dict())
        for i in (0, 1):
            bc.wake_at(0)
            bc.input(WORD, self.phases[i + 2], 0, .24)
            bc.live_to(.24)
            response = bc.tuned(THING, self.phases[:2])
            self.assertGreater(response[i], response[1-i])
            self.assertEqual(bc._m, 2)
            self.assertFalse(bc._views)

    def test_stream_names_cannot_multiply_one_visual_exposure(self):
        bc = self.bc
        for stream in ("a", "b", "c"):
            key = bc.input(THING, self.phases[0], 0., .30, stream=stream)
        bc.live_to(.30)
        self.assertAlmostEqual(bc._views[bc._r(key)][0], .30)
        self.assertTrue(bc.now().labile(key))

    def test_two_independent_companions_keep_their_response(self):
        phases = np.random.default_rng(112).uniform(-np.pi, np.pi, (3, 2048))

        def response(count):
            bc = BeliefCore(2048, k_bonds=32)
            for i, z in enumerate(phases[:count+1]):
                bc.input(WORD, z, 0, GRAIN_S, key=f"слово:{i}")
            bc.live_to(GRAIN_S)
            y = bc._bond_read(bc._MA_tot, bc._z(phases[0]))
            return [float((bc._z(z).conj() @ y).real / bc.n) for z in phases[1:count+1]]

        single, = response(1)
        self.assertGreater(single, 0)
        np.testing.assert_allclose(response(2), single, rtol=.15)

    def test_two_copies_in_one_grain_are_not_a_repeat(self):
        for batched in (True, False):
            bc = BeliefCore(512, k_bonds=16)
            def show(k):
                return bc.input(THING, self.phases[0], k*GRAIN_S, (k+1)*GRAIN_S)
            key = show(0)
            self.assertEqual(show(0), key)
            if batched:
                self.assertEqual(show(1), key)
            bc.live_to(GRAIN_S)
            self.assertTrue(bc.now().labile(key))
            if not batched:
                self.assertEqual(show(1), key)
            bc.live_to(2*GRAIN_S)
            self.assertFalse(bc.now().labile(key))
            self.assertEqual(bc._m, 1)
            self.assertFalse(bool(bc.MA.any()))

    def test_surprise_and_reversal(self):
        self.learn()
        self.assertFalse(self.bc._labels)
        for i in (2, 3, 6):
            self.assertGreater(self.response(i, 0), self.response(i, 1))
            self.assertGreater(self.response(0, i), self.response(1, i))
        np.testing.assert_allclose(self.scene(0, 2), 1)
        expected, seen = self.scene(1, 2)
        self.assertGreater(expected, seen)
        self.assertGreater(self.response(2, 0), self.response(2, 1))
        first, second = self.scene(2)
        self.assertGreater(first, second)
        for _ in range(10):
            self.scene(1, 2)
        first, second = self.scene(2)
        self.assertGreater(second, first)

    def test_body_alone_recalls_without_writing(self):
        self.learn()
        left, right = self.scene(6)
        self.assertGreater(left, right)
        old = self.bc.MA[0].clone()  # оба замера внутри одного шага старения
        left, right = self.scene(7)
        self.assertLess(left, right)
        self.assertTrue(self.bc.MA[0].equal(old))

    def test_no_reinforcement_and_sleep(self):
        self.learn()
        self.scene(1, 2)
        rare = self.response(2, 1)
        for _ in range(8):
            self.scene(0, 2)
        self.assertLess(self.response(2, 1), rare)
        self.bc = BeliefCore.from_dict(self.bc.to_dict())
        old = self.response(2, 0)
        self.assertGreater(old, self.response(2, 1))
        self.bc.wake_at(0, slept=30 * 86400)
        self.assertLess(abs(self.response(2, 0)), old / 10)

    def test_cut_associations_preserves_inputs(self):
        self.learn()
        self.scene(0, 2)
        self.bc.MA.zero_()
        self.bc._MA_tot.zero_()
        np.testing.assert_allclose(self.scene(1, 2), 1)

    def test_no_joint_write_from_trace_replay_or_resting_pulse(self):
        self.scene(0)
        self.scene(2)
        self.assertLess(abs(self.response(2, 0)), 0.03)
        self.scene(1, 4, replay=True)
        self.assertLess(abs(self.response(4, 1)), 0.03)
        self.scene(4, 6, strength=1.0)
        self.assertLess(abs(self.response(4, 6)), 0.03)
