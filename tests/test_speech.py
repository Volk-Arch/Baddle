"""Короткие проверки без Piper, модели, сети и чужих сохранений."""
from __future__ import annotations

import os
from unittest import TestCase, mock

import numpy as np

from hearing.ear import Ear
from house.substrate import Substrate
from memory.core import GRAIN_S, WORD
from memory.field import BeliefCore
from memory.hippocampus import Hippocampus
from speech.language import recalled, recalled_keys
from speech.meaning import resonance, residual_power
from speech.mouth import _model


class SpeechTests(TestCase):
    def setUp(self):
        self.bc = BeliefCore(n_units=512, k_bonds=16)
        self.hc = Hippocampus()
        self.state = Substrate(self.hc, self.bc)
        self.rng = np.random.default_rng(157)
        self.waves = {}

    def word(self, name, t, stream):
        phase = self.waves.setdefault(name, self.rng.uniform(0, 2*np.pi, self.bc.n))
        return self.bc.input(WORD, phase, t, t + GRAIN_S, label=name, stream=stream)

    def sentence(self, text, stream="book"):
        t = self.bc.lived_to
        for name in text.split():
            self.word(name, t, stream)
            t += GRAIN_S
        self.bc.live_to(t)
        k = self.bc.wrap(1, stream=stream)
        self.bc.live_to(t + GRAIN_S)
        if stream == "book":
            self.hc.lay(k, stream)
        return k

    def test_boundaries_repeats_and_restart(self):
        self.sentence("слово предназначения")
        words = [f"слово{i}" for i in range(28)] + ["геральт", "узнал", "геральта", "геральт"]
        k = self.sentence(" ".join(words))
        self.bc.live_to(self.bc.lived_to + 0.12)
        self.bc.wake_at(0)
        self.bc._sweep()
        self.assertEqual(len(self.hc), 2)
        self.assertEqual(len(self.hc.to_dict(self.bc)["voices"]), 2)
        saved = self.state.to_dict()
        restored = Substrate.from_dict(saved)
        now = restored.belief_core.now()
        self.assertEqual([now.label(w) for w in now.members(k)], words)
        self.assertEqual(restored.hippocampus.voices(k), {"book"})
        self.assertEqual(restored.hippocampus.replay_speech(restored.belief_core, 0), 0)
        before = restored.belief_core.MA[0].clone()
        self.assertEqual(restored.hippocampus.replay_speech(restored.belief_core, 28800), 2)
        self.assertTrue(bool((before != restored.belief_core.MA[0]).any()))
        self.assertEqual(restored.hippocampus.replay_speech(restored.belief_core, 28800), 0)

    def test_two_sources_do_not_share_words(self):
        for i in range(3):
            self.word(f"лево{i}", i * GRAIN_S, "radio")
            self.word(f"право{i}", i * GRAIN_S, "book")
        self.bc.live_to(3 * GRAIN_S)
        for source, prefix in [("radio", "лево"), ("book", "право")]:
            k = self.bc.wrap(1, stream=source)
            now = self.bc.now()
            self.assertEqual([now.label(w) for w in now.members(k)], [prefix+str(i) for i in range(3)])

    def test_forty_episodes_survive_sweep_and_roundtrip(self):
        facts = [self.sentence(f"метка номер{i}") for i in range(40)]
        self.bc.wake_at(0)
        self.bc._sweep()
        restored = Substrate.from_dict(self.state.to_dict())
        self.assertEqual(len(restored.hippocampus), 40)
        now = restored.belief_core.now()
        for i, k in enumerate(facts):
            self.assertEqual(restored.hippocampus.voices(k), {"book"})
            self.assertEqual([now.label(w) for w in now.members(k)], ["метка", f"номер{i}"])

    def test_same_question_is_not_its_own_source(self):
        from types import SimpleNamespace
        from speech.conversation import _sentence_heard
        rt = SimpleNamespace(substrate=self.state)
        for _ in range(2):
            t = self.bc.lived_to
            self.word("кто", t, "user_message")
            self.word("пришёл", t + GRAIN_S, "user_message")
            self.bc.live_to(t + 2*GRAIN_S)
            laid = {"episodes": []}
            _sentence_heard(rt, "user_message", laid)
            self.assertEqual(len(laid["episodes"]), 1)
            self.assertEqual(recalled_keys(self.state, laid["episodes"]), [])
            self.assertEqual(len(self.hc), 1)
            self.bc.live_to(self.bc.lived_to + GRAIN_S)

    def test_labels_never_disambiguate_sound(self):
        wave = self.rng.uniform(0, 2*np.pi, self.bc.n)
        a = self.bc.input(WORD, wave, 0, GRAIN_S, label="геральт")
        b = self.bc.input(WORD, wave, 0, GRAIN_S, label="геральта")
        self.assertEqual(a, b)
        self.assertEqual(self.bc.now().label(a), "геральт")

    def test_only_mc_carries_replay(self):
        fact = self.sentence("раз два три два")
        self.assertNotIn(self.bc._r(fact), self.bc._members)
        self.assertEqual(len(self.bc.now().members(fact)), 4)
        self.bc.MC.zero_()
        self.assertEqual(self.bc.now().members(fact), [])

    def test_order_survives_tempo_change(self):
        self.word("сперва", 0, "book")
        self.word("потом", 11 * GRAIN_S, "book")
        self.bc.live_to(11 * GRAIN_S)
        self.assertEqual(self.bc._echoes["book", 1][1], 1)
        self.bc.live_to(12 * GRAIN_S)
        key = self.bc.wrap(1, stream="book")
        row = self.bc._r(key)
        self.assertAlmostEqual(float(self.bc.span[row]), 12 * GRAIN_S)
        self.assertEqual(len(self.bc.replay_echo(row, max_steps=1)), 1)
        self.assertEqual(len(self.bc.replay_echo(row, max_steps=2)), 2)
        self.assertEqual(key, self.sentence("сперва потом"))

    def test_paragraph_keeps_sentence_order(self):
        a = self.sentence("один два")
        b = self.sentence("два один")
        self.sentence("один два")
        paragraph = self.bc.wrap(2, stream="book")
        self.assertEqual(self.bc.now().members(paragraph), [a, b, a])
        self.assertEqual(self.bc.now().members(self.bc.wrap(3, stream="book")), [paragraph])

    def test_one_shared_neighbour_cannot_transfer(self):
        self.sentence("aaa xxx")
        self.sentence("bbb xxx")
        target = self.sentence("bbb yyy")
        cue = self.sentence("aaa", "user_message")
        self.assertNotIn(target, recalled_keys(self.state, [cue]))

    def test_cancel_same_phase_under_another_key(self):
        fact = self.sentence("у причала синяя лодка")
        question = self.sentence("какого цвета лодка", "user_message")
        self.hc.lay(question, "user_message")
        self.assertEqual(recalled_keys(self.state, [question]), [fact])
        from house.device import torch_device
        torch, dev = torch_device()
        rows = torch.tensor([self.bc._r(fact), self.bc._r(question)], device=dev)
        self.bc.Z[rows[0]].copy_(1j * self.bc.Z[rows[1]])
        self.assertLess(float(residual_power(self.bc, rows, rows[1:]).max()), 1e-6)
        self.assertEqual(recalled_keys(self.state, [question]), [])

    def test_alien(self):
        self.sentence("в небе звезда")
        alien = self.sentence("как приготовить борщ из свёклы", "user_message")
        self.hc.lay(alien, "user_message")
        self.assertEqual(recalled(self.state, [alien]), [])
        self.assertEqual(recalled_keys(self.state, []), [])

    def test_causal_diamond_and_light_cone(self):
        from memory.crystal import causal_layers
        # Несравнимые боковые ветви. Пятая точка на нулевом интервале с началом.
        pts = np.array([[0,0,0,0], [2,1,0,0], [2,-1,0,0], [4,0,0,0], [1,0,0,1]])
        src, dst, depth = causal_layers(pts, np.tile(np.arange(5), (5, 1)))
        self.assertEqual(set(src[dst == 3]), {0, 1, 2, 4})
        self.assertTrue((depth[dst == 3] == 2).all())
        self.assertEqual(set(src[dst == 1]), {0})
        self.assertFalse((dst == 4).any())

    def test_propagation_and_adjoint(self):
        from house.device import torch_device
        torch, _ = torch_device()
        self.sentence("раз два три")
        b = self.bc
        x, y = b.Z[:2]
        # Независимое решение треугольной системы на малом кристалле.
        lat = b._lat
        matrix = torch.zeros((b.n, b.n), device=x.device)
        matrix[lat.future, lat.past] = 1
        degree = matrix.sum(0)[None] * matrix.sum(1)[:, None]
        a = (matrix / degree.clamp_min(1).sqrt()).to(x.dtype)
        propagated = lat.order(x)
        torch.testing.assert_close(propagated, x + a @ propagated)
        self.assertGreater(float((propagated - x - a @ x).norm()), 0.1)
        # Стимул на корнях. Измеряем только узлы вне досягаемости одного ребра.
        roots = matrix.sum(1) == 0
        distant = (matrix[:, roots].sum(1) == 0) & ~roots
        self.assertGreater(float(b.pulse(x * roots)[distant].norm()), 1e-5)
        self.assertEqual(float(b.pulse(x)[roots].norm()), 0.0)
        torch.testing.assert_close(torch.vdot(b.pulse(x), y), torch.vdot(x, b.pulse(y, True)),
                                   rtol=1e-4, atol=1e-4)

    def test_transfer_without_labels(self):
        self.bc._use_labels = False
        direct = self.sentence("aaa xxx yyy zzz")
        target = self.sentence("bbb ttt")
        other = self.sentence("ccc ddd")
        cue = self.sentence("aaa", "user_message")
        self.assertNotIn(target, dict(resonance(self.bc, self.hc, [cue])))
        before = self.bc.MP.clone()
        bridge = self.sentence("bbb xxx yyy zzz")
        from memory import echo
        with mock.patch.object(echo, "peaks", wraps=echo.peaks) as read:
            scores = dict(resonance(self.bc, self.hc, [cue]))
            read.assert_called_once_with(self.bc, self.bc._r(cue))
        self.assertIn(target, scores)
        self.assertIn(target, recalled_keys(self.state, [cue]))
        self.assertNotIn(other, scores)
        self.assertFalse(self.bc._labels)
        # Вся MC и все ключи на месте. Убираем только изменение связей MP.
        complete = self.bc.MP.clone()
        self.bc.MP.copy_(before)
        self.assertEqual(len(self.bc.now().members(bridge)), 4)
        self.assertEqual(recalled_keys(self.state, [cue]), [direct])
        self.bc.MP.zero_()
        self.assertEqual(recalled_keys(self.state, [cue]), [])
        self.bc.MP.copy_(complete)
        self.assertIn(target, recalled_keys(self.state, [cue]))
        self.bc.MC.zero_()
        self.assertEqual(recalled_keys(self.state, [cue]), [])

    def test_voice_and_limits(self):
        with mock.patch("speech.mouth.glob.glob", return_value=["en_US-a.onnx", "ru_RU-b.onnx"]):
            with mock.patch.dict(os.environ, BADDLE_PIPER_VOICE=""):
                self.assertEqual(_model(), "ru_RU-b.onnx")
            with mock.patch.dict(os.environ, BADDLE_PIPER_VOICE="en_US-a.onnx"):
                self.assertEqual(_model(), "en_US-a.onnx")
        ear = Ear()
        with mock.patch.object(ear, "_known", side_effect=lambda x: x):
            self.assertEqual(ear.read("Первое! Второе? Третье.", 2), [["первое"], ["второе"]])
