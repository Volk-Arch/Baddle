"""Короткие проверки без Piper, модели, сети и чужих сохранений."""
from __future__ import annotations

import os
from unittest import TestCase, mock

import numpy as np

from hearing.ear import Ear
from house.substrate import Substrate
from memory.core import CHUNK, GRAIN_S, THING, WORD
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
            self.hc.lay(k)
        return k

    def test_scene_follows_external_overlap_not_movement_in_memory(self):
        from types import SimpleNamespace
        from speech.conversation import _sentence_heard
        view = self.rng.uniform(0, 2*np.pi, self.bc.n)
        for start, end, replay, expected in [(0, 4, False, 0.), (4, 8, True, 0.),
                                             (4, 6, False, .5), (6, 8, False, .5), (4, 8, False, 1.)]:
            with self.subTest(start=start, end=end, replay=replay):
                bc = BeliefCore(512, k_bonds=16)
                state = Substrate(Hippocampus(), bc)
                bc.input(THING, view, start*GRAIN_S, end*GRAIN_S, key="вещь:дом", replay=replay)
                bc.live_to(4*GRAIN_S)
                for k, name in enumerate("город стоял на реке".split(), 4):
                    phase = self.rng.uniform(0, 2*np.pi, bc.n)
                    bc.input(WORD, phase, k*GRAIN_S, (k+1)*GRAIN_S, label=name, stream="book")
                bc.live_to(8*GRAIN_S)
                laid = {"episodes": []}
                _sentence_heard(SimpleNamespace(substrate=state), "book", laid)
                self.assertFalse(bc._scene)
                restored = Substrate.from_dict(state.to_dict())
                bc = restored.belief_core
                key, = laid["episodes"]
                y = bc._bond_read(bc._MK_tot, bc._row_phase(bc._r(key)))
                heard = (bc._z(view).conj() @ y) / bc.n
                self.assertAlmostEqual(float(heard.real), expected, delta=.08)
                # Та же половина экспозиции в начале и в конце фразы.
                turn = expected * ((start + end) / 4 - 3)
                self.assertAlmostEqual(float(heard.imag), turn, delta=.08)
                line, = recalled(restored, [], selected=[key])
                self.assertEqual(line.splitlines()[0], "  • вспомнилось — город стоял на реке")
                self.assertEqual("Одновременно воспринималось" in line, expected > 0)
                self.assertEqual("мысленно" in line, replay)

    def test_renaming_stream_does_not_change_memory(self):
        from types import SimpleNamespace
        from speech.conversation import _sentence_heard
        phase = self.rng.uniform(0, 2*np.pi, self.bc.n)
        for stream in ("book", "user_message", "self:3", "x"):
            bc = BeliefCore(512, k_bonds=16)
            state = Substrate(Hippocampus(), bc)
            bc.input(WORD, phase, 0, GRAIN_S, label="река", stream=stream)
            bc.live_to(GRAIN_S)
            laid = {"episodes": []}
            _sentence_heard(SimpleNamespace(substrate=state), stream, laid)
            self.assertEqual(state.to_dict()["hippocampus"],
                             {"episodes": laid["episodes"], "pending": laid["episodes"]})
            self.assertEqual(recalled(state, [], selected=laid["episodes"]), ["  • вспомнилось — река"])

    def test_bonds_appear_on_first_write_and_survive_binary_reload(self):
        from io import BytesIO
        from house.bundle import _pack_binary, _unpack_binary
        from house.device import torch_device
        torch, _ = torch_device()
        bc = self.bc
        self.assertFalse({"crystal_MC", "crystal_MM", "crystal_MR"} & bc.to_dict().keys())
        self.assertIsNone(bc._EM)
        key = self.sentence("река и берег")
        first, _, last = bc.now().members(key)
        bc.bind_rule([first], last)
        cue = self.waves["река"]
        bc.motor_step(["руль"], cue=cue)
        bc.motor_step(["руль"], reward=1.)
        self.assertIsNone(bc._EM)
        data = BytesIO()
        _pack_binary({"soul": self.state.to_dict(), "hearing": {"codes": {}}}, data)
        copy = Substrate.from_dict(_unpack_binary(data)["soul"]).belief_core
        self.assertEqual(copy.now().members(key), bc.now().members(key))
        for name in ("MC", "MR", "MM"):
            original = getattr(bc, name)
            self.assertGreater(float(original.norm()), 0)
            torch.testing.assert_close(getattr(copy, name), original, atol=1e-6, rtol=1e-3)

    def test_saved_voice_index_preserves_order_and_pending_only(self):
        a, b = self.sentence("река"), self.sentence("берег")
        data = self.state.to_dict()
        data["hippocampus"]["pending"] = [b]
        state = Substrate.from_dict(data)
        self.assertEqual(state.to_dict()["hippocampus"], {"episodes": [a, b], "pending": [b]})
        self.assertEqual(recalled(state, [], selected=[a]), ["  • вспомнилось — река"])
        self.assertEqual(state.hippocampus.replay_speech(state.belief_core, 28800), 1)
        self.assertEqual(state.to_dict()["hippocampus"]["pending"], [])
        state.hippocampus.clear()
        self.assertEqual(recalled(state, [], selected=[a]), [])

    def test_provenance_separates_observation_from_association_without_sources(self):
        bc = BeliefCore(2048, k_bonds=32)
        a, b, _, body = np.random.default_rng(41).uniform(0, 2*np.pi, (4, 2, bc.n))
        end = 8*GRAIN_S
        for _ in range(4):
            for i in (0, 1):
                bc.wake_at(0)
                bc.input(WORD, a[i], 0, end)
                bc.input(THING, b[i], 0, end, key=f"вещь:{i}")
                bc.live_to(end)
        bc.wake_at(0)
        bc.input(WORD, a[0], 0, end)
        bc.input(THING, b[1], 0, end, key="вещь:1")
        bc.feel("тело:толчок", body[0], 0, end, .5*np.sqrt(bc.n))
        bc.live_to(end)
        key = bc.wrap(1)
        hc = Hippocampus()
        hc.lay(key)
        restored = Substrate.from_dict(Substrate(hc, bc).to_dict())
        bc = restored.belief_core
        bc.wake_at(0, slept=28800)
        self.assertFalse(bc._labels)
        seen, inner = bc.now().provenance(key)
        self.assertEqual(set(seen), {"вещь:1", "тело:толчок"})
        self.assertIn("вещь:0", inner)
        self.assertNotIn("вещь:1", inner)
        bc._MK_tot.zero_()
        self.assertEqual(bc.now().provenance(key), ({}, {}))

    def test_reverse_echo_of_an_observation_is_not_an_inferred_view(self):
        bc = self.bc
        for key in ("chunk:0", "вещь:вид", "вещь:эхо", "вещь:мысль"):
            bc._alloc(key, self.rng.uniform(0, 2*np.pi, bc.n))
        address = bc._row_phase(0)
        bc._bond_write(bc._MK_tot, address, bc.Z[1])
        bc._mk_active = True
        # Контрольный детектор точно совпадает с обратным эхом внешней записи.
        bc.Z[2] = bc._bond_read_back(bc._MK_tot, address).sgn()
        outer, inner = bc.now().provenance("chunk:0", [])
        self.assertEqual(set(outer), {"вещь:вид"})
        self.assertFalse(inner)
        bc._MK_tot.add_(address[:, None] * (.22 * bc.Z[3])[bc._lat.nbr].conj())
        outer, inner = bc.now().provenance("chunk:0", [])
        self.assertEqual(set(outer), {"вещь:вид"})
        self.assertEqual(set(inner), {"вещь:мысль"})

    def test_two_observations_do_not_create_a_third_from_their_echoes(self):
        bc = BeliefCore(2048, k_bonds=32)
        for key in ("chunk:0", "вещь:A", "вещь:B", "вещь:смесь", "вещь:похожая"):
            bc._alloc(key, self.rng.uniform(0, 2*np.pi, bc.n))
        bc.Z[3, ::3] = bc.Z[1, ::3]
        bc.Z[3, 1::3] = bc.Z[2, 1::3]
        bc.Z[4, :1900] = bc.Z[1, :1900]
        bc._bond_write(bc._MK_tot, bc._row_phase(0), bc.Z[1] + bc.Z[2])
        bc._mk_active = True
        outer, inner = bc.now().provenance("chunk:0", [])
        self.assertEqual(set(outer), {"вещь:A", "вещь:B"})
        self.assertFalse(inner)

    def test_same_words_recover_the_scene_matching_the_current_view(self):
        bc = BeliefCore(2048, k_bonds=32)
        hc = Hippocampus()
        words, views, other, body = self.rng.uniform(0, 2*np.pi, (4, 2, bc.n))

        def hear(phrase, view, touch):
            bc.wake_at(0)
            for i, z in enumerate(phrase):
                bc.input(WORD, z, 4*i*GRAIN_S, 4*(i+1)*GRAIN_S)
            bc.input(THING, views[view], 0, 8*GRAIN_S, key=f"вещь:{view}")
            if touch is not None:
                bc.feel(f"тело:ось{touch}", body[touch], 0, 8*GRAIN_S, .7*np.sqrt(bc.n))
            bc.live_to(8*GRAIN_S)
            key = bc.wrap(1)
            hc.lay(key)
            return key

        keys = [hear(words, i, i) for i in (0, 1)]
        self.assertNotEqual(*keys)
        self.assertEqual(bc.now().members(keys[0]), bc.now().members(keys[1]))
        # В другой истории у тех же образов обратное сочетание ощущений.
        for i in (0, 1):
            hear(other, i, 1-i)
        for i in (0, 1):
            q = hear([words[0], self.rng.uniform(0, 2*np.pi, bc.n)], i, None)
            state = Substrate.from_dict(Substrate(hc, bc).to_dict())
            state.belief_core.wake_at(0, slept=28800)
            best = recalled_keys(state, [q])[0]
            self.assertEqual(best, keys[i])
            sensed, _ = state.belief_core.now().provenance(best)
            self.assertEqual(set(sensed), {f"вещь:{i}", f"тело:ось{i}"})

    def test_expected_touch_without_contact_is_only_internal(self):
        bc = BeliefCore(2048, k_bonds=32)
        word, touch = self.rng.uniform(0, 2*np.pi, (2, bc.n))
        keys = []
        for i in range(6):
            bc.wake_at(0)
            bc.input(WORD, word, 0, 8*GRAIN_S)
            if i < 5:
                bc.feel("тело:толчок", touch, 0, 8*GRAIN_S, .7*np.sqrt(bc.n))
            bc.live_to(8*GRAIN_S)
            keys.append(bc.wrap(1))
        self.assertEqual(len(set(keys[:-1])), 1)
        bc.wake_at(0, slept=28800)
        seen, inner = bc.now().provenance(keys[0])
        self.assertIn("тело:толчок", seen)
        self.assertNotIn("тело:толчок", inner)
        seen, inner = bc.now().provenance(keys[-1])
        self.assertNotIn("тело:толчок", seen)
        self.assertIn("тело:толчок", inner)

    def test_long_fixation_does_not_mask_a_quiet_sound(self):
        from memory import echo
        bc = BeliefCore(2048, k_bonds=32)
        view, sound = self.rng.uniform(0, 2*np.pi, (2, bc.n))
        bc.input(THING, view, 0, 160*GRAIN_S, key="вещь:вид")
        bc.live_to(159*GRAIN_S)
        bc.incident(bc._z(sound), .2, stream="x")
        bc.live_to(160*GRAIN_S)
        fragment = bc._coherent(WORD, sound, 0)
        echo.onset(bc, "x", bc._r(fragment), start=159)
        key = bc.wrap(1, stream="x")
        bc.wake_at(0, slept=28800)
        self.assertEqual(set(bc.now().provenance(key)[0]), {fragment, "вещь:вид"})

    def test_stream_scene_uses_simultaneous_light_even_with_next_frame_queued(self):
        from house.device import torch_device
        from memory.crystal import EAR
        torch, _ = torch_device()
        bc = self.bc
        first, second = self.rng.normal(size=(2, 32))
        bc.retina(first, 0, GRAIN_S)
        bc.retina(second, GRAIN_S, 2*GRAIN_S)
        sound = bc._z(self.rng.uniform(0, 2*np.pi, bc.n))
        heard = .3 * bc.medium.wire(sound.sgn(), EAR)
        for grain in (0, 1):
            light = bc._light[0]
            self.assertEqual(light.start, grain)
            bc.incident(sound, .3, stream=grain)
            bc.live_to((grain + 1) * GRAIN_S)
            span, outer, _ = bc._scene[grain]
            self.assertEqual(span, 1)
            torch.testing.assert_close(outer[0], heard + light.level * light.wave)

    def test_stream_scene_includes_sound_and_body_before_word_closure(self):
        from memory import echo
        bc = self.bc
        body, sound = self.rng.uniform(0, 2*np.pi, (2, bc.n))
        bc.feel("тело:толчок", body, 0, GRAIN_S, .5*np.sqrt(bc.n))
        bc.incident(bc._z(sound), .75, stream="radio")
        bc.live_to(GRAIN_S)
        row = bc._coherent(WORD, sound, 0)
        echo.onset(bc, "radio", bc._r(row), start=0)
        key = bc.wrap(1, stream="radio")
        y = bc._bond_read(bc._MK_tot, bc._row_phase(bc._r(key)))
        from memory.crystal import EAR
        from house.device import torch_device
        torch, _ = torch_device()
        torch.testing.assert_close(y, .75*bc.medium.wire(bc._z(sound), EAR) + .5*bc.Z[bc._r("тело:толчок")])
        self.hc.lay(key)
        self.assertEqual(set(bc.now().provenance(key)[0]), {row, "тело:толчок"})
        line, = recalled(self.state, [], selected=[key])
        self.assertIn("я это слышал", line)
        self.assertIn("толчок", line)
        bc.MC.zero_()
        self.assertNotIn(row, bc.now().provenance(key)[0])

    def test_closing_heard_sound_does_not_play_it_into_silence(self):
        from memory import echo
        bc = self.bc
        # Ухо отдаёт закончившийся отпечаток для записи. Звук уже прошёл.
        phase = self.rng.uniform(0, 2*np.pi, bc.n)
        word = bc._coherent(WORD, phase, 0)
        echo.onset(bc, "radio", bc._r(word))
        phrase = bc.wrap(1, stream="radio")
        bc.wrap(2, stream="radio")
        bc.wrap(3, stream="radio")
        bc.live_to(GRAIN_S)
        self.assertEqual(float(bc.H.norm()), 0.)
        self.assertEqual(bc.now().members(phrase), [word])

    def test_three_phrases_share_one_live_wave_without_restarting_on_close(self):
        bc = BeliefCore(2048, k_bonds=32)
        rng = np.random.default_rng(124)
        rows = []
        for voice in range(3):
            for j in range(4):
                key = bc.input(WORD, rng.uniform(0, 2*np.pi, bc.n),
                               j*GRAIN_S, (j+1)*GRAIN_S, stream=str(voice))
                rows.append(bc._r(key))
        bc.live_to(4*GRAIN_S)
        chunks = [bc.wrap(1, stream=str(i)) for i in range(3)]
        bc.live_to(5*GRAIN_S)
        self.assertIsNone(bc.H_play)
        for order in (chunks, chunks[::-1]):
            bc.wake_at(0)
            for key in order:
                bc.input(CHUNK, None, 0, GRAIN_S, key=key)
            for t in range(1, 5):
                bc.live_to(t*GRAIN_S)
                self.assertEqual((bc.x[rows] > 0).tolist(), [i < t for i in range(4)] * 3)

    def test_playback_consumes_the_heard_part_and_leaves_the_other_voice(self):
        from memory import echo
        bc = self.bc
        rows = [bc._alloc(f"слово:{i}", self.rng.uniform(0, 2*np.pi, bc.n)) for i in range(3)]
        a, b, c = bc.Z[rows]
        for heard, expected in ((a, [1]), (c, [0, 1])):
            bc.wake_at(0)
            bc.H_play = a + b
            bc.incident(heard, 1.)
            feed = echo.play(bc, bc.live.float(), 1.)
            self.assertEqual(feed.nonzero().flatten().tolist(), expected)
            self.assertIsNone(bc.H_play)

    def test_boundaries_repeats_and_restart(self):
        self.sentence("слово предназначения")
        words = [f"слово{i}" for i in range(28)] + ["геральт", "узнал", "геральта", "геральт"]
        k = self.sentence(" ".join(words))
        self.bc.live_to(self.bc.lived_to + 0.12)
        self.bc.wake_at(0)
        self.bc._sweep()
        self.assertEqual(len(self.hc), 2)
        self.assertEqual(len(self.hc.to_dict(self.bc)["episodes"]), 2)
        saved = self.state.to_dict()
        restored = Substrate.from_dict(saved)
        now = restored.belief_core.now()
        self.assertEqual([now.label(w) for w in now.members(k)], words)
        self.assertIn(k, restored.hippocampus)
        self.assertEqual(restored.hippocampus.replay_speech(restored.belief_core, 0), 0)
        before = restored.belief_core.MA[0].clone()
        self.assertEqual(restored.hippocampus.replay_speech(restored.belief_core, 28800), 2)
        self.assertTrue(bool((before != restored.belief_core.MA[0]).any()))
        self.assertEqual(restored.hippocampus.replay_speech(restored.belief_core, 28800), 0)

    def test_sleep_moves_the_wave_and_clears_working_state(self):
        from house.device import torch_device
        torch, _ = torch_device()
        b = self.bc
        self.sentence("снег тихо падает")
        b.MA.zero_()
        b._MA_tot.zero_()
        self.assertEqual(self.hc.replay_speech(b, 28800), 1)
        written = b.MA[0].clone()
        self.assertGreater(float(written.norm()), 0)
        b.H.fill_(1)
        b.wake_at(b.lived_to, slept=28800)
        self.assertFalse(b.H.any())
        self.assertFalse(self.hc.replay_speech(b, 28800))
        self.assertLess(float(b.MA[0].norm()), .1 * float(written.norm()))
        self.assertGreater(float(b._MA_tot.norm()), .95 * float(written.norm()))
        torch.testing.assert_close(b._MA_tot, b._water(b.MA))
        self.assertGreater(float(b.MA[-1].norm()), 0)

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
            self.assertIn(k, restored.hippocampus)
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
        self.assertNotIn("unfold", self.bc.to_dict())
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

    def test_shared_part_recovers_each_order_through_the_same_bonds(self):
        bc = self.bc
        a, x, b = [self.sentence(s) for s in ("шёл дождь", "вот дом", "у реки")]
        p = bc.wrap(2, stream="book")
        self.assertEqual(x, self.sentence("вот дом"))
        c = self.sentence("за лесом")
        q = bc.wrap(2, stream="book")
        story = bc.wrap(3, stream="book")
        state = Substrate.from_dict(self.state.to_dict())
        bc = state.belief_core
        bc.wake_at(0, slept=28800)
        now = bc.now()
        self.assertEqual(dict(now.enclosing(x)), {p: [a, x, b], q: [x, c]})
        self.assertEqual(dict(now.enclosing(p)), {story: [p, q]})
        self.assertEqual(list(now.enclosing(story)), [])
        self.assertIn("в ряду других фраз", recalled(state, [], selected=[x])[0])
        mp = bc.MP.clone()
        bc.MP.zero_()
        self.assertEqual(list(now.enclosing(x)), [])
        self.assertEqual(recalled(state, [], selected=[x]), ["  • вспомнилось — вот дом"])
        bc.MP.copy_(mp)
        bc.MC.zero_()
        self.assertEqual(list(now.enclosing(x)), [])

    def test_one_shared_neighbour_cannot_transfer(self):
        self.sentence("aaa xxx")
        self.sentence("bbb xxx")
        target = self.sentence("bbb yyy")
        cue = self.sentence("aaa", "user_message")
        self.assertNotIn(target, recalled_keys(self.state, [cue]))

    def test_cancel_same_phase_under_another_key(self):
        fact = self.sentence("у причала синяя лодка")
        question = self.sentence("какого цвета лодка", "user_message")
        self.hc.lay(question)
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
        self.hc.lay(alien)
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
        # Раскрываем все пары исходных событий, без сжатия по проекциям.
        from memory.crystal import cut
        p = cut(b.n)[0][:, :4]
        dt = p[:, None, 0] - p[None, :, 0]
        earlier = dt > np.linalg.norm(p[:, None, 1:] - p[None, :, 1:], axis=2)
        direct = earlier & ~(earlier @ earlier)
        copies = (p[:, None] == p[None, :]).all(2).sum(0)
        matrix += torch.as_tensor(direct / np.outer(copies, copies), device=x.device)
        degree = matrix.sum(0)[None] * matrix.sum(1)[:, None]
        a = (matrix / degree.sqrt()).nan_to_num().to(x.dtype)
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

    def test_name_follows_heard_word_not_queue(self):
        from house.runtime import Runtime
        with mock.patch.object(Substrate, "fresh", return_value=self.state):
            rt = Runtime(auto_load=False)
        rt.ear = mock.Mock()
        rt.ear.read.return_value = [["пёс"]]
        rt.ear.code.return_value = self.rng.normal(size=32)
        rt.ear.sound_time.return_value = 0.36
        rt.ear.pop_sensory.return_value = (None, "")
        bc = self.bc
        bc._use_labels = False
        a, b = self.rng.uniform(0, 2*np.pi, (2, bc.n))
        old = bc.input(THING, a, 0, 0.30)
        rt.live(0.06)
        rt.talk.sounds("user_message", 0.60)
        laid = rt.hear("пёс", source="user_message")
        self.assertIsNone(bc.now().name_of(old)[0])
        self.assertFalse((bc.area[:bc._m] == WORD).any())
        rt.live(0.51)
        current = bc.input(THING, b, 0.57, 0.96)
        rt.hear_out(laid["end"])
        word, = bc.now().members(laid["episodes"][0])
        self.assertIsNone(bc.now().name_of(old)[0])
        self.assertEqual(bc.now().name_of(current)[0], word)
        self.assertFalse(hasattr(bc, "_members"))
        self.assertFalse(bc._labels)
        self.assertEqual(rt.sleep(8*3600)["speech_replayed"], 1)
        bc._sweep()
        self.assertNotIn(current, bc)
        bc._ME_tot.zero_()
        self.assertEqual(bc.now().name_for(b)[0], word)
        self.assertIsNone(bc.now().name_for(a)[0])
        bc._MA_tot.zero_()
        self.assertIsNone(bc.now().name_for(b)[0])

    def test_radio_stays_contiguous_when_house_wakes_less_often_than_packets(self):
        from hearing.cochlea import SR
        from hearing.stream import SoundStream
        from house.runtime import Runtime
        from world.radio import RadioFeed
        with mock.patch.object(Substrate, "fresh", return_value=self.state):
            rt = Runtime(auto_load=False)
        radio = RadioFeed(rt, 'local')
        radio._stream = SoundStream(self.bc, SR)
        stamps = []
        incident = self.bc.incident

        def record(*args, **kwargs):
            stamps.append(self.bc.lived_to)
            return incident(*args, **kwargs)

        def wake(until):
            while rt._clock < until - 1e-9:
                rt.live(rt.MOMENT_S)

        with mock.patch.object(rt, '_clock_owned', return_value=True), \
                mock.patch.object(rt, 'hear_out', side_effect=wake), \
                mock.patch.object(self.bc, 'incident', side_effect=record):
            for packet in np.split(np.sin(.24 * np.arange(round(.96 * SR))), 8):
                radio._play(packet)
            wake(rt.talk.end())
        self.assertEqual(len(stamps), 32)
        np.testing.assert_allclose(np.diff(stamps), GRAIN_S)

    def test_audio_feed_and_reload_without_resonator(self):
        from io import BytesIO
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from scipy.io import wavfile
        from api.app import app
        from house.runtime import Runtime
        with mock.patch.object(Substrate, "fresh", return_value=self.state):
            rt = Runtime(auto_load=False)
        with mock.patch('api._core._runtime', rt):
            client = app.test_client()
            wav = BytesIO()
            wavfile.write(wav, 8000, np.sin(.36 * np.arange(1200)).astype(np.float32))
            response = client.post('/api/audio/feed', data=wav.getvalue())
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.get_json()['ok'])
            self.assertFalse(hasattr(rt, 'surface'))
            self.assertNotIn('surface', rt._bundle())
            self.assertEqual(client.get('/api/mind/body').status_code, 404)
            self.assertEqual(client.post('/api/voice/body').status_code, 404)
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'body.baddle'
            saved = rt.save(path)
            self.assertTrue(saved['ok'], saved)
            loaded = rt.load(path)
            self.assertTrue(loaded['ok'], loaded)
            self.assertFalse(hasattr(rt, 'surface'))
            rt.live(.100)

    def test_same_spectral_path_at_another_speed_keeps_its_order(self):
        t = np.arange(64)[:, None] / 64
        f = np.arange(24)
        env = np.exp(-(f-6-4*np.sin(7*t))**2/3) + np.exp(-(f-12-6*t)**2/10)
        wave = Ear._bank(env)

        def similarity(x):
            other = Ear._bank(x)
            return np.vdot(wave, other) / (np.linalg.norm(wave) * np.linalg.norm(other))

        self.assertGreater(similarity(np.repeat(env, 2, axis=0)), .99)
        self.assertLess(similarity(env[::-1]), .5)
        np.testing.assert_allclose(wave, Ear._bank(env * 3), atol=1e-12)

    def test_repeated_word_keeps_its_code_and_duration_after_reload(self):
        from speech import mouth
        t = np.arange(4410) / 22050
        wav = np.sin(2*np.pi*440*t)
        with mock.patch.object(mouth, 'available', return_value=True), \
                mock.patch.object(mouth, 'voice_signature', return_value=('test',)), \
                mock.patch.object(mouth, 'say_words_with_ipa', return_value=({'тон': wav}, {})):
            ear = Ear()
            ear.read('тон тон')
            ear.pop_sensory('тон')
        other = Ear()
        other.load(ear.to_dict())
        self.assertIsNotNone(other.code('тон'))
        np.testing.assert_allclose(ear.code('тон'), other.code('тон'), atol=1e-4)
        self.assertAlmostEqual(ear.sound_time('тон'), other.sound_time('тон'), places=3)

    def test_nested_phoneme_playback_preserves_repeated_words(self):
        from house.runtime import Runtime
        with mock.patch.object(Substrate, 'fresh', return_value=self.state):
            rt = Runtime(auto_load=False)
        self.sentence('да да', 'book')
        paragraph = self.bc.wrap(2, stream='book')
        with mock.patch.object(rt.cortex, 'decode_phonemes', return_value='da'), \
                mock.patch('speech.mouth.synthesize_ipa', return_value=(22050, np.ones(1))):
            self.assertEqual(rt.speak_wave_phonemes(paragraph)[0], 'da da')

    def test_moving_visual_address_learns_only_residual(self):
        from vision.imagery import VisualCortex
        v = VisualCortex(n=128)
        image = np.full((32, 32, 3), [20, 100, 227], np.uint8)
        for phase in (np.ones(128, complex), np.tile([1j, -1j], 64)):
            v.imprint('same', phase, image, full_frame=True)
            v.imprint('same', phase, image, full_frame=True)
            np.testing.assert_allclose(v.imagine(phase), image, atol=1)

    def test_replay_adds_only_the_part_absent_from_the_cue(self):
        from house.device import torch_device
        torch, _ = torch_device()
        bc = self.bc
        self.sentence("дом")
        ma = bc._MA_tot.clone()
        self.assertEqual(self.hc.replay_speech(bc, 3600), 1)
        torch.testing.assert_close(bc._MA_tot, ma, atol=1e-6, rtol=1e-5)

        whole = self.sentence("дом стоит у реки")
        rows = bc.replay_echo(bc._r(whole))
        cue = bc._cue(bc.Z[rows].sum(0))
        ma = bc._MA_tot.clone()
        self.assertEqual(self.hc.replay_speech(bc, 3600), 1)
        added = bc._bond_read(bc._MA_tot - ma, cue)
        self.assertLess(abs(float((cue.conj() @ added).real / bc.n)), 1e-5)
        self.assertGreater(float((bc.Z[bc._r(whole)].conj() @ added).real / bc.n), 0.5)

    def test_explanation_cannot_lend_a_name_without_a_wave(self):
        bc = self.bc
        a, b, c = self.rng.uniform(0, 2*np.pi, (3, bc.n))
        seen = bc.input(THING, a, 0, 0.36)
        word = bc.input(WORD, b, 0, 0.36, stream="book")
        bc.live_to(0.36)
        other = bc.input(THING, c, 0.36, 0.72)
        self.assertIsNone(bc.now().name_of(other)[0])
        self.assertEqual(bc.now().name_of(seen)[::2], (word, True))
        self.assertNotIn("links", bc.to_dict())
        self.assertEqual(bc.now().name_for(c), (None, 0., False))

    def test_reverse_peak_distinguishes_a_similar_view(self):
        bc = self.bc
        view, voice = self.rng.uniform(0, 2*np.pi, (2, bc.n))
        seen = bc.input(THING, view, 0, 0.36)
        word = bc.input(WORD, voice, 0, 0.36)
        bc.live_to(0.36)
        similar = bc.input(THING, view + self.rng.uniform(-1, 1, bc.n), 0.36, 0.72)
        self.assertEqual(bc.now().name_of(seen)[::2], (word, True))
        self.assertEqual(bc.now().name_of(similar)[::2], (word, False))

    def test_a_weaker_view_can_recover_the_name_without_claiming_identity(self):
        bc = self.bc
        view, word, other = self.rng.uniform(0, 2*np.pi, (3, bc.n))
        bc.input(THING, view, 0, .36)
        called = bc.input(WORD, word, 0, .36)
        bc.live_to(.36)
        # Половина увиденного закрыта другим сигналом.
        other[::2] = view[::2]
        probe = bc.input(THING, other, .36, .72)
        name, share, identical = bc.now().name_of(probe)
        self.assertEqual(name, called)
        self.assertGreater(share, 0)
        self.assertLess(share, .5)
        self.assertFalse(identical)

    def test_repeated_view_does_not_dilute_the_name(self):
        bc = self.bc
        view, voice = self.rng.uniform(0, 2*np.pi, (2, bc.n))
        seen = bc.input(THING, view, 0, 0.36)
        word = bc.input(WORD, voice, 0, 0.36)
        bc.live_to(0.36)
        self.assertEqual(bc.now().name_of(seen)[0], word)
        for _ in range(6):
            t = bc.lived_to
            again = bc.input(THING, view, t, t + 0.12)
            bc.live_to(t + 0.12)
            self.assertEqual(again, seen)
            self.assertEqual(bc.now().name_of(again)[::2], (word, True))

    def test_names_resist_one_mismatch_and_follow_repeated_change(self):
        bc = self.bc
        phases = np.random.default_rng(73).uniform(0, 2*np.pi, (4, bc.n))
        things, names = ["вещь:1", "вещь:2"], ["слово:1", "слово:2"]

        def pair(i, j, stream="book"):
            t = bc.lived_to
            bc.input(THING, phases[i], t, t + 0.36, key=things[i])
            bc.input(WORD, phases[2+j], t, t + 0.36, key=names[j], stream=stream)
            bc.live_to(t + 0.36)

        def read():
            return [bc.now().name_of(k)[0] for k in things]

        for _ in range(3):
            pair(0, 0)
            pair(1, 1)
        self.assertEqual(read(), names)
        pair(0, 1, "user_message")
        self.assertEqual(read(), names)
        for _ in range(6):
            pair(0, 1)
            pair(1, 0)
        self.assertEqual(read(), names[::-1])

    def test_answer_plays_the_exact_act_and_manual_listen_reads_again(self):
        import base64
        import threading
        from flask import Flask
        from api.routes import chat, sensors
        from house.runtime import Runtime
        from speech.conversation import Talk
        from speech.mouth import wav_bytes
        app = Flask(__name__)
        app.register_blueprint(chat.bp)
        app.register_blueprint(sensors.bp)
        rt = mock.Mock(_core=threading.RLock(), _clock=1., talk=Talk(), use_text_labels=False)
        rt.speech_mode = "phonemes"
        sr, wav = 22050, np.arange(1000, dtype=np.float32)
        rt.speak_wave_phonemes.return_value = ("a", sr, wav)
        rt.hear_wave_thought.return_value = (sr, -wav)
        client = app.test_client()
        with mock.patch.object(chat, "get_runtime", return_value=rt), \
             mock.patch.object(sensors, "get_runtime", return_value=rt), \
             mock.patch("speech.conversation.read_into_field", return_value={"episodes": [], "end": 1.}), \
             mock.patch("speech.language.recalled_keys", return_value=["a"]), \
             mock.patch("speech.language.recalled", return_value=[]):
            reply = client.post("/api/chat", json={"text": "звук"}).get_json()
            self.assertEqual(base64.b64decode(reply["audio"]), wav_bytes(sr, wav))
            rt.speak_wave_phonemes.assert_called_once_with(target=["a"])
            self.assertAlmostEqual(rt.talk.voice_end("baddle"), 1 + len(wav)/sr)
            self.assertNotIn("audio", rt.talk.turns[-1])
            rt.speech_mode = "wave"
            act = object()
            rt.talk.take(act)
            Runtime._say(rt, ["звук"], act)
            event = rt.emit.call_args.args[1]
            self.assertEqual(base64.b64decode(event["audio"]), wav_bytes(sr, -wav))
            rt.hear_wave_thought.assert_called_once()
            rt.hear_wave_thought.return_value = (sr, wav)
            self.assertEqual(client.post("/api/voice/wave_audio").data, wav_bytes(sr, wav))
            self.assertEqual(rt.hear_wave_thought.call_count, 2)

    def test_voice_and_limits(self):
        with mock.patch("speech.mouth.glob.glob", return_value=["en_US-a.onnx", "ru_RU-b.onnx"]):
            with mock.patch.dict(os.environ, BADDLE_PIPER_VOICE=""):
                self.assertEqual(_model(), "ru_RU-b.onnx")
            with mock.patch.dict(os.environ, BADDLE_PIPER_VOICE="en_US-a.onnx"):
                self.assertEqual(_model(), "en_US-a.onnx")
        ear = Ear()
        with mock.patch.object(ear, "_known", side_effect=lambda x: x):
            self.assertEqual(ear.read("Первое! Второе? Третье.", 2), [["первое"], ["второе"]])
