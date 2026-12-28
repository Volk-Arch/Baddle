"""Комплексный «тест ребёнка» — сквозная проверка живого организма Baddle целиком:
зрение + слух + V1-воображение по слову после сна + история вещей (перекрытие,
«щенок → взрослая собака», части) + 0-текстовая речь/мышление + 3 ночи Benna–Fusi + моторика MM."""
from __future__ import annotations

import gc
import tempfile
from pathlib import Path
from unittest import TestCase

import numpy as np

from house.runtime import Runtime
from memory.core import GRAIN_S, THING, WORD


def _textured_scene(color_rgb: tuple[int, int, int], seed: int, shape: tuple[int, int] = (96, 128)) -> np.ndarray:
    """Контрастный RGB-кадр со стабильной фактурой в центре фовеи (для честного V1 и Vision.see)."""
    rng = np.random.default_rng(seed)
    h, w = shape
    frame = np.full((h, w, 3), 24, dtype=np.uint8)
    # Фоновая сетка окружения (чтобы PlaceFloor видел сцену)
    for y in range(4, h - 4, 16):
        frame[y:y + 2, 4:w - 4] = 48
    for x in range(4, w - 4, 16):
        frame[4:h - 4, x:x + 2] = 48
    # Центральный объект под фовеей с уникальной цветной текстурой
    cy, cx = h // 2, w // 2
    r = min(h, w) // 4
    yy, xx = np.ogrid[:h, :w]
    mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
    base = np.array(color_rgb, dtype=np.float32)
    pat = rng.uniform(0.55, 1.0, size=(h, w, 1)).astype(np.float32)
    obj = np.clip(base[None, None, :] * pat, 0, 255).astype(np.uint8)
    frame[mask] = obj[mask]
    # Внутренние контрастные штрихи для габоров
    for _ in range(14):
        x0 = int(rng.integers(cx - r + 4, cx + r - 6))
        y0 = int(rng.integers(cy - r + 4, cy + r - 6))
        frame[y0:y0 + 3, x0:x0 + 6] = np.clip(base * 0.35 + 40, 0, 255).astype(np.uint8)
    return frame


def _morph(u: np.ndarray, v: np.ndarray, steps: int = 7) -> list[np.ndarray]:
    u = u / np.linalg.norm(u)
    v = v / np.linalg.norm(v)
    return [((1.0 - a) * u + a * v) / np.linalg.norm((1.0 - a) * u + a * v) for a in np.linspace(0.0, 1.0, steps)]


class ChildDevelopmentTest(TestCase):
    """Один живой ребёнок (`Runtime`) проходит сквозные этапы развития, сна и перезагрузки."""

    def tearDown(self):
        gc.collect()

    def test_stage1_and_stage2_see_hear_sleep_and_imagine_by_word(self):
        """Ребёнок видит красный мяч и синий кубик, слышит их имена, спит ночь,
        перезагружается из `.baddle` и с ЗАКРЫТЫМИ глазами представляет нужный цвет по слову!"""
        rt = Runtime()
        law = {"fov_deg": 90.0}
        red_ball = _textured_scene((235, 35, 35), seed=11)
        blue_cube = _textured_scene((35, 75, 235), seed=29)

        # Встреча 1: смотрит на красный мяч и слышит «мяч»
        for _ in range(4):
            rt.see(red_ball, None, law, 0.09)
            rt.live(0.09)
        rt.hear("мяч.", source="parent")
        for _ in range(6):
            rt.see(red_ball, None, law, 0.09)
            rt.live(0.09)
        rt.hear_out()

        # Небольшая пауза между предметами, затем синий кубик + «кубик»
        rt.live(0.5)
        for _ in range(4):
            rt.see(blue_cube, None, law, 0.09)
            rt.live(0.09)
        rt.hear("кубик.", source="parent")
        for _ in range(6):
            rt.see(blue_cube, None, law, 0.09)
            rt.live(0.09)
        rt.hear_out()

        bc = rt.substrate.belief_core
        k_by_lbl = {v: k for k, v in bc._labels.items()}
        self.assertIn("мяч", k_by_lbl)
        self.assertIn("кубик", k_by_lbl)
        k_ball, k_cube = k_by_lbl["мяч"], k_by_lbl["кубик"]

        # Ночь сна + полное сохранение/загрузка .baddle в чистый Runtime (0 живых THING в ОЗУ!)
        rt.sleep()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "child.baddle"
            self.assertTrue(rt.save(path)["ok"])
            rt2 = Runtime()
            self.assertTrue(rt2.load(path)["ok"])

        bc2 = rt2.substrate.belief_core
        self.assertFalse(bool((bc2.area == THING).any()), "после сна строки THING должны быть выметены")

        # Закрытые глаза: вызываем V1-образ ТОЛЬКО по слову (через MA → M_vis)!
        img_ball = rt2.imagine_wave(k_ball)
        img_cube = rt2.imagine_wave(k_cube)
        self.assertEqual(img_ball.shape, (32, 32, 3))
        # Красный мяч: красный канал заметно выше синего; синий кубик: синий выше красного!
        ball_r, ball_b = float(img_ball[..., 0].mean()), float(img_ball[..., 2].mean())
        cube_r, cube_b = float(img_cube[..., 0].mean()), float(img_cube[..., 2].mean())
        self.assertGreater(ball_r, ball_b + 15.0, f"образ 'мяч' не красный: R={ball_r:.1f}, B={ball_b:.1f}")
        self.assertGreater(cube_b, cube_r + 15.0, f"образ 'кубик' не синий: R={cube_r:.1f}, B={cube_b:.1f}")

    def test_stage3_object_permanence_evolution_and_occlusion(self):
        """Ребёнок следит за живой вещью через перекрытие и несколько снов эволюции
        («щенок → молодая → взрослая собака»), не теряя имя и не путая с новым объектом."""
        rt = Runtime()
        bc = rt.substrate.belief_core
        rng = np.random.default_rng(701)
        A, B, C, D, X = (rng.standard_normal(512) for _ in range(5))

        def show(code, dt=0.09, onset=False):
            t0 = rt._clock
            bc.input(THING, bc.project(code), t0, t0 + dt, onset=onset)
            rt.live(dt)

        # День 1: щенок A плавно становится B, одновременно родитель говорит «шарик»
        rt.hear("шарик.", source="parent")
        for i, v in enumerate(_morph(A, B, 7)):
            show(v, onset=(i == 0))
        rt.hear_out()
        k_word = next(k for k, v in bc._labels.items() if v == "шарик")
        # Слово отзвучало (рабочая память остыла), ребёнок всё ещё молча смотрит на B
        rt.live(2.5)
        show(B, onset=False)
        # Внезапное перекрытие чужим X без саккады (молча!) — не должно украсть имя
        for _ in range(3):
            show(X, onset=False)
        show(B, onset=False)
        rt.sleep()

        # День 2: B → C (молча, имени не говорят!) + сон
        for i, v in enumerate(_morph(B, C, 7)):
            show(v, onset=(i == 0))
        rt.sleep()

        # День 3: C → D (молча!) + сон
        for i, v in enumerate(_morph(C, D, 7)):
            show(v, onset=(i == 0))
        rt.sleep()

        now = bc.now()
        w_d, _, exact_d = now.name_for(bc.project(D))
        w_x, _, exact_x = now.name_for(bc.project(X))
        self.assertEqual((w_d, exact_d), (k_word, True))
        self.assertEqual((w_x, exact_x), (None, False))

    def test_stage4_textless_listening_reasoning_and_speech_after_sleep(self):
        """Ребёнок слышит связную историю, стирает ВСЕ текстовые ярлыки (0 текста в мозге!),
        спит ночь, перезагружается из `.baddle` и отвечает фонемной речью + живой волной H(t)."""
        rt = Runtime()
        story = [
            "Лодки у меори плоские, чтобы скользить по мелководью.",
            "На плоских лодках меори плывут к старому маяку.",
            "На старом маяке вечером горит яркий жёлтый фонарь.",
        ]
        for s in story:
            rt.hear(s, source="story")
            rt.hear_out()

        n_stripped = rt.strip_text_labels()
        self.assertGreater(n_stripped, 5)
        rt.use_text_labels = False
        rt.substrate.belief_core._use_labels = False
        rt.speech_mode = "phonemes"
        rt.sleep()

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "textless_child.baddle"
            self.assertTrue(rt.save(path)["ok"])
            rt2 = Runtime()
            self.assertTrue(rt2.load(path)["ok"])

        bc2 = rt2.substrate.belief_core
        self.assertEqual(len(bc2._labels), 0, "в 0-текстовом режиме ярлыков быть не должно")
        rt2.use_text_labels = False
        bc2._use_labels = False
        rt2.speech_mode = "phonemes"

        reply, lines = rt2.chat("Почему у меори плоские лодки?")
        self.assertTrue(reply.startswith("/") and reply.endswith("/") and len(reply) > 6, f"плохой IPA-ответ: {reply}")
        self.assertTrue(lines, "волновой резонанс не вспомнил историю после сна")
        sr, wav = rt2.hear_wave_thought(n_iter=15)
        self.assertGreater(sr, 8000)
        self.assertGreater(len(wav), 1000)

    def test_stage5_and_stage6_pfc_rules_planning_and_three_nights_dejavu(self):
        """Мышление ребёнка: роли (субъект ≠ объект), обобщение абстрактного правила MR
        на новое слово класса, планирование к цели H_goal и 3 ночи Benna–Fusi с дежавю."""
        rt = Runtime()
        bc = rt.substrate.belief_core
        rng = np.random.default_rng(42)
        words = [
            "кот", "мышь", "гонит",
            "волк", "заяц", "олень", "рысь", "камень",
            "лес", "бежит", "живой", "холодный",
            "дом", "тропа", "мост", "сад", "болото", "тупик",
            "шум_один",
        ]
        vocab = {w: rng.uniform(0.0, 2.0 * np.pi, bc.n) for w in words}
        t = 0.0

        def say_chunk(seq):
            nonlocal t
            for w in seq:
                bc.input(WORD, vocab[w], t, t + 0.30, label=w)
                t += 0.36
                bc.live_to(t)
            ck = bc.wrap(1)
            t += 0.30
            bc.live_to(t)
            return ck

        # Ролевой binding
        c1 = say_chunk(["кот", "гонит", "мышь"])
        t += 2.0
        bc.live_to(t)
        c2 = say_chunk(["мышь", "гонит", "кот"])
        self.assertNotEqual(c1, c2)
        self.assertEqual(bc._labels[bc._key_at[bc.replay_echo(bc._row[c1])[0]]], "кот")
        self.assertEqual(bc._labels[bc._key_at[bc.replay_echo(bc._row[c2])[0]]], "мышь")

        # Контекстный класс + перенос правила MR на «рысь» (не на «камень»)
        t += 2.0
        bc.live_to(t)
        for animal in ("волк", "заяц", "олень", "рысь"):
            for ctx in ("лес", "бежит"):
                say_chunk([animal, ctx])
                t += 1.0
                bc.live_to(t)
        say_chunk(["камень", "холодный"])
        t += 1.0
        bc.live_to(t)
        bc.input(WORD, vocab["живой"], t, t + 0.30, label="живой")
        t += 1.0
        bc.live_to(t)
        k_by = {v: k for k, v in bc._labels.items()}
        bc.bind_rule([k_by["волк"], k_by["заяц"], k_by["олень"]], k_by["живой"])

        # Ветвящийся путь к цели
        for _ in range(2):
            say_chunk(["дом", "болото", "тупик"])
            t += 1.0
            bc.live_to(t)
            say_chunk(["дом", "тропа", "мост", "сад"])
            t += 1.0
            bc.live_to(t)

        # Однократный шум, затем выгруженный после 3 ночей → проверяем дежавю в глубоких MK[1..4]
        k_once = bc.input(WORD, vocab["шум_один"], t, t + 0.30, label="шум_один")
        t += 0.6
        bc.live_to(t)

        # 3 ночи сна подряд + перезагрузка из .baddle!
        for _ in range(3):
            rt.sleep()
        bc._release([bc._r(k_once)])
        self.assertNotIn(k_once, bc)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "grown_child.baddle"
            self.assertTrue(rt.save(path)["ok"])
            rt2 = Runtime()
            self.assertTrue(rt2.load(path)["ok"])

        bc2 = rt2.substrate.belief_core
        k2 = {v: k for k, v in bc2._labels.items()}
        # После 3 ночей и перезагрузки: правило MR, планирование к цели и дежавю живы!
        conf_lynx = bc2.infer_rule_confident(k2["рысь"], threshold=0.5)
        conf_stone = bc2.infer_rule_confident(k2["камень"], threshold=0.5)
        self.assertFalse(conf_lynx["abstain"])
        self.assertEqual(bc2._labels[conf_lynx["answer"]], "живой")
        self.assertTrue(conf_stone["abstain"])

        plan = bc2.goal_plan(k2["дом"], k2["сад"], max_hops=6)
        self.assertTrue(plan["reached"])
        self.assertEqual([bc2._labels[k] for k in plan["path"]], ["дом", "тропа", "мост", "сад"])
        self.assertTrue(plan["goal_cleared"])

        fam_old = bc2.familiarity(vocab["шум_один"])
        fam_new = bc2.familiarity(rng.uniform(0.0, 2.0 * np.pi, bc2.n))
        self.assertTrue(fam_old["deja_vu"], f"ожидалось дежавю после 3 ночей: {fam_old}")
        self.assertFalse(fam_new["deja_vu"], f"ложное дежавю на новом шуме: {fam_new}")

    def test_stage7_body_motor_learning_and_inversion_recovery(self):
        """Тело и моторика MM: ребёнок учится тянуть 4 конечности по награде/боли,
        затем среда инвертируется («травма») — организм переучивается без сброса памяти."""
        rt = Runtime()
        rng = np.random.default_rng(99)
        channels = ["рука_Л", "рука_П", "нога_Л", "нога_П"]
        cue = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, rt.substrate.belief_core.n)).astype(np.complex64)
        target = {"рука_Л": 1.0, "рука_П": -1.0, "нога_Л": 1.0, "нога_П": -1.0}

        def train(steps: int, tgt: dict[str, float], explore: float = 0.28) -> float:
            last_r = 0.0
            for _ in range(steps):
                out = rt.motor_step(channels, cue=cue, reward=last_r, explore=explore)
                last_r = float(np.mean([out[c] * tgt[c] for c in channels]))
            eval_out = rt.motor_step(channels, cue=cue, reward=0.0, explore=0.0)
            return float(np.mean([eval_out[c] * tgt[c] for c in channels]))

        score_before = train(120, target)
        self.assertGreater(score_before, 0.35, f"моторика не выучила базу: {score_before:.3f}")

        inv_target = {k: -v for k, v in target.items()}
        score_after = train(200, inv_target, explore=0.35)
        self.assertGreater(score_after, 0.35, f"моторика не переучилась после инверсии: {score_after:.3f}")

    def test_stage8_natural_sleep_rule_generalization_and_chat_pfc(self):
        """Сквозная связка живой речи с PFC без единого ручного вызова `bind_rule` / `goal_plan`:
        ребёнок слышит обычные фразы, спит (ночью MR само консолидируется), а утром в `rt.chat()`
        сам обобщает «рысь → живой», молчит про «камень», находит путь «берег → … → маяк»
        и обучает 5-й уровень внимания (`attend_stats()['updates'] > 0`)."""
        rt = Runtime()
        rt.speech_mode = "phonemes"
        # Общий контекст класса + контрольный объект + причинный путь из РАЗДЕЛЬНЫХ эпизодов
        # («берег» и «маяк» никогда не звучали в одной фразе!)
        lessons = [
            "Волк бежит лес.", "Заяц бежит лес.", "Олень бежит лес.", "Рысь бежит лес.",
            "Камень лежит холод.",
            "Волк живой.", "Заяц живой.", "Олень живой.",
            "Берег болото.", "Болото тупик.",
            "Берег лодка.", "Лодка пролив.", "Пролив маяк.",
            "Берег лодка.", "Лодка пролив.", "Пролив маяк.",
        ]
        for s in lessons:
            rt.hear(s, source="teacher")
            rt.hear_out()
            rt.live(2.2)

        # Ночь: Hippocampus.replay_speech() сам переносит суждения в 2-й этаж MR!
        rt.sleep()
        self.assertIsNotNone(rt.substrate.belief_core.MR, "ночная консолидация должна создать MR")

        # 1) Живой вопрос о «рыси» (никогда не слышал «рысь живой»!) → обобщение из MR
        _r_lynx, lines_lynx = rt.chat("Рысь?")
        self.assertTrue(any("по общему правилу" in ln and "живой" in ln for ln in lines_lynx),
                        f"MR не обобщило правило на «рысь» в живом чате: {lines_lynx}")

        # 2) Контроль «камень» — не должно ложно приписывать «живой»
        _r_stone, lines_stone = rt.chat("Камень?")
        self.assertFalse(any("живой" in ln for ln in lines_stone),
                         f"ложное обобщение «живой» на «камень»: {lines_stone}")

        # 3) Живой вопрос с началом и целью → сшивает 3 раздельных эпизода в маршрут в ME
        _r_path, lines_path = rt.chat("Как берег ведёт в маяк?")
        self.assertTrue(any("путь в опыте" in ln and "лодка" in ln and "пролив" in ln for ln in lines_path),
                        f"goal_plan не сработал в живом чате: {lines_path}")

        # 4) 5-й уровень внимания сам обновился в ходе живого диалога
        stats = rt.substrate.belief_core.attend_stats()
        self.assertGreater(stats["updates"], 0, f"5-й уровень внимания не обновлялся в чате: {stats}")

    def test_stage9_unseen_light_recalls_the_experienced_wiring_after_sleep(self):
        """Один и тот же сдвиг света должен вернуть разные приводы при смене проводки."""
        from scripts.infant_transfer import WIRES, summarize, transfer

        for wiring in ((0, 1), (1, 0)):
            with self.subTest(wiring=wiring):
                report = transfer(42, free=True, wiring=wiring, textures=1)
                gc.collect()
                rows = report["rows"]
                self.assertEqual(len(rows), 20)  # 4 сдвига × (центр + 2 стороны × 2 фиксации)
                for row in rows:
                    self.assertEqual(row["wire"], WIRES[wiring[row["axis"]]])
                    self.assertTrue(all(np.isfinite(v).all() for v in row["currents"].values()))
                    self.assertFalse(any(row["currents"]["cold"]))

                # Те же токи, но экзаменатор поменял ожидаемые провода местами.
                # В обеих оценках за победу конкурируют все 12 приводов.
                other = summarize([dict(r, wire=WIRES[1 - wiring[r["axis"]]]) for r in rows])
                for stage in ("trained", "wake"):
                    for group, score in report["scores"].items():
                        self.assertGreater(score[stage], other[group][stage],
                                           (stage, group, score, other[group]))
