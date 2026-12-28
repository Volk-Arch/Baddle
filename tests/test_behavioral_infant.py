"""Базовые поведенческие пробы «как у человека / младенца» на живом Runtime Baddle:
1. Зрительное слежение за движущимся цветным кругом (по горизонтали и вертикали).
2. Полная цепь «глаз → голова (шея) → тело (поворот)» за боковой целью.
3. Реакция на внезапную новизну (переключение взгляда с привычного стимула на новый).
4. Межмодальный поиск взглядом по слову («Где шар? / Где куб?») после сна и перестановки мест.
5. Зеркальное возбуждение собственной моторики при пассивном наблюдении чужого движения.
6. Смена направления слежения на прямом и обратном проходах.
7. Различение встречных движений цели при одинаковом повороте головы.
"""
from __future__ import annotations

from copy import copy
import gc
import os
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from house.runtime import Runtime
from memory.core import THING
from world.room import RoomBody
from world.room_link import DT, SHAPE


def _circle_frame(cx_px: int, cy_px: int, rgb: tuple[int, int, int], radius: int = 24,
                  bg: int = 120, base: np.ndarray | None = None) -> np.ndarray:
    h, w = SHAPE[:2]
    frame = np.full(SHAPE, bg, np.uint8) if base is None else base.copy()
    yy, xx = np.ogrid[:h, :w]
    mask = (yy - cy_px) ** 2 + (xx - cx_px) ** 2 <= radius ** 2
    frame[mask] = rgb
    return frame


def _grating_patch(orientation: int, size: int = 48) -> np.ndarray:
    yg, xg = np.indices((size, size))
    grid = xg if orientation == 0 else yg
    bar = np.where(grid % 8 < 4, 224, 32).astype(np.uint8)
    return np.repeat(bar[..., None], 3, axis=-1)


class BehavioralInfantTests(TestCase):
    @classmethod
    def setUpClass(cls):
        # The two sides of a behavioural probe must start on the same
        # numerical trajectory. Parallel CUDA reductions can otherwise change
        # the accumulated visual memory before the observer even switches sides.
        workspace = patch.dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8")
        workspace.start()
        cls.addClassCleanup(workspace.stop)
        import torch
        cls.addClassCleanup(torch.use_deterministic_algorithms,
                            torch.are_deterministic_algorithms_enabled(),
                            warn_only=torch.is_deterministic_algorithms_warn_only_enabled())
        torch.use_deterministic_algorithms(True)

    def tearDown(self):
        # Каждый Runtime владеет графами глаза. Не держим циклы ссылок
        # предыдущей пробы до конца серии на одной видеокарте.
        gc.collect()

    def test_01_visual_tracking_of_moving_colored_circle(self):
        """Глаз плавно следит за движущимся цветным кругом по обеим осям (X и Y)."""
        h, w = SHAPE[:2]
        law = {"fov_deg": 90.0}

        rt_x = Runtime(auto_load=False)
        xs = np.linspace(-0.34, 0.34, 16)
        gx = []
        for ang in xs:
            cx = int((0.5 + 0.5 * np.tan(ang)) * w)
            fr = _circle_frame(cx, h // 2, (235, 40, 40), radius=24)
            rt_x.see(fr, None, law, DT)
            rt_x.live(DT)
            gx.append(float(rt_x.gaze.eye[0]))
        corr_x = float(np.corrcoef(xs[2:], gx[2:])[0, 1])
        self.assertGreater(corr_x, 0.75, f"слабое горизонтальное слежение: corr={corr_x:.3f}, gx={np.degrees(gx).round(1)}")

        rt_y = Runtime(auto_load=False)
        ys = np.linspace(-0.22, 0.22, 14)
        gy = []
        for ang in ys:
            cy = int((0.5 - 0.5 * (w / h) * np.tan(ang)) * h)
            fr = _circle_frame(w // 2, cy, (40, 195, 70), radius=22)
            rt_y.see(fr, None, law, DT)
            rt_y.live(DT)
            gy.append(float(rt_y.gaze.eye[1]))
        corr_y = float(np.corrcoef(ys[2:], gy[2:])[0, 1])
        self.assertGreater(corr_y, 0.65, f"слабое вертикальное слежение: corr={corr_y:.3f}, gy={np.degrees(gy).round(1)}")

    def test_02_eye_head_body_chain_follows_peripheral_target(self):
        """Боковой цветной круг тянет всю цепь: глаз → шея → поворот тела."""
        h, w = SHAPE[:2]
        for ang in (-0.55, 0.55):
            sign = 1.0 if ang > 0 else -1.0
            rt = Runtime(auto_load=False)
            cx = int((0.5 + 0.5 * np.tan(ang)) * w)
            fr = _circle_frame(cx, h // 2, (240, 50, 40), radius=26)
            law = {
                "t": 0.0, "fov_deg": 90.0, "gravity": 9.81, "g_lat": 0.0, "g_lon": 0.0,
                "yaw_rate": 0.0, "speed": 1.0, "neck": 0.0, "steer": 0.0, "throttle": 0.3,
                "baseline": 0.068, "eye_h": 1.36, "toe": 0.0,
            }
            for i in range(15):
                law["t"] = (i + 1) * DT
                rt.see(fr, fr, law, DT)
                pulls = rt.thin(law, False, DT)
                law["neck"] = float(np.clip(law["neck"] + pulls["neck"] * DT, -0.8, 0.8))
                rt.live(DT)
            self.assertGreater(sign * rt.gaze.eye[0], 0.3, f"глаз не повернулся к {ang}: {rt.gaze.eye}")
            self.assertGreater(sign * law["neck"], 0.2, f"шея не пошла за взглядом к {ang}: {law['neck']}")
            self.assertGreater(sign * pulls["steer"], 0.01, f"тело не пошло за шеей к {ang}: {pulls['steer']}")

    def test_03_novelty_switches_gaze_from_familiar_to_new_stimulus(self):
        """После фиксации привычного объекта появление нового яркого объекта
        в другой части поля переключает взгляд на новинку (тест новизны Фанца)."""
        h, w = SHAPE[:2]
        rt = Runtime(auto_load=False)
        law = {"fov_deg": 90.0}
        # Привычный небольшой фактурный красный объект слева (−10°), затем внезапно
        # справа (+14°) появляется новый яркий синий объект.
        f1 = _circle_frame(int(0.41 * w), h // 2, (235, 45, 45), radius=10)
        for _ in range(10):
            rt.see(f1, None, law, DT)
            rt.live(DT)
        eye_familiar = float(rt.gaze.eye[0])
        self.assertLess(eye_familiar, -0.05, f"глаз не навёлся на первый объект: {np.degrees(eye_familiar):.1f}°")

        # Справа (+12°..+18°) в поле зрения въезжает новый яркий синий круг
        peaks = []
        for i in range(10):
            cx_new = int((0.68 - 0.01 * min(i, 5)) * w)
            f2 = _circle_frame(cx_new, h // 2, (40, 85, 245), radius=24, base=f1)
            rt.see(f2, None, law, DT)
            rt.live(DT)
            peaks.append(float(rt.gaze.eye[0]))
        self.assertGreater(max(peaks), 0.05, f"взгляд не переключился на новинку справа: {np.degrees(peaks).round(1)}")

    def test_04_word_guides_gaze_to_named_object_after_sleep_and_swap(self):
        """«Где шар? / Где куб?»: после сна (0 живых THING!) услышанное слово
        направляет взгляд на нужный предмет даже при перестановке лево ↔ право."""
        h, w = SHAPE[:2]
        rt = Runtime(auto_load=False)
        law = {"fov_deg": 90.0}
        red_p = _grating_patch(orientation=0)
        blue_p = _grating_patch(orientation=1)

        def solo(patch):
            fr = np.full(SHAPE, 128, np.uint8)
            i0, j0 = h // 2 - 24, w // 2 - 24
            fr[i0:i0 + 48, j0:j0 + 48] = patch
            return fr

        def pair(swap: bool):
            fr = np.full(SHAPE, 128, np.uint8)
            i0, jl, jr = h // 2 - 24, w // 2 - 48 - 24, w // 2 + 48 - 24
            left_p, right_p = (blue_p, red_p) if swap else (red_p, blue_p)
            fr[i0:i0 + 48, jl:jl + 48] = left_p
            fr[i0:i0 + 48, jr:jr + 48] = right_p
            return fr

        # Обучение: ребёнок смотрит на предмет A (убираем старый кадр через `vision.interrupt()`),
        # слышит его имя «колокольчик» на всём протяжении слова, затем смотрит на B и слышит «барабан».
        w_a, w_b = "колокольчик.", "барабан."
        for patch in (red_p, blue_p):
            rt.vision.interrupt()
            fr = solo(patch)
            for _ in range(4):
                rt.see(fr, None, law, DT, defer_gaze=True)
                rt.live(DT)
            rt.live(1.0)
        for patch, word in ((red_p, w_a), (blue_p, w_b), (blue_p, w_b), (red_p, w_a)):
            rt.vision.interrupt()
            rt.substrate.belief_core.wake_at(rt._clock)
            fr = solo(patch)
            for _ in range(4):
                rt.see(fr, None, law, DT, defer_gaze=True)
                rt.live(DT)
            heard = rt.hear(word, source="parent")
            while rt._clock < heard["end"]:
                rt.see(fr, None, law, DT, defer_gaze=True)
                rt.live(DT)
            rt.live(1.0)

        rt.sleep()
        bc = rt.substrate.belief_core
        self.assertFalse(bool((bc.area[:bc._m] == THING).any()))

        for swap in (False, True):
            scene = pair(swap)
            looks = {}
            for word in (w_a, w_b):
                # Держим взгляд в центре (0, 0), прогревая стоячее поле сценой с обоими предметами,
                # затем звучит слово и отпускаем взгляд — первый же скачок должен пойти к названному.
                rt.vision.interrupt()
                rt.gaze.now((0.0, 0.0), True, 0.0)
                for _ in range(4):
                    rt.see(scene, None, law, DT, defer_gaze=True)
                    rt.live(DT)
                bc.wake_at(rt._clock)
                heard = rt.hear(word, source="parent")
                # Сравниваем первые взгляды в момент окончания слова родителя.
                # Своя параллельная реплика может длиться дольше сигнала.
                rt.hear_out(until=heard["end"])
                self.assertIsNotNone(bc.expectation(), f"слово {word} не зарядило ожидание")
                first_look = 0.0
                for _ in range(4):
                    rt.see(scene, None, law, DT)
                    rt.live(DT)
                    if rt.gaze.held is not None and abs(float(rt.gaze.held[0])) > 0.05:
                        first_look = float(rt.gaze.now((0.0, 0.0), False, DT)[0][0])
                        break
                looks[word] = first_look
            red_sign = 1.0 if swap else -1.0
            self.assertGreater(red_sign * looks[w_a], 0.05,
                               f"на {w_a} (swap={swap}) взгляд не пошёл к предмету A: {np.degrees(looks[w_a]):+.1f}°")
            self.assertGreater(-red_sign * looks[w_b], 0.05,
                               f"на {w_b} (swap={swap}) взгляд не пошёл к предмету B: {np.degrees(looks[w_b]):+.1f}°")

    def test_05_mirroring_passive_watch_excites_matching_motor_direction(self):
        """Подражание: после собственного опыта в MM пассивное наблюдение
        чужого сдвига вправо/влево (без награды и без записи в MM!) пробуждает
        через сопряжённое чтение MM собственную моторную тягу того же знака."""
        h, w = SHAPE[:2]
        rt = Runtime(auto_load=False)
        bc = rt.substrate.belief_core
        body = RoomBody(rt)
        rng = np.random.default_rng(5)
        pat = rng.integers(30, 230, (80, 80), np.uint8)

        def shifted(cx: int) -> np.ndarray:
            fr = np.full(SHAPE, 120, np.uint8)
            y0, x0 = h // 2 - 40, cx - 40
            fr[y0:y0 + 80, x0:x0 + 80, 0] = pat
            fr[y0:y0 + 80, x0:x0 + 80, 1] = pat // 2
            fr[y0:y0 + 80, x0:x0 + 80, 2] = 40
            return fr

        port = ["room.slide"]
        obs = {}
        for sign, dx in ((1.0, 6), (-1.0, -6)):
            rt.gaze.now((0.0, 0.0), True, 0.0)
            body.watch(shifted(w // 2), DT)
            body.watch(shifted(w // 2 + dx), DT)
            obs[sign] = bc.sensory_front().clone()
        for _ in range(36):
            for sign in (1.0, -1.0):
                m, pred = bc.motor_echo(port, [sign])
                bc.motor_return(m, obs[sign] - pred, DT)

        mm_before = bc.MM.clone()
        poles = bc._poles(port)
        pulls = {}
        commands = {}
        for label, dx in (("right", 6), ("left", -6)):
            bc.wake_at(rt._clock)
            rt.gaze.now((0.0, 0.0), True, 0.0)
            body.watch(shifted(w // 2), DT)
            body.watch(shifted(w // 2 + dx), DT)
            reply = bc._read_hop(bc._MM_tot, bc.sensory_front())
            pulls[label] = float((poles.conj() @ reply).real.item())
            # Read the real actuator law without moving the observer or
            # carrying this hypothetical command into the next measurement.
            commands[label] = copy(bc).motor_flow(port, DT)[0]

        self.assertTrue(bc.MM.equal(mm_before), "пассивный просмотр не должен менять MM")
        self.assertGreater(pulls["right"], 0.0, f"чужой жест вправо не дал положительную тягу: {pulls}")
        self.assertLess(pulls["left"], 0.0, f"чужой жест влево не дал отрицательную тягу: {pulls}")
        self.assertGreater(commands["right"], 0.0, commands)
        self.assertLess(commands["left"], 0.0, commands)

    def test_06_gaze_reverses_with_the_target_in_both_directions(self):
        """На каждом плече зеркального прохода взгляд точнее лучшей неподвижной фиксации."""
        h, w = SHAPE[:2]
        sweep = np.linspace(-.34, .34, 16)
        turn = len(sweep) - 1
        for direction in (-1, 1):
            with self.subTest(direction=direction):
                rt = Runtime(auto_load=False)
                target = direction * np.r_[sweep, sweep[-2::-1]]
                gaze = []
                # gaze.now исполняет тягу прошлого кадра. Последняя экспозиция
                # считывает ответ на конец прохода без подбора задержки по данным.
                for angle in np.r_[target, target[-1]]:
                    cx = round(w / 2 * (1 + np.tan(angle)))
                    frame = _circle_frame(cx, h // 2, (235, 40, 40))
                    rt.see(frame, None, {"fov_deg": 90.}, DT)
                    rt.live(DT)
                    gaze.append(rt.gaze.eye[0])
                eye = np.asarray(gaze[1:])
                for leg in (slice(0, turn + 1), slice(turn, None)):
                    x, g = target[leg], eye[leg]
                    # Минимум квадратичной ошибки для постоянного взгляда даёт
                    # среднее положение цели. Оцениваем весь проход и его конец.
                    rms = np.sqrt(np.mean((g - x) ** 2))
                    fixed = x.std()
                    detail = (f"цель {np.degrees(x[0]):+.1f}° → {np.degrees(x[-1]):+.1f}°, "
                              f"ошибка {np.degrees(rms):.2f}° против {np.degrees(fixed):.2f}° "
                              f"при фиксации, взгляд {np.degrees(g).round(1)}°")
                    self.assertLess(rms, fixed, detail)
                    self.assertGreater(g[-1] * x[-1], 0., detail)
                del rt
                gc.collect()

    def test_07_same_head_turn_opposite_target_motion_in_the_world(self):
        """Обе цели смещаются влево в камере, хотя в мире они расходятся."""
        from scripts.infant_probe import TARGETS, follow, pattern, render, score, sweep

        path = sweep()
        texture = pattern(42)
        eyes = {}
        for label, target in TARGETS.items():
            frames = (render((target - 1.) * angle, texture) for angle in path)
            eyes[label] = follow(frames, path, np.zeros_like(path))
            gc.collect()
        result = score(path, path, eyes)
        # A just-arrived frame cannot alter the already measured eye pose.
        self.assertAlmostEqual(result["first_eye_difference_deg"], 0.)
        # Any common eye drift, including perfect compensation of neck yaw,
        # cancels in the paired difference. No lag search or chosen frames.
        self.assertLess(result["contrast_error_deg"], result["no_tracking_error_deg"], result)
