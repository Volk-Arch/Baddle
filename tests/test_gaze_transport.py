"""Перенос неподвижных лучей камеры при повороте основания и наклонённой шеи."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from house.laws import MOMENT_S
from house.runtime import Runtime
from house.substrate import Substrate
from memory.field import BeliefCore, TAU_S
from memory.hippocampus import Hippocampus
from vision.colliculus import Gaze, IOR_TAU_S
from vision.eye import cell_dirs, cell_of, default_eye, parvo_eye
from vision.look import Vision
from vision.standing_field import InnerEye, _carried
from world.room import RoomBody
from world.room_link import DT, PORTS, SENSES, SHAPE, SUBSTEPS, DriveHistory, Observation


def pose(yaw, pitch):
    """Конвенция камеры мира: вперёд −Z, основание и шея вокруг Y, наклон вокруг локальной X."""
    c, s = np.cos(-yaw), np.sin(-yaw)
    pan = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
    c, s = np.cos(pitch), np.sin(pitch)
    tilt = np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])
    return pan @ tilt


def stationary(rays, before, after):
    xy = np.tan(np.atleast_2d(rays))
    xyz = np.column_stack((xy, -np.ones(len(xy))))
    moved = xyz @ before.T @ after
    return np.arctan2(moved[:, :2], -moved[:, 2:])


class GazeTransportTests(TestCase):
    def test_textured_panorama_stays_under_the_fovea_within_one_pixel(self):
        # Узор задаётся только направлением луча. Нет глубины, параллакса или меток объекта.
        h, w = SHAPE[:2]
        f = w / 2  # горизонтальные 90°
        row, col = np.indices((h, w))
        rays = np.stack([(col + .5 - w/2) / f, (h/2 - row - .5) / f, -np.ones_like(row)], axis=2)
        rays /= np.linalg.norm(rays, axis=2, keepdims=True)
        before, after = pose(0., -.59), pose(.16, -.48)

        def render(camera):
            x, y, _ = (rays @ camera.T @ before).transpose(2, 0, 1)
            pattern = np.sin(37*x + 61*y) + np.sin(26*y - 75*x) + np.cos(69*x + 17*y)
            return np.repeat((128 + 40*pattern).astype(np.uint8)[..., None], 3, axis=2)

        gaze, vision = Gaze(), Vision()
        initial = gaze.eye = gaze.held = (0., -.035)
        expected = stationary(initial, before, after)[0]
        first = render(before)
        for frame, turn, pitch in [(first, (0., 0.), -.59)] * 3 + [(render(after), (.16, .11), -.48)]:
            at, delta, jumped = gaze.now(turn, False, DT, pitch=pitch)
            m = vision.see(frame, None, at, delta, jumped, dict(turn=turn, step_s=DT),
                           dict(fov_deg=90., neck_pitch=pitch), lambda *_: (None, None))
        field = m["field"]
        for shift in (field.shift_at([initial])[0], field.held_shift(initial)):
            error = f * (np.tan(initial + shift) - np.tan(expected))
            self.assertLess(np.linalg.norm(error), 1.)

    def test_forward_rays_and_retinal_gather_are_inverses(self):
        rays = np.array([[.3, .15], [-.2, -.16], [.05, .22]])
        for yaw, initial, final in ((.25, -.59, -.48), (-.2, .31, .31), (0., -.24, -.42)):
            moved = stationary(rays, pose(0., initial), pose(yaw, final))
            field = InnerEye()
            field._rot, field._pitch = (-yaw, initial - final), final
            np.testing.assert_allclose(rays + field.shift_at(rays), moved, atol=1e-13)
            np.testing.assert_allclose(field.source_at(moved), rays, atol=1e-13)

            # Фовея удерживает первый луч. Вся сетчатка собирает прежние клетки в её системе отсчёта.
            eye = torch.as_tensor(moved[0] - rays[0])
            d = torch.as_tensor(field._rot, dtype=eye.dtype) - eye
            ox, oy = _carried(*torch.as_tensor(moved.T), d, eye, torch.tensor(final, dtype=eye.dtype))
            gather = moved - moved[0] + np.column_stack((ox, oy))
            np.testing.assert_allclose(gather, rays - rays[0], atol=1e-13)

    def test_inhibition_follows_the_same_oblique_ray(self):
        before, after = pose(0., -.59), pose(.25, -.48)
        field = InnerEye()
        field._rot, field._pitch = (-.25, -.11), -.48
        field._mu0 = np.zeros((len(field.ecc), len(field.alpha)))
        gaze = Gaze()
        gaze._ior_at = (0., 0.)
        eye = parvo_eye()
        x, y = cell_dirs(eye.ecc_of(), eye.alpha)
        target = cell_of(eye, .15, .1)[:2]
        old = stationary((x[target], y[target]), after, before)[0]
        gaze.ior = np.zeros_like(x)
        gaze.ior[cell_of(eye, *old)[:2]] = 1.
        gaze._inhibition(field, SimpleNamespace(gaze=(0., 0.)), DT)
        self.assertAlmostEqual(gaze.ior[target], np.exp(-DT / IOR_TAU_S))

    def test_missing_light_discharge_precedes_the_next_exposure(self):
        eye = default_eye()
        light = np.ones((eye.rings, eye.spokes))
        sight = SimpleNamespace(gaze=(0., 0.), seen=light > 0., ecc=eye.ecc_of(), alpha=eye.alpha)
        gap = 2 * DT
        field = SimpleNamespace(unexplained=light * 0., source_at=lambda xy: xy)
        gaze = Gaze()
        gaze._inhibition(field, sight, gap + DT, exposure_s=DT)
        self.assertAlmostEqual(gaze.ior[0, 0], -.5 * np.expm1(-2 * DT / IOR_TAU_S))

        def charge(initial, times):
            g = Gaze()
            g.u = np.full_like(light, initial)
            with patch.object(g, "_inhibition", return_value=light * 0.), \
                    patch("vision.colliculus.saccade_field", return_value=(light, light * 0.)):
                for elapsed, exposed in times:
                    m = dict(sight=sight, field=field, exposure_s=exposed)
                    own = dict(step_s=elapsed, neck=None, ahead=0.)
                    g.next(m, None, None, None, None, None, None, own, elapsed)
            return g.u

        # Без надпороговых клеток нет взаимного торможения. Тот же свет
        # за две половины даёт ровно тот же заряд при том же начальном поле.
        start = -.25
        rested = -1 + (start + 1) * np.exp(-gap / MOMENT_S)
        full = charge(start, [(gap + DT, DT)])
        halves = charge(rested, [(DT / 2, DT / 2)] * 2)
        np.testing.assert_allclose(full, halves, atol=1e-12)

    def test_standing_field_absorbs_one_image_but_motion_fades_throughout_gap(self):
        frame = np.random.default_rng(14).integers(0, 256, (96, 128, 3), dtype=np.uint8)

        def expose(interval):
            v = Vision()
            for step in (DT, interval):
                m = v.see(frame, None, (0., 0.), (0., 0.), False,
                          dict(turn=(0., 0.), step_s=step), dict(fov_deg=90., exposure_s=DT))
                if m["saccade"]:
                    m["field"].alive.fill_(1.)
            self.assertEqual(m["exposure_s"], DT)
            field = m["field"]
            self.assertAlmostEqual(float(np.median(field.moving_trace())), np.exp(-interval / TAU_S), places=5)
            return field.tex

        normal = expose(DT)
        self.assertGreater(float(normal.norm()), 0.)
        torch.testing.assert_close(expose(3 * DT), normal)

    def test_each_exposure_transports_fixation_once_and_reaches_the_motors(self):
        bc = BeliefCore(512, k_bonds=16)
        with patch.object(Substrate, "fresh", return_value=Substrate(Hippocampus(), bc)):
            rt = Runtime(auto_load=False)
        learner = RoomBody(rt)
        frame = np.full(SHAPE, 128, np.uint8)

        def packet(pan, tilt):
            skin = np.zeros((SUBSTEPS, len(SENSES)))
            skin[:, SENSES.index("pan")] = pan / 1.4
            skin[:, SENSES.index("tilt")] = tilt / 1.32
            history = DriveHistory(np.zeros((SUBSTEPS, len(PORTS))), skin, SUBSTEPS)
            learner.respond(Observation(frame, frame, {}, np.zeros(2205, np.float32)), history)

        packet(0., -.59)
        initial = rt.gaze.held = rt.gaze.eye
        previous = initial
        field = rt.vision._inner
        with patch.object(bc, "motor_flow", wraps=bc.motor_flow) as motor, \
                patch.object(bc, "retina", wraps=bc.retina) as retina, \
                patch.object(type(field), "step", autospec=True, side_effect=type(field).step) as step, \
                patch.object(rt.gaze, "next", wraps=rt.gaze.next) as attention:
            for i, (pan, tilt) in enumerate(((.06, -.55), (.12, -.48)), start=1):
                packet(pan, tilt)
                expected = stationary(initial, pose(0., -.59), pose(pan, tilt))[0]
                np.testing.assert_allclose(rt.gaze.eye, expected, atol=1e-12)
                np.testing.assert_allclose(rt.gaze.held, expected, atol=1e-12)
                np.testing.assert_allclose(field.source_at([expected])[0], previous, atol=1e-12)
                previous = expected
                self.assertEqual(step.call_count, i)
                self.assertEqual(retina.call_count, 2 * i)  # движение и контраст
                self.assertEqual(attention.call_count, i)
                self.assertEqual(motor.call_count, i)
                self.assertAlmostEqual(attention.call_args.args[-1], DT)
                self.assertAlmostEqual(rt._frame_dt, DT)
                self.assertAlmostEqual(rt._clock, (i + 1) * DT)

    def test_delayed_packet_keeps_fixation_and_separates_time_from_exposure(self):
        bc = BeliefCore(512, k_bonds=16)
        with patch.object(Substrate, "fresh", return_value=Substrate(Hippocampus(), bc)):
            rt = Runtime(auto_load=False)
        learner = RoomBody(rt)
        frame = np.full(SHAPE, 128, np.uint8)

        def packet(windows, spin, pan, tilt):
            n = windows * SUBSTEPS
            body = np.zeros((n, len(SENSES)))
            body[:, SENSES.index("spin")] = spin / 1.6
            body[:, SENSES.index("pan")] = pan / 1.4
            body[:, SENSES.index("tilt")] = tilt / 1.32
            history = DriveHistory(np.zeros((n, len(PORTS))), body, n - SUBSTEPS)
            obs = Observation(frame, frame, {}, np.zeros(2205 * windows, np.float32))
            learner.respond(obs, history)

        packet(1, 0., 0., -.59)
        initial = rt.gaze.held = rt.gaze.eye
        expected = stationary(initial, pose(0., -.59), pose(.8 * 2 * DT + .08, -.48))[0]
        with patch.object(rt.gaze, "now", wraps=rt.gaze.now) as move:
            packet(2, .8, .08, -.48)
        self.assertEqual(move.call_count, 1)
        self.assertAlmostEqual(move.call_args.args[2], 2 * DT)
        self.assertAlmostEqual(rt._frame_dt, DT)
        np.testing.assert_allclose(rt.gaze.eye, expected, atol=1e-12)
        self.assertAlmostEqual(rt.gaze.jump, 0.)
        field = rt.vision._inner
        self.assertAlmostEqual(field.magno, 1.)
        np.testing.assert_allclose(field.source_at([expected])[0], initial, atol=1e-12)
        forward = stationary((0., 0.), pose(0., 0.), pose(.08, -.48))[0]
        np.testing.assert_allclose(field.foe + expected, forward, atol=1e-12)
        # Равномерное освещение не может сообщить направление скольжения.
        np.testing.assert_allclose(rt.gaze.held, expected, atol=1e-12)
        packet(1, 0., .08, -.48)
        np.testing.assert_allclose(rt.gaze.eye, expected, atol=1e-12)
