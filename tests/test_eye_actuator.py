"""Eye muscles obey the physical interval and never read their own retinal input."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from house.runtime import EYE_PORTS, Runtime
from vision.eye import EYE_ORBIT_DEG, EYE_REST_DEG
from vision.look import EYE_TAU_S, Vision
from vision.optics import eye_cams, gaze_frac


class EyeActuatorTests(TestCase):
    def test_tiny_eye_motion_does_not_saturate_movement_band(self):
        v = Vision()
        image = np.random.default_rng(19).integers(0, 255, (96, 128, 3), dtype=np.uint8)
        signal = []
        for deg in (0., .001, 1.):
            v.see(image, image, gaze=(0., 0.))
            obs = v.see(image, image, gaze=(np.radians(deg), 0.))
            flow = obs["features"].reshape(3, -1)[-1]
            signal.append(np.linalg.norm(flow))
        self.assertEqual(signal[0], 0.)
        self.assertGreater(signal[1], 0.)
        self.assertLess(signal[1], .1 * signal[2])
        self.assertLess(signal[2], 1.)

    def test_previous_wave_drives_eye_and_its_copy_joins_body_before_learning(self):
        rt = Runtime(n=512, k=16, seed=19)
        c = rt.core
        image = np.zeros((96, 128, 3), dtype=np.uint8)
        rt.see(image)
        # One physical winding, observed through the same motor projection as the hand.
        c.motor_wave = c.motor_poles(EYE_PORTS)[0] * (c.winding_scale / c.n)
        effort = c.act(EYE_PORTS)
        hand = c.motor_copy_wave(["room.lift"], [.5])
        ref = Vision()
        speed = ref.move(effort, .1)
        expected = hand + c.motor_copy_wave(EYE_PORTS, effort)
        with patch.object(c, "step", wraps=c.step) as step:
            view = rt.see(image, dt=.1, motor_copy=hand, body_ports=["room.lift"])
        self.assertEqual(step.call_args.kwargs["windings"], ("room.lift", *EYE_PORTS))
        self.assertEqual(view["gaze"], ref.eye)
        self.assertGreater(view["gaze"][0], 0.)
        torch.testing.assert_close(step.call_args.kwargs["motor_copy"], expected)
        expected_z = (c.project(view["features"], tag="eye")
                      + c.project(np.r_[ref.proprioception, speed], tag="orbit"))
        torch.testing.assert_close(c.prev_z, expected_z)
        rt.sleep()
        self.assertEqual(rt.vision.eye, Vision().eye)

    def test_frame_partition_preserves_pose_and_mean_velocity(self):
        whole, split = Vision(), Vision()
        effort = (.8, -.4)
        speed = whole.move(effort, EYE_TAU_S)
        np.testing.assert_allclose(whole.proprioception, np.multiply(effort, 1 - 2 / np.e))
        mean = sum(f * split.move(effort, f * EYE_TAU_S) for f in (.1, .05, .33, .52))
        np.testing.assert_allclose(mean, speed, atol=1e-14)
        np.testing.assert_allclose(split.eye, whole.eye, atol=1e-14)
        # A brief reversal retains momentum from the preceding interval.
        for eye in (whole, split):
            self.assertGreater(eye.move((-.8, .4), .001)[0], 0.)
        np.testing.assert_allclose(split.eye, whole.eye, atol=1e-14)

    def test_passive_return_and_orbit_stops(self):
        eye = Vision()
        for u in ((1., -1.), (-1., 1.)):
            eye.move(u, 1.)
            np.testing.assert_allclose(np.degrees(eye.eye), np.multiply(EYE_ORBIT_DEG, u))
            np.testing.assert_allclose(eye.proprioception, u)
            np.testing.assert_allclose(eye.move(u, .1), 0., atol=1e-14)
        eye.move((0., 0.), 1.)
        np.testing.assert_allclose(np.degrees(eye.eye), [0., -EYE_REST_DEG], atol=1e-12)

    def test_interrupt_clears_inertia_and_invalid_input_cannot_move_eye(self):
        eye = Vision()
        eye.move((1., .25), EYE_TAU_S)
        eye.interrupt()
        for command, dt in (((0., 0.), -.1), ((0., np.nan), .1), ((0., 1.1), .1), ((.1,), .1)):
            with self.assertRaises(ValueError):
                eye.move(command, dt)
        np.testing.assert_array_equal(eye.move((1., 1.), 0.), 0.)
        np.testing.assert_array_equal(eye.move((0., 0.), .1), 0.)
        np.testing.assert_array_equal(eye.proprioception, 0.)

    def test_exposure_reports_actual_gaze_without_steering_toward_light(self):
        eye = Vision()
        image = np.zeros((96, 128, 3), dtype=np.uint8)
        image[10:40, 85:110, 0] = 255
        rest = eye.eye
        view = eye.see(image)
        self.assertTrue(np.any(view["features"]))
        self.assertEqual(eye.eye, rest)
        eye.move((.2, .2), .05)
        moved = eye.eye
        u, v = gaze_frac(moved, image.shape, 90., eye_cams()[0])
        self.assertGreater(u, .5)
        self.assertLess(v, .5)
        view = eye.see(np.fliplr(image))
        self.assertEqual(view["gaze"], moved)
        self.assertEqual(view["sight"].gaze, moved)
        self.assertEqual(eye.eye, moved)

    def test_innate_saccade_reflex_points_toward_peripheral_stimulus_without_moving_see(self):
        rt = Runtime(n=512, k=16, seed=19)
        flat = np.full((96, 128, 3), 80, dtype=np.uint8)
        rt.see(flat, explore=True)
        np.testing.assert_allclose(rt.vision.reflex_effort(), 0., atol=1e-6)
        # Яркий красный квадрат справа -> рефлекс направлен вправо (+x), слева -> влево (-x)
        right = flat.copy()
        right[36:60, 96:120] = (240, 20, 20)
        rt.see(right, explore=True)
        self.assertGreater(float(rt.vision.reflex_effort()[0]), 0.1)
        rt.see(right, explore=True)
        self.assertGreater(rt.vision.eye[0], np.radians(5.0))
        rt.vision.interrupt()
        left = flat.copy()
        left[36:60, 8:32] = (20, 20, 240)
        rt.see(left, explore=True)
        self.assertLess(float(rt.vision.reflex_effort()[0]), -0.1)
