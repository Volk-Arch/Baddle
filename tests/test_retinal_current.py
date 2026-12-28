"""Light to retinal phase current to actual contact sites and motor feedback."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from house.runtime import Runtime
from house.substrate import Substrate
from memory.field import BeliefCore, GRAIN_S
from memory.hippocampus import Hippocampus
from scripts.vision_probe import cosine, expose, image, measure
from vision.eye import default_eye
from vision.look import Vision, retinal_current


class OpticalInputTests(TestCase):
    def setUp(self):
        self.bc = BeliefCore(512, k_bonds=16)

    def runtime(self):
        with patch.object(Substrate, "fresh", return_value=Substrate(Hippocampus(), self.bc)):
            return Runtime(auto_load=False)

    def test_uniform_light_leaves_no_texture_disparity_or_motion(self):
        v = Vision()
        for value in (0, 110, 221):
            flat = np.full_like(image(), value)
            m = expose(v, flat, right=flat)
            s = m["sight"]
            self.assertFalse(s.z.any())
            self.assertFalse(s.fine.z.any())
            self.assertFalse(np.isfinite(s._disp).any())
            self.assertEqual(s.verge, 0.)
            if m["current"] is not None:
                self.assertFalse(m["current"].any())

    def test_either_eye_can_supply_colour_without_an_edge(self):
        grey = image()
        red = grey.copy()
        red[:] = [170, 80, 80]
        hues = []
        for a, b in [(grey, red), (red, grey)]:
            s = expose(Vision(), a, right=b)["sight"]
            self.assertFalse(s.z.any())
            self.assertGreater(float(s.fine.hue.abs().max()), 0.)
            hues.append(s.fine.hue.clone())
        torch.testing.assert_close(*hues)

    def test_no_pair_across_a_jump_sleep_or_change_of_camera(self):
        rt = self.runtime()
        a, b = image((-96, 0)), image((-90, 0))
        self.assertIsNone(expose(rt.vision, a)["current"])
        self.assertIsNone(expose(rt.vision, b, jump=True)["current"])
        self.assertIsNone(expose(rt.vision, a, right=a)["current"])
        self.assertGreater(np.linalg.norm(expose(rt.vision, b, right=b)["current"]), 0.)
        rt.sleep(60.)
        self.assertIsNone(expose(rt.vision, a, right=a)["current"])

    def test_a_camera_gap_breaks_the_motion_pair_but_not_the_new_image(self):
        v = Vision()
        def frame(x, elapsed):
            own = dict(turn=(0., 0.), ahead=0., neck=None, step_s=elapsed)
            return v.see(image((x, 0)), None, (0., 0.), (0., 0.), False, own,
                         dict(fov_deg=90., toe=0., exposure_s=.1))
        frame(-96, .1)
        self.assertIsNotNone(frame(-92, .1)["current"])
        gap = frame(-84, .2)
        self.assertIsNone(gap["current"])
        self.assertIsNone(gap["current_change"])
        self.assertTrue(gap["contrast"].any())
        next_frame = frame(-80, .1)
        self.assertTrue(next_frame["current"].any())
        self.assertIsNone(next_frame["current_change"])
        stop = frame(-80, .1)
        np.testing.assert_allclose(stop["current_change"], -next_frame["current"], atol=1.e-7)

    def test_missing_motion_is_distinct_from_measured_stop_and_keeps_other_inputs(self):
        bc = self.bc
        motion = np.array([.2j, -.3, .1j])
        colour = np.array([.1, -.2j])
        skin, _ = bc._motor_port("joint")
        zero = torch.zeros_like(skin)
        for delayed in (False, True):
            for delta in (None, -motion):
                bc.wake_at(0.)
                bc.retina(motion, 0., GRAIN_S)
                bc.live_to(GRAIN_S)
                old = bc.optical_modes()
                if delayed:
                    bc._turn([(skin, .5)], .5)
                bc.expect_motion(zero, previous_light=old if delayed else None)
                bc.retina(colour, GRAIN_S, 2*GRAIN_S, spatial=True)
                bc.live_to(2*GRAIN_S)
                expected = bc.sensory_front().clone()
                if delta is not None:
                    expected -= old[0]
                sample = bc.settle_motion(None, GRAIN_S, optical_change=(delta, colour))
                torch.testing.assert_close(sample.optical, expected)
                if delayed:
                    expected -= .5 * bc._lat.hop(skin)
                torch.testing.assert_close(sample.observed, expected)

    def test_interference_preserves_local_envelope_after_projection(self):
        bc = self.bc
        x = np.array([1., -.1, .35j, -.6j])
        bc.retina(x, 0., GRAIN_S)
        bc.live_to(GRAIN_S)
        field = bc._lat.gather(bc._front[1])
        signal = bc.sensory_front()
        torch.testing.assert_close(signal / signal.norm(), field / field.norm())
        self.assertAlmostEqual(float(signal.norm()) * bc.x_min, np.linalg.norm(x), places=5)

    def test_one_frame_stereo_motion_reaches_the_field_before_the_return(self):
        v = Vision()
        a, b = image((0, 0)), image((7, 0))
        first = expose(v, a, right=a)
        self.assertIsNone(first["current"])
        self.assertFalse(first["field"].tex.any())  # no earlier exposure for motion
        out = expose(v, b, right=b)
        self.assertTrue(out["paired"])
        self.assertTrue(out["field"].tex.any())
        self.assertTrue(out["view"].any())
        self.assertGreater(np.linalg.norm(out["contrast_change"]), 0.)
        self.assertGreater(np.linalg.norm(out["current"]), 0.)
        # Identical endpoints would carry no motion if the middle frame were lost.
        back = expose(v, a, right=a)
        self.assertAlmostEqual(cosine(out["current"], back["current"]), -1., places=5)
        self.assertAlmostEqual(cosine(out["contrast_change"], back["contrast_change"]), -1., places=5)
        np.testing.assert_allclose(back["current_change"], back["current"] - out["current"])
        v.interrupt()
        self.assertIsNone(expose(v, b, right=b)["current"])

    def test_eye_reset_between_exposures_is_a_boundary(self):
        rt = self.runtime()
        with patch.object(rt.gaze, "next"):
            rt.see(image((-96, 0)), None, dict(fov_deg=90.), .1)
            rt.live(.1)
            self.bc.wake_at(rt._clock)
            rt.see(image((-90, 0)), None, dict(fov_deg=90.), .1)
            self.assertGreater(np.linalg.norm(rt.vision._current), 0.)
            rt.live(.1)
            rt.gaze.now((0., 0.), True, 0.)
            rt.see(image((90, 0)), None, dict(fov_deg=90.), .1)
            self.assertIsNone(rt.vision._current)
            rt.live(.1)
            rt.see(image((96, 0)), None, dict(fov_deg=90.), .1)
            self.assertGreater(np.linalg.norm(rt.vision._current), 0.)

    def test_camera_without_body_or_timestamp_accumulates_texture_on_exposure_time(self):
        rt = self.runtime()
        frame, law = image((0, 0)), dict(fov_deg=90.)
        with patch.object(rt.gaze, "next"):
            for dt in (.04, .09):
                rt.see(frame, None, law, dt)
                rt.live(dt)
        self.assertNotIn("t", law)
        self.assertAlmostEqual(rt.head._when_prev, .13)
        self.assertTrue(rt.vision._inner.tex.any())
        self.assertEqual(rt.body.t_sum, 0.)

    def test_v1_reads_the_calibrated_left_ray_and_correct_plane_order(self):
        from house.moment import memory
        rt = self.runtime()
        frame = image((0, 0))
        frame[..., 0] = 200
        m = expose(rt.vision, frame, right=frame)
        m["sight"].verge = .04
        m["at"] = (.08, .12)
        bgra = np.concatenate((frame[..., ::-1], np.full_like(frame[..., :1], 255)), axis=2)
        with patch.object(rt.imagery, "imprint") as write:
            memory(rt, m, bgra, dict(fov_deg=90., planes="BGRA"))
        fovea = next(c for c in write.call_args_list if "cx_norm" in c.kwargs)
        self.assertAlmostEqual(fovea.kwargs["cx_norm"], .5 + .5*np.tan(.10))
        self.assertAlmostEqual(fovea.kwargs["cy_norm"], .5 - 192/216*np.tan(.12))
        np.testing.assert_array_equal(fovea.args[2], frame)

    def test_only_common_aperture_can_carry_signed_quadrature(self):
        s = expose(Vision(), image((-96, 0)))["sight"]
        other = SimpleNamespace(z=1j*s.z, seen=~s.seen)
        self.assertFalse(retinal_current(s, other).any())
        other.seen = s.seen
        x = retinal_current(s, other)
        self.assertGreater(np.linalg.norm(x), 0.)
        np.testing.assert_array_equal(retinal_current(other, s), -x)
        self.assertFalse(retinal_current(s, s).any())

    def test_strength_phase_and_position_survive_both_contact_and_hop(self):
        bc = self.bc
        shape = (default_eye().rings, default_eye().spokes)
        def read(scale, cell):
            bc.wake_at(0)
            field = np.zeros(shape, np.complex64)
            field[cell] = scale
            bc.retina(field, 0, GRAIN_S)
            bc.live_to(GRAIN_S)
            self.assertFalse(bc._light)
            self.assertEqual(bc._m, 0)
            return bc.H[bc.medium.sites[0]].clone(), bc.sensory_front().clone()
        base = read(1., (6, 2))
        for a in (.001, -.7, 1j, 0.):
            for full, changed in zip(base, read(a, (6, 2))):
                torch.testing.assert_close(changed, full*a, atol=2e-5, rtol=2e-5)
        other = read(1., (6, 15))
        self.assertLess(abs(float(torch.vdot(base[1], other[1]).real)) / bc.n, .2)

    def test_exposure_tail_orders_two_directions_and_reaches_mm(self):
        bc = self.bc
        x = np.array([0., .5j, 0.])
        bc.retina(x, 0., 1.5 * GRAIN_S)
        bc.live_to(GRAIN_S)
        self.assertEqual(set(bc._light_hops), {bc._light[0][0]})
        initial = bc.sensory_front()
        bc.retina(1j*x, 1.5*GRAIN_S, 3*GRAIN_S)
        bc.live_to(2 * GRAIN_S)
        self.assertEqual(set(bc._light_hops), {bc._light[0][0]})
        middle = bc.sensory_front()
        torch.testing.assert_close(middle, (.5 + .5j)*initial)
        motor, p = bc.motor_echo(["arbitrary"], [1.])
        bc.expect_motion(p)
        bc.live_to(3 * GRAIN_S)
        self.assertFalse(bc._light_hops)
        observed = bc.settle_motion(motor, GRAIN_S)
        torch.testing.assert_close(observed.observed, 1j*initial - middle)
        self.assertGreater(float(bc.ME.norm()), 0.)
        self.assertGreater(float(bc.MM.norm()), 0.)
        bc.live_to(4 * GRAIN_S)
        self.assertFalse(bc.sensory_front().any())
        bc.retina(x, 4*GRAIN_S, 6*GRAIN_S)
        bc.wake_at(4*GRAIN_S)
        bc.live_to(5*GRAIN_S)
        self.assertFalse(bc.sensory_front().any())

    def test_same_last_image_different_approach_with_blank_fovea(self):
        rt = self.runtime()
        waves = {}
        for x, dx, dy in [(-96, 6, 0), (-96, -6, 0), (96, 6, 0), (96, 0, 6), (96, 0, -6)]:
            row = measure(rt, image((x-dx, -dy)), image((x, 0)))
            self.assertFalse(row["clamped"].any())
            self.assertTrue(row["stationary"].any())
            np.testing.assert_allclose(row["both"], row["open"] + row["stationary"], atol=1.e-5)
            self.assertGreater(row["x"]*x, 0.)
            self.assertGreater((np.exp(1j*np.deg2rad(row["angle"]))*(dx-1j*dy)).real, 5.)
            self.assertAlmostEqual(row["rms"], float(np.linalg.norm(row["open"]))*self.bc.x_min, places=5)
            waves[x, dx, dy] = row["open"]
        self.assertLess(cosine(waves[-96, 6, 0], waves[-96, -6, 0]), -.35)
        self.assertLess(abs(cosine(waves[-96, 6, 0], waves[96, 6, 0])), .25)
        self.assertLess(cosine(waves[96, 0, 6], waves[96, 0, -6]), -.35)

    def test_opposite_motions_survive_stereo_and_reverse_together(self):
        rt = self.runtime()
        a, b = image((-96, 0), (96, 0)), image((-90, 0), (90, 0))
        forward = measure(rt, a, b, stereo=True)
        reverse = measure(rt, b, a, stereo=True)
        self.assertGreater(forward["rms"], .1)
        self.assertAlmostEqual(cosine(forward["open"], reverse["open"]), -1., places=5)

    def test_fast_central_shifts_keep_horizontal_sign_without_phase_wrap(self):
        v = Vision()
        for shift in (2, 6, 10):
            positive = 0
            for seed in range(8):
                a = expose(v, image((0, 0), seed=seed))["sight"]
                b = expose(v, image((shift, 0), seed=seed))["sight"]
                positive += int(retinal_current(a, b).real.sum() > 0)
            self.assertEqual(positive, 8, f"алиасинг знака в центре при сдвиге {shift} пкс: {positive}/8")
