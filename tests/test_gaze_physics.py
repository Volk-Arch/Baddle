"""The eye follows a held direction on the physical clock of the source."""
import math
from unittest import TestCase
from unittest.mock import MagicMock, patch

import numpy as np

from house.moment import eye_moment
from vision.colliculus import EYE_TAU_S, Gaze
from vision.eye import EYE_ORBIT_DEG, EYE_REST_DEG, default_eye


STILL = (0., 0.)
REST = (0., -math.radians(EYE_REST_DEG))
LIMIT = math.radians(EYE_ORBIT_DEG)


class GazePhysicsTests(TestCase):
    def setUp(self):
        self.gaze = Gaze()
        self.assertEqual(self.gaze.now(STILL, False, 0.), (REST, STILL, True))

    def test_critical_step_and_time_partition(self):
        full, split = self.gaze, Gaze()
        split.now(STILL, False, 0.)
        full.held = split.held = (.55, -.3)
        shift = np.subtract(full.held, REST)
        pos, delta, _ = full.now(STILL, False, EYE_TAU_S)
        np.testing.assert_allclose(delta, shift * (1 - 2 / math.e), atol=1e-14)
        np.testing.assert_allclose(full.velocity, shift / (math.e * EYE_TAU_S), atol=1e-14)
        for fraction in (.1, .05, .33, .52):
            split.now(STILL, False, fraction * EYE_TAU_S)
        np.testing.assert_allclose(split.eye, pos, atol=1e-14)
        np.testing.assert_allclose(split.velocity, full.velocity, atol=1e-14)

    def test_reversal_preserves_momentum_and_release_keeps_only_drag(self):
        g = self.gaze
        g.held = (.5, REST[1])
        g.now(STILL, False, EYE_TAU_S)
        v = g.velocity.copy()
        g.held = (-.5, REST[1])
        self.assertEqual(g.now(STILL, False, 0.)[1], STILL)
        np.testing.assert_array_equal(g.velocity, v)
        self.assertGreater(g.now(STILL, False, .001)[1][0], 0.)
        self.assertLess(g.now(STILL, False, EYE_TAU_S)[1][0], 0.)
        g.held = None
        speed = g.velocity.copy()
        _, delta, _ = g.now(STILL, False, EYE_TAU_S)
        np.testing.assert_allclose(delta, speed * EYE_TAU_S * (1 - math.exp(-2)) / 2)
        np.testing.assert_allclose(g.velocity, speed * math.exp(-2))

    def test_saccade_reports_actual_transfer_instead_of_target_distance(self):
        g = self.gaze
        g.held = (.6, REST[1])
        angles = []
        for dt in (.1 * EYE_TAU_S, EYE_TAU_S, 20 * EYE_TAU_S, EYE_TAU_S):
            pos, delta, jumped = g.now(STILL, False, dt)
            angles.append(pos[0])
            self.assertAlmostEqual(g.jump, math.hypot(*delta))
            self.assertEqual(jumped, math.hypot(*delta) > default_eye().thf)
        self.assertLess(angles[0], default_eye().thf)
        self.assertGreater(angles[1] - angles[0], default_eye().thf)
        self.assertTrue(all(a <= b <= .6 for a, b in zip(angles, angles[1:])))

    def test_counter_rotation_moves_the_eye_without_a_saccade(self):
        g = self.gaze
        g.held = g.eye
        turn = (.22, -.12)
        pos, delta, jumped = g.now(turn, False, EYE_TAU_S)
        np.testing.assert_allclose(pos, np.subtract(REST, turn))
        np.testing.assert_allclose(delta, np.negative(turn))
        np.testing.assert_allclose(g.velocity, STILL, atol=1e-14)
        self.assertFalse(jumped)

    def test_turn_during_transfer_preserves_motion_relative_to_scene(self):
        held, moving = self.gaze, Gaze()
        moving.now(STILL, False, 0.)
        held.held = moving.held = (.35, .12)
        for eye in (held, moving):
            eye.now(STILL, False, EYE_TAU_S)
        turn = (.1, -.2)
        pos, _, saccade = held.now(STILL, False, EYE_TAU_S)
        turned, _, during = moving.now(turn, False, EYE_TAU_S)
        np.testing.assert_allclose(np.add(turned, turn), pos)
        np.testing.assert_allclose(moving.velocity, held.velocity)
        self.assertAlmostEqual(moving.jump, held.jump)
        self.assertEqual(during, saccade)

    def test_bad_interval_does_not_change_eye_state(self):
        g = self.gaze
        g.held = (.3, .12)
        for dt in (-.1, float('inf'), float('nan')):
            with self.assertRaises(ValueError):
                g.now((.1, .2), True, dt)
            self.assertEqual(g.eye, REST)
            self.assertEqual(g.held, (.3, .12))

    def test_orbit_holds_an_unreachable_target_for_the_head(self):
        g = self.gaze
        g.held = (2 * LIMIT, REST[1])
        g.now(STILL, False, 100 * EYE_TAU_S)
        self.assertEqual(g.eye[0], LIMIT)
        self.assertEqual(g.velocity[0], 0.)
        self.assertEqual(g.held[0], 2 * LIMIT)
        self.assertEqual(g.now((LIMIT / 2, 0.), False, .1)[0][0], LIMIT)
        pos, _, jumped = g.now((LIMIT, 0.), False, .1)
        self.assertAlmostEqual(pos[0], LIMIT / 2)
        self.assertFalse(jumped)

    def test_flip_resets_inertia_and_untimed_calls_keep_the_equilibrium_api(self):
        g = self.gaze
        g.held = (.4, .1)
        g.now(STILL, False, EYE_TAU_S)
        self.assertGreater(np.linalg.norm(g.velocity), 0.)
        pos, _, jumped = g.now(STILL, True, .01)
        self.assertEqual(pos, REST)
        self.assertTrue(jumped)
        self.assertIsNone(g.held)
        np.testing.assert_array_equal(g.velocity, STILL)
        self.assertEqual(g.now(STILL, False, 1.), (REST, STILL, False))
        g.held = (.35, .2)
        self.assertEqual(g.now(STILL, False)[0], g.held)

    def test_eye_moment_passes_the_source_interval_to_the_eye(self):
        rt = MagicMock()
        rt.substrate.belief_core.optical_return.return_value = (None, None)
        rt.gaze = self.gaze
        rt.gaze.held = (.35, REST[1])
        rt.head.feel.return_value = dict(turn=STILL, flip=False, when=1., step_s=.3)
        with patch.object(rt.gaze, 'next'), patch('house.moment.memory'):
            eye_moment(rt, None, None, {}, EYE_TAU_S)
        gaze, delta, jumped = rt.vision.see.call_args.args[2:5]
        self.assertAlmostEqual(gaze[0], .35 * (1 - 2 / math.e))
        self.assertAlmostEqual(delta[0], gaze[0])
        self.assertTrue(jumped)
