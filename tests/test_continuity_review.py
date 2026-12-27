"""Observer geometry is independent of the motor and of scene identities."""
from unittest import TestCase

import numpy as np

from scripts.continuity_review import closest, retinal_angles, shifted_gaze


class ClosestApproachTests(TestCase):
    def test_only_the_wrist_is_frozen_even_after_a_turn(self):
        def sample(n, reach, distance, visible):
            body = dict(left_slide=0., left_lift=0., left_reach=reach)
            state = dict(pose=[1., 0., 0.], yaw=np.pi/2, ball=[0., 0., 0.], body=body)
            gaps = dict(left=distance, right=2.)
            obs = dict(pinch_by_hand_m=gaps, pinch_m=distance, ball_in_view=visible, ball_fovea=False)
            return (dict(frame=n, seconds=.5*n, position=state["ball"], observation=obs),
                    dict(telemetry=state, views=[str(n), 'eye']))

        rows, frames = zip(sample(1, 0., 1.825, True), sample(2, .5, .23, False))
        frames[0]["telemetry"]["pose"] = [2., 0., 0.]
        result = closest(rows, frames)
        self.assertEqual((result["n"], result["outside"], result["hand"]), (2, "2", "left"))
        self.assertAlmostEqual(result["frozen"], .825)
        self.assertAlmostEqual(result["unseen"], .5)
        frames[1]["telemetry"]["yaw"] = 0.
        with self.assertRaises(ValueError):
            closest(rows, frames)

    def test_incomplete_replay_is_rejected(self):
        with self.assertRaises(ValueError):
            closest([{}], [])


class RetinalAngleTests(TestCase):
    def test_vergence_is_split_once_and_signs_follow_the_eye(self):
        hands = np.array([[[0., 1.36, -1.22], [0., 1.36, .3]]])
        head = np.zeros((1, 4))
        half = np.arctan(.034)
        projected = retinal_angles(hands, head, np.array([2*half]))
        np.testing.assert_allclose(projected[0, 0], 0., atol=1.e-10)
        self.assertTrue(np.isinf(projected[0, 1]).all())
        head[0, 2] = -half
        projected = retinal_angles(hands, head, np.zeros(1))
        np.testing.assert_allclose(projected[0, 0], [np.degrees(2*half), 0.], atol=1.e-10)

    def test_no_gaze_or_no_vergence_cannot_be_evidence_of_fixation(self):
        hands = np.array([[[0., 1.36, -1.22]]]*2)
        head = np.zeros((2, 4))
        head[0, 2:] = np.nan
        self.assertTrue(np.isinf(retinal_angles(hands, head, np.array([0., np.nan]))).all())

    def test_shift_control_excludes_the_observed_alignment(self):
        hands = np.array([[[x, 1.36, -1.22]] for x in (-.4, 0., .4)])
        head = np.zeros((3, 4))
        head[:, 2] = np.arctan(hands[:, 0, 0])
        control = shifted_gaze(hands, head, np.zeros(3), 3)
        self.assertEqual(control, dict(shifts=2, at_least_observed=0, mean=0.))
