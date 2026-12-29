"""Synthetic world snapshots only. No learner, renderer or camera feed."""
from copy import deepcopy
import json
from math import asin, atan2, cos, degrees, radians, sin
from unittest import TestCase

from scripts.table_observer import hands_below_frame, measure, revisit, summarize
from scripts.table_report import alternate, internal


CENTER = (0., 1.36, -1.22)


def state():
    return dict(pose=[0., 0., 0.], yaw=0., head=[0., 0., 0.], hand=[0., 1.36, -1.045])


class TableObserverTests(TestCase):
    def test_horizontal_fov_changes_both_frame_edges_but_not_bearing(self):
        # 1 m beyond lens, 120° gives ±1.732 m horizontally and ±.974 m vertically.
        ball, origin = (1.7, 1.36, -1.22), (0., .4, -1.22)
        narrow = measure(state(), (0., 0.), ball, origin, radius=.02)
        wide = measure(dict(state(), fov_deg=120.), (0., 0.), ball, origin, radius=.02)
        for key in ("ball", "origin"):
            self.assertFalse(narrow[key + "_in_view"])
            self.assertTrue(wide[key + "_in_view"])
            self.assertEqual(narrow[key + "_deg"], wide[key + "_deg"])
        for fov in (0., 180., float("nan")):
            with self.assertRaises(ValueError):
                measure(dict(state(), fov_deg=fov), None, ball, origin, radius=.02)

    def test_report_uses_recorded_angle_and_defaults_to_legacy_optics(self):
        geometry = dict(b=(0., .4, -1.22), radius=.02)
        t = dict(body=dict(pan=0., tilt=0.), pose=state()["pose"], yaw=0., gaze=(0., 0.), ball=CENTER)
        row = dict(seconds=1., observation=dict(ball_deg=0.))
        alts = alternate([row, dict(row, fov_deg=120.), row],
                         [dict(telemetry=t), dict(telemetry=t), dict(telemetry=dict(t, fov_deg=120.))],
                         geometry, "a")
        self.assertEqual([a["observation"]["origin_in_view"] for a in alts], [False, True, True])
        sensors = dict(pan=0., tilt=0., slide=0., lift=.93/1.48, reach=.545/1.19,
                       left_slide=0., left_lift=.93/1.48, left_reach=.545/1.19)
        old = dict(phase="free", sensors=sensors, eye_motion=True, overlap=None, comparison=None)
        self.assertEqual(internal([old, dict(old, fov_deg=120.)])["below"], 1)

    def test_only_count_definite_exclusion_and_distinguish_missing_from_zero(self):
        b = dict(pan=0., tilt=0., reach=.4, lift=.2, slide=.2, left_slide=-.2, left_lift=.2, left_reach=.4)
        self.assertTrue(hands_below_frame(b))
        self.assertFalse(hands_below_frame(dict(b, left_lift=.92)))
        r = dict(phase="free", sensors=b, eye_motion=True, overlap=None, comparison=None)
        scores = internal([r, dict(r, phase="exposure"), dict(r, overlap=0., comparison=dict(error=1., observed=2.))])
        self.assertEqual(scores, dict(frames=2, below=2, motion=2, aligned=1, effect=-.5))

    def test_look_back_requires_a_prior_separate_look_at_the_new_location(self):
        def frame(t, ball, old):
            return dict(seconds=t, observation=dict(ball_fovea=ball, origin_fovea=old))

        history = [frame(.1, False, True), frame(.2, True, True), frame(.3, None, None)]
        self.assertEqual(revisit(history), (None, None))
        history += [frame(.5, True, False), frame(.6, True, True)]
        self.assertEqual(revisit(history), (.5, None))
        self.assertEqual(revisit(history + [frame(1., False, True)]), (.5, 1.))

    def test_rotated_camera_and_chassis_aligned_pinch_points(self):
        pos, yaw, pan, tilt = (4., .1, 3.), .71, .43, -.4

        def world(x, y, z):
            return [pos[0] + x*cos(yaw) + z*sin(yaw), pos[1] + y, pos[2] - x*sin(yaw) + z*cos(yaw)]

        # One metre ahead of the stereo midpoint in a pitched, panned head.
        x, y, z = -1.22*sin(pan)*cos(tilt), 1.36 + 1.22*sin(tilt), -1.22*cos(pan)*cos(tilt)
        snapshot = dict(pose=pos, yaw=yaw, head=[tilt, pan, 0.],
                        hand=world(x + .3, y, z + .175), left_hand=world(x, y + .01, z + .175))
        before = deepcopy(snapshot)
        row = measure(snapshot, (0., 0.), world(x, y, z), world(x, y, z - 2.), radius=.05)
        self.assertEqual(snapshot, before)
        self.assertAlmostEqual(row["ball_deg"], 0.)
        self.assertTrue(row["ball_center_fovea"])
        self.assertAlmostEqual(row["pinch_by_hand_m"]["right"], .3)
        self.assertAlmostEqual(row["pinch_by_hand_m"]["left"], .01)
        self.assertAlmostEqual(row["pinch_m"], .01)
        self.assertAlmostEqual(row["ball_origin_m"], 2.)

    def test_edge_of_near_ball_overlaps_fovea_but_its_centre_does_not(self):
        row = measure(state(), (radians(4.), 0.), CENTER, (0., 1.36, -4.22), radius=.05)
        self.assertAlmostEqual(row["ball_deg"], 4.)
        self.assertAlmostEqual(row["origin_deg"], 4.)
        self.assertAlmostEqual(row["ball_radius_deg"], degrees(asin(.05)))
        self.assertAlmostEqual(row["origin_radius_deg"], degrees(asin(.05 / 4)))
        self.assertFalse(row["ball_center_fovea"])
        self.assertTrue(row["ball_fovea"])
        self.assertFalse(row["origin_fovea"])
        self.assertAlmostEqual(row["pinch_m"], 0.)
        self.assertEqual(set(row["pinch_by_hand_m"]), {"right"})

    def test_either_camera_and_joint_bearing_with_vertical_and_near_clipping(self):
        edge = measure(state(), None, (0., 1.36 + 9/16, -1.22), CENTER, radius=0.)
        self.assertTrue(edge["ball_in_view"])
        # Only the right camera projects the centre, at 0.486 / 0.5.
        angle = (atan2(.554, .5) + atan2(.486, .5)) / 2
        row = measure(state(), (angle, 0.), (.52, 1.36, -.72), (.54, 1.36, -.72), radius=.02)
        self.assertTrue(row["ball_in_view"])
        self.assertFalse(row["origin_in_view"])
        self.assertAlmostEqual(row["ball_deg"], 0.)
        row = measure(state(), (0., 0.), (0., 1.65, -.72), (0., 1.36, -.24), radius=.01)
        self.assertFalse(row["ball_in_view"])
        self.assertFalse(row["origin_in_view"])
        self.assertFalse(row["origin_center_fovea"])
        self.assertFalse(row["origin_fovea"])

    def test_summary_preserves_individual_hands_and_excludes_missing_gaze(self):
        rows = []
        for x, right, left, gaze in ((.2, .8, .6, None), (0., .1, .5, (0., 0.)), (.1, .4, .6, (radians(4.), 0.))):
            snapshot = dict(state(), hand=[right, 1.36, -1.045], left_hand=[left, 1.36, -1.045])
            rows.append(measure(snapshot, gaze, (x, 1.36, -1.22), CENTER, radius=.05))
        self.assertIsNone(rows[0]["ball_deg"])
        self.assertIsNone(rows[0]["origin_fovea"])
        report = summarize(iter(rows))
        self.assertEqual((report["frames"], report["gaze_frames"]), (3, 2))
        self.assertEqual(report["ball_in_view_frames"], 3)
        self.assertEqual(report["origin_center_fovea_frames"], 1)
        self.assertEqual(report["origin_center_fovea"], .5)
        self.assertEqual(report["origin_fovea"], 1.)
        self.assertEqual(report["ball_fovea"], 1.)
        self.assertAlmostEqual(report["ball_origin_gain_m"], .1)
        self.assertAlmostEqual(report["ball_origin_best_gain_m"], .2)
        self.assertAlmostEqual(report["min_pinch_m"], .1)
        self.assertAlmostEqual(report["pinch_gain_m"], .1)
        self.assertAlmostEqual(report["pinch_best_gain_m"], .3)
        self.assertAlmostEqual(report["pinch_by_hand_m"]["right"]["gain_m"], .3)
        self.assertAlmostEqual(report["pinch_by_hand_m"]["left"]["gain_m"], -.1)
        json.dumps([rows, report], allow_nan=False)

    def test_empty_interval_has_no_inferred_fractions_or_distances(self):
        report = summarize([])
        self.assertEqual(report["frames"], 0)
        self.assertIsNone(report["ball_in_view"])
        self.assertIsNone(report["ball_center_fovea"])
        self.assertIsNone(report["ball_origin_gain_m"])
        self.assertIsNone(report["min_pinch_m"])
        self.assertEqual(report["pinch_by_hand_m"], {})
