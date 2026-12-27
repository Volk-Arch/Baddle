"""Synthetic camera and grip traces. No engine, runtime or model files."""
from __future__ import annotations

import json
from math import atan2, cos, pi, sin, tan
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from scripts.mentor_coordination import analyze, report


CENTER = (0., 1.36, -.72)
OUT = (.65, 1.36, -.72)


def frame(n, hands=(CENTER,), *, pan=0., tilt=0., yaw=0., pose=(0., 0., 0.),
          gaze=None, contact=(), prop=CENTER, captured=None, legacy=False):
    def world(p):
        x, y, z = p
        return [pose[0]+x*cos(yaw)+z*sin(yaw), pose[1]+y, pose[2]-x*sin(yaw)+z*cos(yaw)]

    body = dict(pan=pan, tilt=tilt)
    stats = dict(pose=pose, yaw=yaw, body=body)
    row = dict(n=n, elapsed=(n-1)*.4, props=[world(prop)], stats=stats)
    for i, (x, y, z) in enumerate(hands):
        prefix = "" if i == 0 else "left_"
        body.update({prefix+"slide": x/.72, prefix+"lift": y/1.48, prefix+"reach": -z/1.19,
                     prefix+"touch": 1. if i in contact else 0.})
        row[prefix+"held"] = 0 if i == captured else -1
    if not legacy:
        stats.update(palms=[world(p) for p in hands], gaze=gaze, body_s=.1*n)
    return row


class CoordinationTests(TestCase):
    def test_pinch_fovea_uses_physical_pinch_offset_and_signed_vergence(self):
        # The wrist is outside the image. Only its 17.5 cm forward pinch centre projects.
        left, right = atan2(.21+.034, .275), atan2(.21-.034, .275)
        row = frame(1, ((-.6, 1.36, -.72), (.21, 1.36, -.32)), yaw=.9,
                    gaze=((left+right)/2, 0.), contact=(1,))
        row["stats"]["vergence"] = left-right
        result = analyze([row])["pinch_fovea"]
        self.assertEqual(result["contact"]["n"], 1)
        self.assertEqual(result["contact"]["in_frame"], 1)
        for key in ("left", "right", "both", "either"):
            self.assertEqual(result["contact"][key], dict(count=1, fraction=1.))
            self.assertEqual(result["no_contact"][key], dict(count=0, fraction=0.))
        self.assertEqual(result["hands"]["left"]["contact"]["both"]["count"], 1)
        self.assertIsNone(result["hands"]["right"]["contact"]["either"]["fraction"])

    def test_pinch_fovea_separates_eyes_and_skips_missing_vergence(self):
        angle = atan2(.034, .675)
        rows = [frame(1, gaze=(angle, 0.)), frame(2, gaze=(-angle, 0.)),
                frame(3, gaze=(angle+.032, .032)), frame(4, gaze=(angle, 0.))]
        self.assertIsNone(analyze(rows)["pinch_fovea"])
        for row in rows[:3]:
            row["stats"]["vergence"] = 0.
        result = analyze(rows)["pinch_fovea"]
        self.assertEqual((result["valid_frames"], result["missing_frames"]), (3, 1))
        samples = result["no_contact"]
        self.assertEqual(samples["n"], 3)
        self.assertEqual(samples["left"]["count"], 1)
        self.assertEqual(samples["right"]["count"], 1)
        self.assertEqual(samples["either"], dict(count=2, fraction=2/3))
        self.assertEqual(samples["both"]["count"], 0)

    def test_neck_stops_use_asymmetric_limits_and_count_overlap_once(self):
        rows = [frame(1, pan=.99), frame(2, pan=-1.), frame(3, tilt=.65/1.32),
                frame(4, pan=1., tilt=-atan2(.16,.125)/1.32)]
        self.assertEqual(analyze(rows)["stops"], dict(horizontal=.5, vertical=.5, either=.75, both=.25))

    def test_two_different_palms_in_opposite_eyes_are_not_one_binocular_target(self):
        rows = [frame(1, ((-.52, 1.36, -.72), (.52, 1.36, -.72)))]
        data = analyze(rows)
        right, left = data["hands"]["right"], data["hands"]["left"]
        self.assertEqual((right["left_eye"], right["right_eye"]), (1., 0.))
        self.assertEqual((left["left_eye"], left["right_eye"]), (0., 1.))
        self.assertEqual(data["observed"]["any_in_view"], 1.)
        self.assertEqual(data["observed"]["both_eyes"], 0.)
        self.assertIsNone(data["observed"]["motion_in_view"])
        self.assertIsNone(data["observed"]["contact_in_view"])
        self.assertEqual(data["controls"]["count"], 0)

    def test_contact_requires_projection_of_the_touching_palm(self):
        rows = [frame(1, (OUT, CENTER), contact=(0,)), frame(2, (OUT, CENTER), contact=(0, 1))]
        result = analyze(rows)
        measured = result["observed"]
        self.assertEqual(measured["contact_samples"], 3)
        self.assertEqual(measured["contact_in_view_samples"], 1)
        self.assertAlmostEqual(measured["contact_in_view"], 1/3)
        self.assertEqual(result["hands"]["right"]["contact_in_view"], 0.)
        self.assertEqual(result["hands"]["left"]["contact_in_view"], 1.)

    def test_peak_pressure_before_the_frame_does_not_count_as_end_contact(self):
        rows = [frame(n, (CENTER, OUT), gaze=(0., 0.), contact=(0, 1)) for n in (1, 2)]
        for row in rows:
            row["stats"]["vergence"] = 2*atan2(.034, .675)
        rows[0]["stats"]["end_contact"] = dict(touch=0., left_touch=.2)
        rows[1]["stats"]["end_contact"] = dict(touch=0., left_touch=0.)
        result = analyze(rows)
        self.assertEqual(result["observed"]["contact_samples"], 4)
        self.assertEqual(result["pinch_fovea"]["contact"]["both"]["count"], 2)
        end = result["end_contact"]
        self.assertEqual(end["observed"]["contact_samples"], 1)
        self.assertEqual(end["observed"]["contact_in_view_samples"], 0)
        self.assertIsNone(end["hands"]["right"]["contact_in_view"])
        self.assertEqual(end["hands"]["left"]["contact_in_view"], 0.)
        self.assertEqual(end["pinch_fovea"]["contact"]["both"]["count"], 0)
        self.assertEqual(end["pinch_fovea"]["no_contact"]["both"]["count"], 2)
        self.assertIsNone(end["nearest_contact"])

    def test_missing_end_pressure_is_unknown_and_preserves_rewind_indices(self):
        rows = [frame(n, gaze=(0., 0.), contact=(0,)) for n in (1, 2, 3)]
        for row in rows:
            row["stats"]["vergence"] = 2*atan2(.034, .675)
        self.assertIsNone(analyze(rows)["end_contact"])
        rows[1]["stats"]["end_contact"] = dict(touch=0.)
        rows[2]["stats"]["end_contact"] = dict(touch=.1)
        end = analyze(rows)["end_contact"]
        self.assertEqual((end["valid_frames"], end["missing_frames"]), (2, 1))
        self.assertEqual(end["observed"]["contact_in_view"], 1.)
        self.assertEqual(end["pinch_fovea"]["contact"]["n"], 1)
        self.assertEqual(end["pinch_fovea"]["no_contact"]["n"], 1)
        self.assertEqual(end["nearest_contact"]["n"], 3)
        self.assertEqual(end["nearest_contact"]["hand"], "right")

    def test_reject_partial_or_invalid_end_pressure(self):
        row = frame(1, (CENTER, OUT))
        for end in (dict(touch=0.), dict(touch=0., left_touch=float("nan"))):
            row["stats"]["end_contact"] = end
            with self.assertRaisesRegex(ValueError, "end_contact"):
                analyze([row])

    def test_local_chords_ignore_body_translation_rotation_and_share_edge_weight(self):
        rows = [frame(1), frame(2, (OUT,), pose=(1., 2., 3.), yaw=pi/2),
                frame(3, (OUT,), pose=(.3, .25, -1.), yaw=-.9)]
        result = analyze(rows)
        self.assertAlmostEqual(result["max_encoder_error_m"], 0.)
        self.assertAlmostEqual(result["observed"]["path_m"], .65)
        self.assertAlmostEqual(result["observed"]["path_in_view_m"], .325)
        self.assertAlmostEqual(result["observed"]["motion_in_view"], .5)

    def test_nonzero_circular_shifts_keep_the_chassis_fixed(self):
        direction = (.75, 1.36, -.35)
        rows = [frame(1, yaw=pi), frame(2, (direction,), pan=atan2(.75, .35)/1.4, yaw=-1.1)]
        result = analyze(rows)
        self.assertEqual(result["observed"]["any_in_view"], 1.)
        self.assertEqual(result["controls"]["count"], 1)
        self.assertEqual(result["controls"]["any_in_view"]["mean"], 0.)
        self.assertEqual(result["controls"]["any_in_view"]["delta"], 1.)

    def test_gaze_uses_joint_angular_bearing_only_where_logged(self):
        ray = (.21, 1.36+.5*tan(.2), -.72)
        center_x = (atan2(.21+.034, .5) + atan2(.21-.034, .5)) / 2
        rows = [frame(1, (ray,), gaze=(center_x, .2)), frame(2, gaze=(0., -.2), contact=(0,)), frame(3)]
        data = analyze(rows)
        result = data["observed"]
        self.assertEqual(data["rewind"]["nearest"]["n"], 1)
        self.assertEqual(data["rewind"]["nearest_contact"]["n"], 2)
        self.assertEqual((result["gaze_frames"], result["near_gaze_frames"]), (2, 1))
        self.assertEqual(result["near_gaze"], .5)
        self.assertAlmostEqual(result["mean_nearest_deg"], .1*180/pi)

    def test_last_common_eye_is_strictly_before_the_grab_and_for_the_same_hand(self):
        left_only, right_only = (-.52, 1.36, -.72), (.52, 1.36, -.72)
        rows = [frame(1, (CENTER, left_only), prop=left_only),
                frame(2, (CENTER, left_only), prop=right_only),
                frame(3, (CENTER, CENTER), prop=OUT),
                frame(4, (CENTER, CENTER), captured=1), frame(5, (CENTER, CENTER), captured=1)]
        result = analyze(rows)
        self.assertEqual(len(result["grabs"]), 1)
        event = result["grabs"][0]
        self.assertEqual((event["n"], event["hand"], event["prop"]), (4, "left", 0))
        self.assertEqual(event["last_together"]["n"], 1)
        self.assertEqual(event["last_object"]["n"], 2)
        self.assertEqual(event["last_hand"]["n"], 3)
        self.assertEqual(event["last_together"]["body_before_s"], .3)
        self.assertEqual(event["last_together"]["wall_before_s"], 1.2)
        self.assertTrue(event["at_grab"]["together"])

    def test_encoder_only_legacy_trace_and_absent_gaze(self):
        rows = [frame(1, (OUT,), prop=OUT, legacy=True), frame(2, captured=0, legacy=True)]
        result = analyze(rows)
        self.assertEqual(result["arms"], 1)
        self.assertEqual(result["recorded_palm_frames"], 0)
        self.assertIsNone(result["observed"]["near_gaze"])
        self.assertIsNone(result["controls"]["near_gaze"])
        self.assertIsNone(result["rewind"]["nearest"])
        self.assertIsNone(result["grabs"][0]["last_object"])
        self.assertEqual(result["observed"]["any_in_view"], .5)
        self.assertEqual(result["body_s"], .2)

    def test_intersect_inclusive_wall_time_and_frame_limits_with_published_prefix(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder/"timeline.jsonl").write_text("".join(json.dumps(frame(n))+"\n" for n in range(1, 6))+"{")
            (folder/"status.json").write_text(json.dumps(dict(frames=4)))
            self.assertEqual(report(folder, seconds=.8)["frames"], 3)
            self.assertEqual(report(folder, seconds=.8, frames=2)["frames"], 2)
            self.assertEqual(report(folder, seconds=0)["frames"], 1)
            self.assertEqual(report(folder, frames=200)["frames"], 4)
            (folder/"end.json").write_text(json.dumps(dict(summary=dict(frames=5))))
            self.assertEqual(report(folder)["frames"], 5)
            with self.assertRaises(ValueError):
                report(folder, seconds=-1.)
            with self.assertRaises(ValueError):
                analyze([frame(1), frame(3)])
            with self.assertRaises(ValueError):
                analyze([frame(1), dict(frame(2), elapsed=-.1)])
