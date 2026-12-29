"""No renderer or substrate required."""
from unittest import TestCase

from scripts.table_impulse import branch, control, direction, placement_response


def row(t, command, gap):
    return dict(seconds=t, gaze=[0., 0.], drive={"lift": command}, goal={"effect_rms": .9},
                observation=dict(pinch_m=gap, ball_fovea=True, origin_fovea=False))


class TableImpulseTests(TestCase):
    def test_direction_compares_matching_ports_and_requires_nonzero_effects(self):
        a = dict(x=1., y=-2.)
        b = dict(y=4., x=-2.)
        self.assertAlmostEqual(direction(a, b), -1.)
        self.assertIsNone(direction(a, dict(x=0., y=0.)))
        self.assertIsNone(direction(a, None))

    def test_placement_subtracts_same_side_in_both_histories(self):
        effects = {"a-a": {"x": 4.}, "a-b": {"x": 5.}, "b-a": {"x": -3.}, "b-b": {"x": -1.}}
        inputs = {h: dict(first_command_difference_rms=.1) for h in "ab"}
        change = placement_response(effects, inputs)
        self.assertEqual(change["rms"], {"a": 1., "b": 2.})
        self.assertAlmostEqual(change["cosine"], 1.)
        self.assertIsNone(placement_response({**effects, "a-a": None}, inputs))
        inputs["b"]["first_command_difference_rms"] = None
        self.assertIsNone(placement_response(effects, inputs))

    def test_control_uses_observations_at_common_times_and_checks_first_inputs(self):
        a = dict(seed=5, prefix_sha256="p", live_sha256="l", first_senses_sha256="f")
        live = [row(.1, .3, 1.), row(.3, 0., .5), row(.5, 0., .4)]
        opened = [row(.1, -.3, 1.), row(.2, 0., .9), row(.1+.2, 0., .8)]
        result = control(a, a, live, opened)
        self.assertAlmostEqual(result["first_command_difference_rms"], .6)
        self.assertEqual(result["first_command_difference"], {"lift": .6})
        no_digest = {k: v for k, v in a.items() if k != "first_senses_sha256"}
        self.assertIsNone(control(no_digest, no_digest, live, opened)["first_command_difference_rms"])
        self.assertAlmostEqual(result["common_s"], .3)
        self.assertAlmostEqual(result["live_minus_open_pinch_m"], -.3)
        for field in ("prefix_sha256", "live_sha256", "first_senses_sha256"):
            invalid = control(a, {**a, field: "other"}, live, opened)
            self.assertIsNone(invalid["first_command_difference_rms"])
            self.assertIsNone(invalid["live_minus_open_pinch_m"])
        opened[0]["seconds"] = .2
        self.assertIsNone(control(a, a, live, opened)["first_command_difference_rms"])

    def test_projection_is_separate_from_command_and_applied_drive(self):
        rows = [row(.1, .3, 1.), row(.2, -.3, .9)]
        frames = [{"telemetry": {"motors": {"lift": .1}}}] * 2
        free = dict(start_pinch_m=1., min_pinch_m=.9, end_pinch_m=.9, pinch_best_gain_m=.1,
                    ball_fovea_frames=2, gaze_frames=2)
        data = dict(released_on="b", familiar="a", placed=True, grasped=True, transfers=[], free=free)
        measured = branch(rows, data, rows, frames)
        self.assertAlmostEqual(measured["command_rms"], .3)
        self.assertAlmostEqual(measured["applied_window_mean_rms"], .1)
        self.assertAlmostEqual(measured["projected_effect_rms"], .9)
        self.assertFalse(measured["returned_and_stayed"])
        data["transfers"].append(dict(source="b", target="a"))
        for r in rows:
            r["goal"] = None
        measured = branch(rows, data, rows, frames)
        self.assertTrue(measured["returned_and_stayed"])
        self.assertIsNone(measured["projected_effect_rms"])
