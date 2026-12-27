"""Small telemetry fixtures without a runtime, saved agent, or image files."""
import json
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from scripts.mentor_report import analyze, in_view, report


def frame(n, at, *, z=0, adult=-3., words=0, key="", held=-1, **values):
    stats = dict(pose=[0, 0, z], yaw=0, body=dict(pan=0, tilt=0), hour=10, nights=0,
                 mentor=dict(position=[0, 0, adult], action="invite", utterances=words),
                 phrase=key, prediction=None, ticks_total=round(60*at), body_s=at, exposure_s=.1*n,
                 route=0., distance=0., hits=0, touches=0, updates=0, zone="home")
    stats.update(values)
    return dict(n=n, elapsed=at, held=held, paired=True, props=[[0, 1, -2], [0, 1, -1]], stats=stats, events={})


def gesture_rows(count, gestures):
    rows = []
    for n in range(1, count+1):
        row = frame(n, n/2, palms=[[.2, 1.2, -.5], [-.2, .8, -.5]])
        row["left_held"] = -1
        if n in gestures:
            row["stats"]["mentor"].update(action="wave", yaw=pi/2, hands=[gestures[n], [.3, .8, -3]])
        rows.append(row)
    return rows


class MentorReportTests(TestCase):
    def test_wave_is_one_episode_and_the_first_projected_raised_hand_is_the_cue(self):
        outside, shown = [3., 1.65, -3.], [.4, 1.65, -3.]
        rows = gesture_rows(39, {8: [.4, 1., -3.], 9: outside, 10: shown, 11: shown,
                                 13: shown, 30: outside, 31: outside})
        rows[4-1]["stats"]["palms"][1][1] += .08  # independent pre-window
        rows[14-1]["stats"]["palms"][1][1] += .34
        rows[17-1]["stats"]["palms"][1][1] += .60  # 3.5 s after cue, outside the window
        rows[36-1]["stats"]["palms"][0][1] += .10  # exactly 3 s after control
        result = analyze(rows, 3600)
        waves = result["mentor"]["wave_3s"]
        self.assertEqual((waves["episodes"], waves["in_view"]["n"], waves["outside"]["n"]), (2, 1, 1))
        self.assertAlmostEqual(waves["in_view"]["median_m"], .34)
        self.assertAlmostEqual(waves["outside"]["mean_m"], .10)
        self.assertAlmostEqual(waves["mean_in_minus_out_m"], .24)
        self.assertEqual(waves["in_view"]["mean_samples"], 7)
        self.assertAlmostEqual(waves["in_view"]["paired_before_m"], .08)
        self.assertAlmostEqual(waves["in_view"]["paired_after_m"], .34)
        self.assertAlmostEqual(waves["in_view"]["mean_after_minus_before_m"], .26)
        best = result["rewind"]["wave_in_view"]
        self.assertEqual((best["start_n"], best["n"], best["peak_n"], best["hand"]), (8, 10, 14, "left"))
        self.assertEqual((best["raised_frames"], best["projected_frames"]), (4, 3))
        self.assertEqual(result["rewind"]["wave_outside"]["hand"], "right")

    def test_projection_in_one_eye_is_enough_and_chassis_lift_is_not_a_response(self):
        point = [.80, 1.6, -1.]
        rows = gesture_rows(9, {2: point})
        self.assertFalse(in_view(rows[1]["stats"], point))
        self.assertTrue(in_view(rows[1]["stats"], point, either_eye=True))
        for row in rows[2:]:
            s = row["stats"]
            s["pose"][1] += .25
            for palm in s["palms"]:
                palm[1] += .25
        report = analyze(rows, 3600)
        waves = report["mentor"]["wave_3s"]
        self.assertEqual(waves["in_view"]["mean_m"], 0.)
        self.assertEqual(waves["in_view"]["paired_n"], 0)
        self.assertIsNone(waves["outside"]["best"])
        self.assertNotIn("wave_in_view", report["rewind"])

    def test_wave_exclusions_and_legacy_recordings_have_no_imputed_control(self):
        shown = [.4, 1.65, -3.]
        rows = gesture_rows(55, {1: shown, 16: [.4, 1.5, -3.], 32: shown, 54: shown})
        del rows[0]["stats"]["mentor"]["hands"]
        rows[16-1]["stats"]["mentor"]["position"][1] = .20  # measured palm below shoulder
        del rows[34-1]["stats"]["palms"]
        waves = analyze(rows, 3600)["mentor"]["wave_3s"]
        self.assertEqual(waves["excluded"], dict(missing_projection=1, no_sample_above_shoulder=1,
                                                 incomplete_response=2))
        self.assertEqual(waves["outside"]["n"], 0)
        self.assertIsNone(analyze([frame(1, .1)], 3600)["mentor"]["wave_3s"])

    def test_no_interpolation_across_a_gap_in_the_response_window(self):
        rows = gesture_rows(6, {4: [.4, 1.6, -3.]})
        rows[-1]["stats"].update(ticks_total=420, body_s=7.)
        waves = analyze(rows, 3600)["mentor"]["wave_3s"]
        self.assertEqual(waves["excluded"], {"incomplete_response": 1})

    def test_summed_squares_weight_large_frames_and_keep_full_prediction_error(self):
        rows = [frame(1, .1), frame(2, .4, prediction=dict(observed=1, error=2, residual=0, cancelled=1)),
                frame(3, .7, prediction=dict(observed=3, error=3, residual=3, cancelled=0))]
        totals = analyze(rows, 7200)["totals"]
        self.assertEqual(totals["comparisons"], 2)
        self.assertEqual(totals["cancelled_sq_over_observed_sq"], .1)
        self.assertEqual(totals["residual_sq_over_observed_sq"], .9)
        self.assertEqual(totals["error_sq_over_observed_sq"], 1.3)
        self.assertIsNone(analyze(rows[:1], 1)["totals"]["residual_sq_over_observed_sq"])

    def test_repeated_utterance_keys_and_skipped_counts(self):
        rows = [frame(1, .1), frame(2, .2, words=1, key="ball"), frame(3, .7, words=1, key="ball"),
                frame(4, 3., words=2, key="ball"), frame(5, 5.9, words=5, key="here")]
        result = analyze(rows, 7200)
        self.assertEqual(result["mentor"]["keys"], {"ball": 2, "here": 1})
        self.assertEqual(result["mentor"]["unknown_keys"], 2)
        self.assertEqual(result["mentor"]["calls_3s"]["here"]["incomplete"], 1)

    def test_anchor_does_not_move_with_adult_and_endpoint_uses_physics_time(self):
        rows = [frame(1, .1, words=1, key="come"),
                frame(2, 2.1, words=1, key="come", z=-2.2, adult=-10.),
                frame(3, 4.1, words=1, key="come", z=0, adult=-20.)]
        rows[1]["elapsed"] = 7.
        rows[2]["elapsed"] = 8.
        call = analyze(rows, 7200)["mentor"]["calls_3s"]["come"]
        self.assertEqual((call["complete"], call["closer"], call["crossed_096m"]), (1, 1, 1))
        self.assertAlmostEqual(call["best"]["gain_m"], 1.1)
        self.assertEqual(call["max_endpoint_gap_s"], 2)

    def test_gaps_longer_than_call_window_are_reported_separately(self):
        rows = [frame(1, .1, words=1, key="come"), frame(2, 7., words=2, key="here")]
        calls = analyze(rows, 7200)["mentor"]["calls_3s"]
        for key in ("come", "here"):
            self.assertEqual(calls[key]["gaps"], 1)
            self.assertEqual(calls[key]["complete"], 0)

    def test_grasp_needs_held_transition_and_replay_needs_off_to_on(self):
        rows = [frame(1, .1), frame(2, .4, touches=4), frame(3, .9, touches=5, held=0),
                frame(4, 1.3, touches=5, held=0), frame(5, 1.5, touches=5, held=1)]
        rows[0]["events"] = dict(lamp=False, radio=False, held=-1, review=0)
        rows[1]["events"] = dict(review=70)
        rows[3]["props"][0][1] += .2
        rows[3]["events"] = dict(review=80)
        rows[4]["events"] = dict(review=0)
        result = analyze(rows, 7200)
        self.assertEqual(result["state_changes"], {"review": 3})
        self.assertEqual(result["totals"]["replay_starts"], 1)
        self.assertEqual(result["rewind"]["review"]["n"], 2)
        self.assertEqual(result["monitor_replays"][0]["images"], 70)
        self.assertEqual(result["totals"]["touches"], 5)
        self.assertEqual(result["arms"], 1)
        self.assertNotIn("left_grabs", result["totals"])
        self.assertEqual(result["totals"]["grabs"], 2)
        self.assertEqual(result["totals"]["held_frames"], 3)
        self.assertAlmostEqual(result["grabs"][0]["rise_m"], .2)
        self.assertEqual(result["grabs"][0]["span_s"], .4)

    def test_simultaneous_grips_keep_independent_positions_and_do_not_duplicate_frames(self):
        rows = []
        for i, (right, left) in enumerate([(-1, -1), (-1, 0), (1, 0), (0, 0), (0, -1), (-1, -1)], 1):
            row = frame(i, .1*i, held=right, left_held=left, touches=i)
            row["left_held"] = left
            row["stats"]["body"].update(touch=float(right >= 0), left_touch=float(left >= 0))
            row["events"].update(held=right, left_held=left)
            rows.append(row)
        rows[2]["props"][0][1] += .2
        rows[3]["props"][0][1] += .3
        rows[3]["events"]["lamp"] = True
        del rows[3]["left_held"]  # the matching stats field still supplies this observation
        result = analyze(rows, 3600)
        totals = result["totals"]
        self.assertEqual(result["arms"], 2)
        self.assertEqual(result["state_changes"], {"lamp": 1})
        self.assertEqual((totals["grabs"], totals["right_grabs"], totals["left_grabs"]), (3, 2, 1))
        self.assertEqual((totals["held_frames"], totals["both_held_frames"], totals["same_prop_frames"]), (4, 2, 1))
        self.assertEqual((totals["touches"], totals["right_contact_frames"], totals["left_contact_frames"]), (6, 3, 3))
        self.assertEqual((totals["right_held_frames"], totals["left_held_frames"]), (3, 3))
        self.assertEqual([(e["hand"], e["prop"], e["last_n"]) for e in result["grabs"]],
                         [("left", 0, 4), ("right", 1, 3), ("right", 0, 5)])
        self.assertAlmostEqual(result["grabs"][0]["rise_m"], .3)
        self.assertEqual(result["grabs"][1]["max_shift_m"], 0.)
        self.assertEqual(result["wall_half_hours"][0]["left_grabs"], 1)

    def test_missing_hand_observation_breaks_span_without_counting_a_regrab(self):
        rows = [frame(i, .1*i) for i in range(1, 7)]
        for row, left in zip(rows, (-1, 0, None, 0, -1, 1)):
            if left is not None:
                row["left_held"] = left
        rows[-1]["stats"]["mentor"]["utterances"] = 2
        del rows[-1]["stats"]["phrase"]
        result = analyze(rows, 3600)
        self.assertEqual(result["totals"]["left_missing_held_frames"], 1)
        self.assertEqual(result["totals"]["left_grabs"], 2)
        self.assertEqual(result["totals"]["right_grabs"], 0)
        self.assertEqual(result["grabs"][0]["last_n"], 2)
        self.assertEqual(result["calendar_days"][0]["unknown_keys"], 2)
        self.assertEqual(result["mentor"]["unknown_keys"], 2)

    def test_view_is_head_geometry_with_yaw_pan_and_pitch(self):
        stats = frame(1, .1)["stats"]
        self.assertTrue(in_view(stats, [0, 1.11, -3]))
        self.assertFalse(in_view(stats, [0, 1.11, 3]))
        stats["yaw"] = pi/2
        self.assertTrue(in_view(stats, [-3, 1.11, 0]))
        stats["body"]["pan"] = .9
        self.assertTrue(in_view(stats, [0, 1.11, -3]))
        stats["body"]["tilt"] = .49
        self.assertFalse(in_view(stats, [0, 1.11, -3]))

    def test_calendar_and_wall_time_and_terminal_overshoot(self):
        rows = [frame(1, .1), frame(2, 650., hour=23., nights=1, hits=10),
                frame(3, 701., hour=.02, nights=1, hits=13, zone="street")]
        rows[2]["elapsed"] = 3600.4
        result = analyze(rows, 3600)
        self.assertEqual([b["index"] for b in result["wall_half_hours"]], [0, 1])
        self.assertEqual([b["hits"] for b in result["calendar_days"]], [10, 3])
        self.assertEqual(result["zones_body_s"], {"home": 650., "street": 51.})
        self.assertEqual(result["scheduled_sleeps"][0]["n"], 2)
        self.assertEqual(result["totals"]["exposure_s"], .3)
        self.assertFalse(result["terminal_sleep"])

    def test_active_loss_is_weighted_by_simulated_duration(self):
        rows = [frame(1, .1, substrate_s=.1, load_s=.1), frame(2, .4, substrate_s=.4, load_s=.1)]
        totals = analyze(rows, 1)["totals"]
        self.assertEqual(totals["mean_effort"], .25)
        self.assertEqual(totals["substrate_s"], .4)
        self.assertEqual(totals["exposure_s"], .2)
        self.assertNotIn("mean_effort", analyze([frame(1, .1)], 1)["totals"])

    def test_live_partial_tail_is_ignored_and_end_summary_takes_precedence(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            timeline = folder/"timeline.jsonl"
            timeline.write_text(json.dumps(frame(1, .1))+"\n"+json.dumps(frame(2, .4))+"\n{")
            (folder/"status.json").write_text(json.dumps(dict(frames=1, goal=7200)))
            self.assertEqual(report(folder)["totals"]["frames"], 1)
            end = dict(error=None, summary=dict(frames=2, goal=7200), sleep={})
            (folder/"end.json").write_text(json.dumps(end))
            result = report(folder)
            self.assertTrue(result["complete"])
            self.assertEqual(result["totals"]["frames"], 2)
            self.assertTrue(timeline.read_text().endswith("\n{"))
            with self.assertRaises(ValueError):
                analyze([frame(1, .1), frame(3, .7)], 7200)
