"""The intervention and the success criteria belong to the observer."""
from copy import deepcopy
import os
from unittest import TestCase, skipUnless

from scripts.table_observer import measure
from scripts.table_report import alternate, contrast
from scripts.table_return import on_table, outcome, place
from world.room_link import Room


def apparatus():
    return dict(spawn="tables", held=-1, left_held=-1, pose=[1., 0., 2.],
                tables=dict(ball=0, radius=.1, width=.6, depth=.5,
                            a=[-.2, 1.1, 0.], b=[.2, 1.1, 0.],
                            center_a=[-.35, 1., 0.], center_b=[.35, 1., 0.]),
                props=[[[-.2, 1.1, 0.], [0., 1., 0.], [0.]*3, [0.]*3, True]])


def frame(seconds, *, settled=True, held=False):
    return dict(seconds=seconds, settled=settled, held=held)


class TablesTests(TestCase):
    def test_control_measures_opposite_empty_location_and_checks_alignment(self):
        geometry = apparatus()["tables"]
        body = dict(pan=.25, tilt=-.1)
        state = dict(pose=[0., 0., 1.], yaw=.1, head=[-.132, -.35, 0.])
        point = geometry["b"]
        gaze = [.15, -.15]
        first = measure(state, gaze, point, point, radius=.1)
        rows = [dict(seconds=.1, observation=first)]
        frame = dict(telemetry=dict(**state, body=body, gaze=gaze, ball=point))
        sample = alternate(rows, [frame], geometry, "b")[0]["observation"]
        self.assertAlmostEqual(sample["ball_origin_m"], .4)
        self.assertNotEqual(sample["ball_deg"], sample["origin_deg"])
        body["pan"] *= -1.
        with self.assertRaises(ValueError):
            alternate(rows, [frame], geometry, "b")

    def test_paired_projection_requires_same_gaze_and_time(self):
        row = dict(seconds=.1, gaze=[0., 0.], goal={"1":dict(shift=.5, span=.1)})
        other = deepcopy(row)
        other["goal"]["1"]["shift"] = .125
        self.assertEqual(contrast([row], [other]), .375)
        self.assertEqual(contrast([other], [row]), -.375)
        for change in (dict(gaze=[.25, 0.]), dict(seconds=.2), dict(goal=None)):
            self.assertIsNone(contrast([row], [{**other, **change}]))

    def test_mirror_and_sham_preserve_everything_but_the_ball(self):
        original = apparatus()
        saved = deepcopy(original)
        moved = place(original, "b")
        self.assertTrue(on_table(moved, "b"))
        self.assertFalse(on_table(moved, "a"))
        self.assertEqual(place(original, "a"), saved)
        self.assertEqual(place(moved, "a"), saved)
        moved["props"][0][0][2] = .5
        self.assertFalse(on_table(moved, "b"))
        self.assertEqual(original, saved)

    def test_cannot_move_a_held_ball_or_credit_a_hand_with_support(self):
        for key in ("held", "left_held"):
            state = apparatus()
            state[key] = 0
            self.assertFalse(on_table(state, "a"))
            with self.assertRaises(ValueError):
                place(state, "b")

    def test_rolling_flying_and_overhanging_do_not_count(self):
        for field, axis, value in ((0, 1, 1.2), (0, 0, -.01), (2, 1, .4), (3, 0, 2.)):
            state = apparatus()
            state["props"][0][field][axis] = value
            self.assertFalse(on_table(state, "a"))

    def test_success_needs_displacement_grasp_release_and_sustained_support(self):
        still = [frame(1.), frame(2.)]
        self.assertFalse(outcome(still, False)["returned"])
        self.assertTrue(outcome(still, True)["returned"])
        self.assertFalse(outcome(still, True)["placed"])
        taken = [frame(.2, held=True, settled=False)]
        self.assertFalse(outcome(taken + [frame(3.)], True)["placed"])
        self.assertTrue(outcome(taken + still, True)["placed"])
        self.assertFalse(outcome(taken + still, False)["placed"])
        dropped = taken + still + [frame(2.1, settled=False)]
        self.assertFalse(outcome(dropped, True)["placed"])
        self.assertFalse(outcome(dropped + [frame(2.3), frame(3.)], True)["placed"])


@skipUnless(os.environ.get("BADDLE_TEST_ROOM") == "1", "needs Godot and a graphical session")
class TablesWorldTests(TestCase):
    def test_live_restart_changes_the_ball_in_pixels_and_keeps_the_body(self):
        import numpy as np
        with Room("tables", dual=True, continuous=True, velocity=True, audio_channels=2) as room:
            start = room.drive().state
        pair = []
        for side in ("a", "b"):
            with Room(resume=place(start, side), dual=True, continuous=True, effort=True, muscles=True) as room:
                first = room.drive()
                self.assertIn("muscles", first.state["servo"])
                self.assertEqual(first.state["audio_channels"], 2)
                self.assertTrue(on_table(first.state, side))
                self.assertNotIn("tables", first.senses.body)
                self.assertNotIn("ball", first.senses.body)
                pair.append(first)
        self.assertEqual(pair[0].senses.body, pair[1].senses.body)
        for eye in ("left", "right"):
            left, right = (getattr(f.senses, eye) for f in pair)
            self.assertFalse(np.array_equal(left, right))
