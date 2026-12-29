"""Passive mechanics, current before loading, and interoception."""
import json
import os
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from world.room import RoomRun
from world.room_link import DUAL_PORTS, Room


class EffortUnitsTests(TestCase):
    @patch("world.room_link.installation", return_value=(None, None))
    def test_only_new_lives_default_to_effort(self, _):
        with patch("world.room.Terminal"), patch("world.room.RoomBody"):
            for snapshot, kwargs, effort in (
                (None, {}, True), (None, {"velocity": False}, False),
                (None, {"velocity": True}, False), ({"arms": 2}, {}, False),
                ({"servo": {"effort": True}}, {}, True),
                ({"servo": {"velocity": True}}, {}, False),
                ({"servo": {"effort": True}}, {"velocity": False}, False),
            ):
                rt = SimpleNamespace(world_state={"physics": snapshot} if snapshot else None)
                run = RoomRun(rt, **kwargs)
                self.assertIs(run.room.effort, effort)
        self.assertFalse(Room(dual=True).effort)
        for options in (dict(effort=1), dict(effort=True, velocity=True),
                        dict(resume={"servo": {"effort": "no"}})):
            with self.assertRaises(ValueError):
                Room(**options)


@skipUnless(os.environ.get("BADDLE_TEST_ROOM") == "1", "needs Godot and a graphical session")
class EffortBodyTests(TestCase):
    def test_pacing_changes_wall_time_only(self):
        first = []
        for rate in (60, 20):
            with Room("park", dual=True, continuous=True, effort=True, wall_hz=rate) as room:
                active = dict.fromkeys(DUAL_PORTS, .22)
                frame = room.drive(active)
                self.assertEqual(frame.state["wall_hz"], rate)
                self.assertEqual(frame.history.ticks, 6)
                self.assertEqual(len(frame.senses.pcm), 2205)
                first.append(frame.history.body)
        np.testing.assert_allclose(*first, atol=1e-5)

    def test_gravity_loaded_equilibrium_holding_and_disconnection(self):
        # No image, object location or contact heuristic controls this fixture.
        with Room("park", dual=True, effort=True) as room:
            first = room.drive()
            self.assertTrue(first.state["servo"]["effort"])
            self.assertFalse(first.history.drive.any())
            self.assertLess(first.state["servo"]["speed"][5], 0.)
            self.assertLess(first.state["servo"]["speed"][3], 0.)
            for _ in range(70):
                free = room.drive()
            s = free.senses.body
            self.assertAlmostEqual(s["tilt"], -0.26 / 1.32, delta=.005)
            self.assertAlmostEqual(s["pan"], 0., delta=.002)
            for prefix, sign in (("", 1.), ("left_", -1.)):
                self.assertAlmostEqual(s[prefix+"slide"]*.72, .22*sign, delta=.003)
                self.assertAlmostEqual(s[prefix+"lift"]*1.48, .68, delta=.005)
                self.assertAlmostEqual(s[prefix+"reach"]*1.19, .42, delta=.003)
                self.assertAlmostEqual(s[prefix+"grip"], 0., delta=.001)
            bias = dict.fromkeys(DUAL_PORTS, 0.)
            bias.update(lift=.4, pan=.35, left_grip=.65)
            moving = room.drive(bias)
            snapshot = json.loads(json.dumps(moving.state))
            following = room.drive()
            for _ in range(44):
                held = room.drive()
            self.assertAlmostEqual(held.senses.body["pan"], .35, delta=.005)
            self.assertAlmostEqual(held.senses.body["left_grip"], .65, delta=.005)
            self.assertGreater(held.senses.body["lift"]-s["lift"], .20)
            self.assertAlmostEqual(held.senses.body["left_lift"], s["left_lift"], delta=.003)
            self.assertLess(max(map(abs, held.state["servo"]["speed"])), .005)
            self.assertTrue(np.allclose(held.history.drive, list(bias.values())))
            # The lead is cut downstream of the copy. The same nonzero
            # excitation now coexists with a passively returning arm.
            cut = room.drive(transmission={"lift": 0.})
            self.assertLess(cut.state["servo"]["speed"][5], 0.)
            for _ in range(44):
                dropped = room.drive()
            np.testing.assert_allclose(dropped.history.drive, held.history.drive)
            self.assertAlmostEqual(dropped.senses.body["lift"], s["lift"], delta=.002)
            self.assertAlmostEqual(dropped.senses.body["pan"], .35, delta=.005)
            # Positive control for the external observer. Can the same body
            # physically bring both wrists into view under a sustained load?
            from scripts.table_observer import stereo, to_local
            load = dict.fromkeys(DUAL_PORTS, 0.)
            load.update(lift=.62, left_lift=.62, reach=.75, left_reach=.75, tilt=-.55)
            room.drive(load, transmission={})
            for _ in range(42):
                raised = room.drive()
            b = raised.senses.body
            head = np.array([[-1.4 * b["pan"], 1.32 * b["tilt"]]])
            for name in ("hand", "left_hand"):
                loc = np.array([[to_local(raised.state["pose"], raised.state["yaw"], raised.state[name])]])
                self.assertTrue(bool(stereo(loc, head)[0].any()))
        with Room(dual=True, resume=snapshot) as room:
            self.assertTrue(room.effort)
            replay = room.drive()
            np.testing.assert_allclose(replay.history.body, following.history.body, atol=2e-4)
            np.testing.assert_allclose(replay.history.drive, following.history.drive)
