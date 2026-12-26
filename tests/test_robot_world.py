"""Lockstep checks of the two-arm Godot body through the production socket."""
import json
import math
import os
from unittest import TestCase, skipUnless

import numpy as np

from world.room_link import DUAL_PORTS, DUAL_SENSES, PORTS, SENSES, SUBSTEPS, Room


@skipUnless(os.environ.get("BADDLE_TEST_ROOM") == "1", "needs Godot and a graphical session")
class RobotWorldTests(TestCase):
    def check_reach(self, frame):
        """Check all six encoder readings against each shoulder and the final world pose."""
        state = frame.state
        c, s = math.cos(state["yaw"]), math.sin(state["yaw"])
        for prefix, side in (("", 1), ("left_", -1)):
            indices = [DUAL_SENSES.index(prefix + k) for k in ("slide", "lift", "reach")]
            local = frame.history.body[:, indices] * [.72, 1.48, -1.19]
            shoulder = [.22 * side, .93, -.08]
            self.assertLessEqual(np.linalg.norm(local - shoulder, axis=1).max(), .38 + .36 + 1e-4)
            dx, dy, dz = np.subtract(state[prefix + "hand"], state["pose"])
            np.testing.assert_allclose(local[-1], [c*dx - s*dz, dy, s*dx + c*dz], atol=1e-4)
            np.testing.assert_allclose(local[-1], state[prefix + "target"], atol=1e-4)

    def test_left_drive_and_mid_motion_reload_keep_the_right_hand_at_rest(self):
        with Room("park", dual=True) as room:
            idle = room.drive()
            self.assertEqual(idle.state["arms"], 2)
            self.assertEqual(tuple(idle.senses.body), DUAL_SENSES)
            goal = dict(zip(DUAL_PORTS, idle.state["servo"]["intent"], strict=True))
            goal.update(left_slide=-1., left_lift=1., left_reach=1., left_grip=1.)
            moving = room.drive(goal)
            self.assertEqual(moving.history.previous_ticks, 0)
            self.assertEqual(moving.history.drive.shape, (SUBSTEPS, len(DUAL_PORTS)))
            self.assertEqual(moving.history.body.shape, (SUBSTEPS, len(DUAL_SENSES)))
            self.assertTrue(np.all(moving.history.drive[:, len(PORTS):] * [-1, 1, 1, 1] > 0))
            saved = json.loads(json.dumps(moving.state))
            following = room.drive()
            frames = [moving, following] + [room.drive() for _ in range(6)]
            for frame in frames:
                self.check_reach(frame)
                np.testing.assert_allclose(frame.history.drive, frame.state["servo"]["stroke"], atol=1e-6)
                np.testing.assert_allclose(frame.history.drive[:, :len(PORTS)], 0., atol=1e-4)
                np.testing.assert_allclose(frame.state["hand"], idle.state["hand"], atol=1e-4, rtol=0)
                self.assertEqual(frame.senses.body["grip"], 0.)
            last = frames[-1]
            self.assertGreater(last.senses.body["left_grip"], .8)
            self.assertGreater(math.dist(last.state["left_target"], [-.22, .93, -.08]), .73)

        with Room(resume=saved, dual=True) as room:
            replay = room.drive()
        self.assertEqual(replay.state["ticks"], following.state["ticks"])
        self.assertEqual(replay.history.previous_ticks, SUBSTEPS)
        np.testing.assert_allclose(replay.history.drive, following.history.drive, atol=2e-4)
        np.testing.assert_allclose(replay.history.body, following.history.body, atol=2e-4)
        self.check_reach(replay)

    def test_migrate_extended_legacy_pose_without_losing_servo_channels(self):
        with Room("park") as room:
            idle = room.drive()
            self.assertEqual(tuple(idle.senses.body), SENSES)
            goal = dict(zip(PORTS, idle.state["servo"]["intent"], strict=True))
            room.drive(dict(goal, reach=1.))
            for _ in range(8):
                extended = room.drive()
        legacy = json.loads(json.dumps(extended.state))
        legacy.pop("arms", None)  # Before the arm count was recorded.
        self.assertGreater(math.dist(legacy["target"], [.22, .93, -.08]), .9)
        with Room(resume=legacy, dual=True) as room:
            upgraded = room.drive()
        self.check_reach(upgraded)
        self.assertEqual(upgraded.state["arms"], 2)
        np.testing.assert_allclose(upgraded.state["servo"]["intent"][:len(PORTS)], legacy["servo"]["intent"])
        np.testing.assert_allclose(upgraded.history.drive[:, len(PORTS):], 0., atol=1e-4)
        self.assertEqual(upgraded.state["left_held"], -1)
        with self.assertRaisesRegex(ValueError, "dual=True"):
            Room(resume=upgraded.state, dual=False)

    def test_left_palm_operates_the_radio_only_on_fresh_contact(self):
        with Room("home", dual=True) as room:
            state = room.step().state
        # Place the open left palm 48 mm short of the real power button.
        # The right palm is clear of the tabletop and never receives a command.
        state.update(pose=[-.445, 0., 1.15], yaw=0.,
                     hand=[-.195, 1.03, .65], target=[.25, 1.03, -.5],
                     left_hand=[-.695, .9, .46], left_target=[-.25, .9, -.69])
        with Room(resume=state, dual=True) as room:
            before = room.step()
            self.assertFalse(before.state["radio"])
            self.assertEqual(before.senses.body["left_touch"], 0.)
            for _ in range(2):
                down = room.step(left_reach=1.)
                self.assertTrue(down.state["radio"])
                self.assertGreater(down.senses.body["left_touch"], 0.)
                self.assertEqual(down.senses.body["touch"], 0.)
                np.testing.assert_allclose(down.state["hand"], before.state["hand"], atol=1e-4)
            released = room.step(left_reach=-1.)
            self.assertTrue(released.state["radio"])
            self.assertEqual(released.senses.body["left_touch"], 0.)
            room.step(left_reach=1.)
            self.assertFalse(room.step(left_reach=1.).state["radio"])
