"""Live observer fixtures without a running world."""
import json
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from scripts.live_session import _exposure, _progress
from world.room import RoomBody
from world.room_link import DriveHistory, LOAD_SENSES


class LiveSessionTests(TestCase):
    def test_progress_uses_cradle_origin_only_for_cradle(self):
        state = dict(pose=[1, 0, .25], cradle=dict(progress_z=1.2))
        start = [1, 0, -.5]
        self.assertEqual(_progress("cradle", state, start), 1.2)
        self.assertEqual(_progress("home", state, start), -.75)
        del state["cradle"]
        self.assertEqual(_progress("cradle", state, start), .75)

    def test_exposure_keeps_contacts_at_physics_resolution_and_separates_commands(self):
        body = RoomBody(SimpleNamespace(vision=SimpleNamespace(eye=np.radians([4, -8]))))
        body.steps, body.elapsed = 3, .3
        body.last_motor_effort = {"room.pan": -.8, "eye.pan": .01}
        body.last_expectation_effect = {"room.pan": .002, "eye.pan": 2e-9}
        state = dict(spawn="cradle", ticks=18, pose=[0, 0, 1], yaw=0, head=np.radians([-20, -.5, 0]),
                     hand=[.25, .7, 0], left_hand=[-.25, .8, 0], cradle=dict(gate1_gap=.3, gate2_gap=.1))
        senses = np.zeros((6, len(body.senses)), np.float32)
        senses[:, body.senses.index("touch")] = [.5, .25, 0, .5, 0, 0]
        senses[:, body.senses.index("left_touch")] = .5
        drive = np.zeros((6, len(body.ports)), np.float32)
        drive[2:, body.ports.index("pan")] = .75
        history = DriveHistory(drive, senses, 2, np.zeros((6, len(LOAD_SENSES))), drive / 2, np.zeros(6))
        sample = SimpleNamespace(state=state, history=history)
        row = _exposure(sample, body, dict(touch=0, left_touch=.5), .45, 1.95)
        row = json.loads(json.dumps(row, allow_nan=False))
        self.assertEqual(row["contacts"]["touch"], dict(pressure=[.5, .25, 0, .5, 0, 0],
                                                      onset_ticks=[13, 16], held=False))
        self.assertEqual(row["contacts"]["left_touch"]["onset_ticks"], [])
        self.assertTrue(row["contacts"]["left_touch"]["held"])
        self.assertEqual((row["sim_s"], row["wall_s"], row["previous_ticks"]), (.3, .45, 2))
        self.assertEqual((row["gate1_gap"], row["gate2_gap"]), (.3, .1))
        np.testing.assert_allclose(row["neck_deg"], [.5, -20])
        np.testing.assert_allclose(row["gaze_deg"], [4, -8])
        self.assertEqual(row["left_hand"], state["left_hand"])
        self.assertEqual(row["applied"]["room.pan"], .5)
        self.assertEqual(row["force"]["room.pan"], .25)
        self.assertEqual(row["next_action"], body.last_motor_effort)
        self.assertEqual(row["expectation_effect"], body.last_expectation_effect)
        initial = _exposure(sample, body, None, .45, 1.95)
        self.assertEqual(initial["contacts"]["touch"]["onset_ticks"], [16])
