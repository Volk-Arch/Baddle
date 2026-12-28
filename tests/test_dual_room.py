"""Two-arm wire format and transduction, without launching a world."""
from io import BytesIO
import json
import math
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch

from body.self_motion import Body
from body.vestibular import Vestibular
from memory.field import BeliefCore
from world.room import RoomBody, RoomRun, telemetry
from world.room_link import (DT, DUAL_PORTS, DUAL_SENSES, PHYSICS_HZ, PORTS, SENSES, SHAPE, SUBSTEPS,
                             DriveHistory, Observation, Room, command)


def link(data):
    with patch("world.room_link.installation", return_value=(None, None)):
        room = Room(dual=True)
    room.conn, room.stream = Mock(), BytesIO(data)
    return room


def packet(seq, rows):
    servo = dict(intent=[0.] * 12, speed=[0.] * 12, integral=dict(ticks=SUBSTEPS, previous_ticks=2))
    header = [seq, rows[-1, 12:].tolist(), 1, 1, 4410, dict(arms=2, servo=servo), ""]
    return ((json.dumps(header) + "\n").encode() + bytes(2 * math.prod(SHAPE)) +
            b"ab" + bytes(4410) + rows.tobytes())


class DualWireTests(TestCase):
    def test_grasp_identifiers_stay_on_observer_side(self):
        senses = Observation(None, None, dict.fromkeys(DUAL_SENSES, 0.), None)
        state = dict(zone="home", region="home", hour=10, pose=[0,0,0], yaw=0,
                     in_car=False, route=0, hits=0, distance=0, held=0, left_held=1)
        stats = telemetry(SimpleNamespace(state=state, senses=senses), {})
        self.assertEqual((stats["held"], stats["left_held"]), (0,1))
        self.assertEqual(tuple(senses.body), DUAL_SENSES)

    def test_raw_step_has_independent_hand_controls(self):
        header = [1, [0.] * 14 + [.6], 1, 1, 4410, {"arms": 2}, ""]
        room = link((json.dumps(header) + "\n").encode() + bytes(2 * math.prod(SHAPE) + 2 + 4410))
        frame = room.step(slide=.5, left_slide=-.75)
        self.assertEqual((frame.senses.body["touch"], frame.senses.body["left_touch"]), (0., .6))
        msg = json.loads(room.conn.sendall.call_args.args[0])
        self.assertEqual((msg["motors"][4], msg["motors"][8]), (.5, -.75))
        self.assertNotIn("history", msg)
        self.assertIsNone(frame.history)

    def test_motor_order_and_two_consecutive_binary_tails(self):
        left = ("left_slide", "left_lift", "left_reach", "left_grip")
        self.assertEqual(DUAL_PORTS, PORTS + left)
        self.assertEqual(DUAL_SENSES, SENSES + left + ("left_touch",))
        self.assertEqual(json.loads(command({"left_grip": .75}, dual=True)), [0.] * 11 + [.75])
        with self.assertRaises(ValueError):
            command({"left_grip": .75})
        rows = np.arange(SUBSTEPS * 27, dtype="<f4").reshape(SUBSTEPS, 27) / 256
        rows[:, 8] *= -1
        room = link(packet(1, rows) + packet(2, rows[::-1]))
        first = room.drive(dict.fromkeys(DUAL_PORTS, .5), transmission={"left_grip": 0.})
        second = room.drive()
        self.assertEqual(first.history.previous_ticks, 2)
        np.testing.assert_array_equal(first.history.drive, rows[:, :12])
        np.testing.assert_array_equal(second.history.body, rows[::-1, 12:])
        self.assertEqual(first.senses.body["left_touch"], rows[-1, -1])
        self.assertEqual(room.stream.read(), b"")
        a, b = [json.loads(c.args[0]) for c in room.conn.sendall.call_args_list]
        self.assertEqual(a["arms"], 2)
        self.assertEqual(a["transmission"], [1.] * 11 + [0.])
        self.assertEqual(a["intent"], [.5] * 12)
        self.assertEqual(b, {"intent": None})

    def test_old_world_or_incomplete_motor_copy_cannot_drop_an_arm(self):
        legacy = [1, [0.] * 10, 1, 1, 4410, {}, ""]
        with self.assertRaisesRegex(ValueError, "Baddle_World"):
            link(json.dumps(legacy).encode()).drive()
        room = link(b"")
        with self.assertRaises(ValueError):
            room.drive(dict.fromkeys(PORTS, .5))
        room.conn.sendall.assert_not_called()
        for n, m in [(8, 15), (12, 10), (11, 15)]:
            with self.assertRaises(ValueError):
                DriveHistory(np.zeros((6, n)), np.zeros((6, m)), 0)
        for key, x in [("left_touch", -.1), ("left_grip", 1.1)]:
            samples = np.zeros((6, 15))
            samples[3, DUAL_SENSES.index(key)] = x
            with self.assertRaisesRegex(ValueError, key):
                DriveHistory(np.zeros((6, 12)), samples, 0)


class DualBodyTests(TestCase):
    def setUp(self):
        bc = self.bc = BeliefCore(n_units=512, k_bonds=16)
        self.rt = SimpleNamespace(substrate=SimpleNamespace(belief_core=bc), _clock=0., world_state=None,
                                  body=Body(), vestibular=Vestibular(bc.seed, bc.n))

    def test_adding_left_receptors_preserves_phases_strength_and_existing_mm_response(self):
        old = RoomBody(self.rt)
        stroke = np.linspace(-.5, .5, len(PORTS))
        m, _ = self.bc.motor_echo(old.channels, stroke)
        self.bc.motor_return(m, self.bc._z(old.phases["touch", 1]), DT)
        before = self.bc.motor_echo(old.channels, stroke)
        self.assertGreater(float(before[1].norm()), 0.)
        dual = RoomBody(self.rt, dual=True)
        self.assertEqual(dual.strength, old.strength)
        for key, phase in old.phases.items():
            np.testing.assert_array_equal(dual.phases[key], phase)
        self.assertFalse(np.array_equal(dual.phases["left_touch", 1], dual.phases["touch", 1]))
        after = self.bc.motor_echo(dual.channels, np.pad(stroke, (0, 4)))
        for a, b in zip(before, after):
            torch.testing.assert_close(a, b)

    def test_left_only_motor_copy_and_independent_contact_edges(self):
        def live(dt):
            self.rt._clock += dt
            self.bc.live_to(self.rt._clock)

        self.rt.live = live
        self.rt.gaze = SimpleNamespace(eye=(.2, -.1))
        self.rt.see = Mock(return_value={"paired": True})
        self.rt.hear_stream = Mock()
        dual = RoomBody(self.rt, dual=True)
        obs = Observation(None, None, dict.fromkeys(DUAL_SENSES, 0.), None)
        with self.assertRaises(ValueError):
            RoomBody(self.rt).respond(obs)
        with self.assertRaises(ValueError):
            dual.respond(obs, DriveHistory(np.zeros((6, 8)), np.zeros((6, 10)), 0))
        drive, skin = np.zeros((6, 12)), np.zeros((6, 15))
        # Resting hands already report their height before the first movement.
        skin[:, [DUAL_SENSES.index(k) for k in ("lift", "left_lift")]] = .6
        dual.respond(obs, DriveHistory(drive, skin, 0))
        drive[:, DUAL_PORTS.index("left_reach")] = .7
        skin[:, DUAL_SENSES.index("left_reach")] = .9
        skin[:, DUAL_SENSES.index("touch")] = .7
        skin[[0, 1, 5], DUAL_SENSES.index("left_touch")] = .8
        with patch.object(self.bc, "feel", wraps=self.bc.feel) as feel:
            action, _ = dual.respond(obs, DriveHistory(drive, skin, 0))
        keys = {c.args[0] for c in feel.call_args_list}
        self.assertIn("тело:room.eye_x.1", keys)
        self.assertIn("тело:room.eye_y.-1", keys)
        self.assertIn("тело:room.left_reach.1", keys)
        self.assertIn("тело:room.left_touch.1", keys)
        self.assertIn("тело:room.touch.1", keys)
        self.assertEqual(tuple(action), DUAL_PORTS)
        self.assertEqual((dual.touches, dual.updates), (3, 1))
        self.assertGreater(float(self.bc.MM.norm()), 0.)

    def test_fresh_run_selection_and_saved_anatomy(self):
        with patch("world.room_link.installation", return_value=(None, None)), patch("world.room.Terminal"):
            for saved, options, ports in [
                (None, {}, DUAL_PORTS),
                ({"physics": {}}, {}, PORTS),
                ({"physics": {"arms": 2}}, {}, DUAL_PORTS),
                ({"physics": {}}, {"spawn": "park"}, DUAL_PORTS),
                (None, {"dual": False}, PORTS),
                ({"physics": {}}, {"dual": True}, DUAL_PORTS),
            ]:
                self.rt.world_state = saved
                run = RoomRun(self.rt, **options)
                self.assertTrue(run.room.startup["continuous"])
                self.assertEqual(run.room.wall_hz, PHYSICS_HZ)
                self.assertEqual(run.state()["pace"], "realtime")
                self.assertEqual(run.room.ports, ports)
                self.assertEqual(run.learner.ports, ports)
                self.assertEqual(run.room.senses, run.learner.senses)
            with self.assertRaisesRegex(ValueError, "dual=True"):
                Room(resume={"arms": 2})
