"""Drive protocol. All inputs below are local to the measuring apparatus."""
from dataclasses import fields
from io import BytesIO
import json
import math
import os
from pathlib import Path
import time
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np

from world.room_link import DriveHistory, Observation, PORTS, Room, SENSES, SHAPE, SUBSTEPS


def packet(seq, integral=None, tail=b"", blocks=1):
    state = {"pose": [9, 8, 7], "depth": 42}
    if integral is not None:
        state["servo"] = dict(speed=[0.] * len(PORTS), intent=[0.] * len(PORTS), integral=integral)
    pcm = np.arange(2205 * blocks, dtype="<i2").tobytes()
    header = [seq, [0.] * len(SENSES), 1, 1, len(pcm), state, "private"]
    return (json.dumps(header) + "\n").encode() + bytes(2 * math.prod(SHAPE)) + b"ab" + pcm + tail


def link(data):
    with patch("world.room_link.installation", return_value=(None, None)):
        room = Room()
    room.conn, room.stream = Mock(), BytesIO(data)
    return room


class HistoryTests(TestCase):
    def test_legacy_optics_and_invalid_calibration(self):
        room = link(packet(1) + packet(2).replace(b'"depth": 42', b'"fov_deg": 120'))
        room.startup["fov_deg"] = 150.
        room.step()
        self.assertEqual(room.fov_deg, 90.)
        with self.assertRaisesRegex(ValueError, "calibration"):
            room.step()
        for bad in (-1, 180., float("nan"), True):
            with self.assertRaises(ValueError):
                Room(fov_deg=bad)

    def test_godot_log_is_private_and_cleaned_after_failed_start(self):
        logs = []

        def launch(args, **kwargs):
            engine_args = args[:args.index("--")]
            log = Path(engine_args[engine_args.index("--log-file") + 1])
            self.assertTrue(log.is_absolute())
            log.write_text("startup", encoding="utf-8")
            logs.append(log)
            return Mock(returncode=1, poll=Mock(return_value=1))

        with (patch("world.room_link.installation", return_value=(Path.cwd(), "godot")),
              patch("world.room_link.socket.socket") as socket,
              patch("world.room_link.subprocess.Popen", launch)):
            socket.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 8000)
            for visitor in (False, True):
                with self.assertRaisesRegex(RuntimeError, "Godot"):
                    with Room(visitor=visitor):
                        self.fail("unexpected connection")
                self.assertFalse(logs[-1].parent.exists())
        self.assertNotEqual(*logs)

    def test_header_and_binary_tail_stay_aligned_across_frames(self):
        ticks = 2 * SUBSTEPS
        rows = np.arange(ticks * 18, dtype="<f4").reshape(ticks, 18) / 256
        rows[1, :8] *= -1
        rows[2, 8:10] = (7.5, -1.2)  # car speed and spin can exceed one
        rows[3, -1] = 1.1
        data = packet(1, dict(ticks=ticks, previous_ticks=7), rows.tobytes(), 2)
        data += packet(2, dict(ticks=6, previous_ticks=0), rows[:6].tobytes())
        room = link(data)
        first = room.drive(dict.fromkeys(PORTS, .5))
        self.assertEqual(first.views, (b"a", b"b"))
        self.assertEqual(first.senses.pcm[-1], 4409 / 32768)
        h = first.history
        self.assertEqual((h.ticks, h.previous_ticks), (ticks, 7))
        self.assertEqual({f.name for f in fields(DriveHistory)},
                         {"drive", "body", "previous_ticks", "loads", "force", "power"})
        self.assertIsNone(h.loads)
        self.assertIsNone(h.force)
        self.assertIsNone(h.power)
        self.assertEqual({f.name for f in fields(Observation)}, {"left", "right", "body", "pcm"})
        np.testing.assert_array_equal(h.drive, rows[:, :8])
        np.testing.assert_array_equal(h.body, rows[:, 8:])
        self.assertFalse(h.drive.flags.writeable or h.body.flags.writeable)
        second = room.drive(dict.fromkeys(PORTS, -.2))
        self.assertEqual((second.history.ticks, second.history.previous_ticks), (6, 0))
        self.assertEqual(room.stream.read(), b"")
        a, b = [json.loads(c.args[0]) for c in room.conn.sendall.call_args_list]
        self.assertIs(a["history"], True)
        self.assertNotIn("history", b)

    def test_old_drive_and_raw_step_without_binary_tail(self):
        old = link(packet(1, {"ticks": 6}) + packet(2, {"ticks": 6}))
        self.assertIsNone(old.drive().history)
        self.assertIsNone(old.drive().history)
        raw = link(packet(1))
        self.assertIsNone(raw.step().history)
        self.assertNotIn("history", json.loads(raw.conn.sendall.call_args.args[0]))

    def test_boundary_and_block_length(self):
        for previous in (-1, 7, 1.5, True, None):
            with self.subTest(previous=previous), self.assertRaises(ValueError):
                link(packet(1, dict(ticks=6, previous_ticks=previous))).drive()
        for ticks in (0, 6.0, 7, 12, 1000000000):
            with self.subTest(ticks=ticks), self.assertRaises(ValueError):
                link(packet(1, dict(ticks=ticks, previous_ticks=0))).drive()
        with self.assertRaises(ConnectionError):
            link(packet(1, dict(ticks=6, previous_ticks=6), bytes(6 * 18 * 4 - 1))).drive()

    def test_reject_invalid_measurements(self):
        for column, bad in ((0, 1.1), (7, -1.1), (2, np.nan), (9, np.inf),
                            (15, 1.1), (16, -.1), (17, -.1)):
            rows = np.zeros((6, 18), dtype="<f4")
            rows[3, column] = bad
            with self.subTest(column=column), self.assertRaises(ValueError):
                link(packet(1, dict(ticks=6, previous_ticks=6), rows.tobytes())).drive()

    def test_invalid_intervention_does_not_send_a_command(self):
        room = link(b"")
        for gain in ({"unknown": 0}, {"turn": -.1}, {"lift": 1.01}, {"reach": np.nan}):
            with self.subTest(gain=gain), self.assertRaises(ValueError):
                room.drive(transmission=gain)
        room.conn.sendall.assert_not_called()
        with self.assertRaisesRegex(ValueError, "transmission"):
            link(packet(1, {"ticks": 6})).drive(transmission={"turn": 0})


@skipUnless(os.environ.get("BADDLE_TEST_ROOM") == "1", "needs Godot and a graphical session")
class HistoryPhysicsTests(TestCase):
    def test_contact_history_has_individual_ticks_even_when_the_header_holds_the_peak(self):
        with Room("home") as room:
            goal = dict(zip(PORTS, room.drive().state["servo"]["intent"]))
            decreasing = False
            for grip, reach in [(1., .65), (-1., -.5)]:
                goal.update(grip=grip, reach=reach)
                for i in range(8):
                    frame = room.drive(goal if i == 0 else None)
                    pressure = frame.history.body[:, SENSES.index("touch")]
                    self.assertAlmostEqual(frame.senses.body["touch"], float(pressure.max()), places=6)
                    decreasing |= bool((np.diff(pressure) < 0).any())
            self.assertTrue(decreasing)

    def test_disconnect_changes_motion_downstream_of_the_motor_copy(self):
        with Room("park") as room:
            goal = dict(zip(PORTS, room.drive().state["servo"]["intent"]))
            goal.update(drive=.6, turn=.4)
            cut = room.drive(goal, transmission={"drive": 0.})
            for h in (cut.history, room.drive().history):
                self.assertTrue(np.all(h.drive[:, 0] > 0))
                np.testing.assert_array_equal(h.body[:, 0], 0.)
                np.testing.assert_allclose(h.body[:, 1], h.drive[:, 1], atol=1e-6)
            free = room.drive(transmission={}).history
            self.assertEqual(free.previous_ticks, free.ticks)
            np.testing.assert_allclose(free.body[:, 0], free.drive[:, 0], atol=1e-6)

    def test_pause_and_reversal_preserve_both_sides_of_the_signal_change(self):
        with Room("park", continuous=True) as room:
            initial = room.drive()
            goal = dict(zip(PORTS, initial.state["servo"]["intent"]))
            self.assertEqual(initial.history.previous_ticks, initial.history.ticks)
            goal["drive"] = .6
            start = room.drive(goal)
            time.sleep(.6)
            goal["drive"] = -.6
            changed = room.drive(goal)
            h = changed.history
            boundary = h.previous_ticks
            self.assertGreater(boundary, SUBSTEPS)
            self.assertLess(boundary, h.ticks)
            self.assertEqual(h.ticks, changed.state["ticks"] - start.state["ticks"])
            self.assertEqual(changed.senses.pcm.size, 2205 * h.ticks // SUBSTEPS)
            self.assertGreater(h.drive[boundary-1, 0], 0.)
            self.assertGreaterEqual(h.drive[boundary-1, 0], h.drive[boundary-2, 0])
            self.assertLess(h.drive[boundary, 0], h.drive[boundary-1, 0])
            servo = changed.state["servo"]
            np.testing.assert_allclose(h.drive.sum(axis=0, dtype=float), servo["integral"]["pull"], atol=1e-5)
            np.testing.assert_allclose(h.drive[-SUBSTEPS:], servo["stroke"], atol=1e-6)
            np.testing.assert_allclose(h.body[-1, :-2], list(changed.senses.body.values())[:-2], atol=1e-6)
            following = room.drive().history
            self.assertEqual(following.previous_ticks, following.ticks)
