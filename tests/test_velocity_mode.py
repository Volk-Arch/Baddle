"""Drive mode negotiation, independent of the renderer and the substrate."""
from io import BytesIO
import json
import math
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from world.room import RoomRun
from world.room_link import PORTS, SENSES, SHAPE, SUBSTEPS, Room


def packet(seq, **flags):
    servo = dict(intent=[0.] * len(PORTS), speed=[0.] * len(PORTS), **flags,
                 integral=dict(ticks=SUBSTEPS, previous_ticks=0))
    header = [seq, [0.] * len(SENSES), 1, 1, 4410, dict(servo=servo), ""]
    size = 2 * math.prod(SHAPE) + 2 + 4410 + SUBSTEPS * (len(PORTS) + len(SENSES)) * 4
    return (json.dumps(header) + "\n").encode() + bytes(size)


@patch("world.room_link.installation", return_value=(None, None))
class VelocityModeTests(TestCase):
    def test_lesson_can_isolate_servo_mode_without_changing_the_body(self, _):
        from scripts.mentor_life import Lesson
        with patch("world.room.Terminal"), patch("world.room.RoomBody"):
            for speed in (True, False):
                lesson = Lesson(SimpleNamespace(world_state=None), None, 900, None, None, None,
                                continuous=False, velocity=speed)
                self.assertIs(lesson.room.velocity, speed)
                self.assertEqual(len(lesson.room.ports), 12)
                self.assertEqual(lesson.duration, 900)

    def test_velocity_requires_explicit_selection_or_a_velocity_snapshot(self, _):
        old = {"physics": {"servo": {}}}
        new = {"physics": {"servo": {"velocity": True}}}
        with patch("world.room.Terminal"), patch("world.room.RoomBody"):
            for saved, options, expected in (
                (None, {}, False), (None, {"velocity": True}, True),
                (old, {}, False), (new, {}, True), (old, {"spawn": "park"}, False),
                (old, {"velocity": True}, True), (new, {"velocity": False}, False),
            ):
                run = RoomRun(SimpleNamespace(world_state=saved), **options)
                self.assertIs(run.room.velocity, expected)
        self.assertFalse(Room().velocity)
        self.assertFalse(Room(resume=old["physics"]).velocity)
        self.assertTrue(Room(resume=new["physics"]).velocity)

    def test_velocity_is_negotiated_once_and_checked_across_frames(self, _):
        room = Room(velocity=True)
        room.conn = Mock()
        room.stream = BytesIO(packet(1, velocity=True) + packet(2, velocity=True) + packet(3))
        room.drive(dict.fromkeys(PORTS, .1))
        room.drive()
        first, second = [json.loads(call.args[0]) for call in room.conn.sendall.call_args_list]
        self.assertIs(first["velocity"], True)
        self.assertEqual(second, {"intent": None})
        with self.assertRaisesRegex(ValueError, "Baddle_World"):
            room.drive()

    def test_no_silent_reinterpretation_of_units(self, _):
        for mode in (1, "off", []):
            with self.assertRaises(ValueError):
                Room(velocity=mode)
            with self.assertRaises(ValueError):
                Room(resume={"servo": {"velocity": mode}})
        room = Room(resume={"servo": {"velocity": True}}, velocity=False)
        room.conn = Mock()
        room.stream = BytesIO(packet(1, velocity=True))
        with self.assertRaisesRegex(ValueError, "Baddle_World"):
            room.drive()
        self.assertIs(json.loads(room.conn.sendall.call_args.args[0])["velocity"], False)
