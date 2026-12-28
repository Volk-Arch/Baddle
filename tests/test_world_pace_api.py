"""Check the city launch contract without starting Godot or loading a saved life."""
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from api.app import app
from world.room_link import PHYSICS_HZ


class WorldPaceApiTests(TestCase):
    def setUp(self):
        self.rt = SimpleNamespace(drive_run=None)
        self.client = app.test_client()
        mocks = ExitStack()
        self.addCleanup(mocks.close)
        mocks.enter_context(patch("api.routes.sensors.get_runtime", return_value=self.rt))
        self.room = mocks.enter_context(patch("world.room.RoomRun", autospec=True))

    def start(self, **body):
        return self.client.post("/api/sim/drive/start", json=body)

    def test_default_is_continuous_at_physics_rate(self):
        for source in ("world", "room"):
            with self.subTest(source=source):
                self.room.reset_mock()
                reply = self.start(source=source)
                self.assertEqual(reply.status_code, 200)
                self.assertEqual(reply.json, {"ok": True, "mode": "room", "pace": "realtime"})
                self.room.assert_called_once_with(self.rt, spawn="continue", fork=False,
                                                  continuous=True, wall_hz=PHYSICS_HZ)
                self.room.return_value.start.assert_called_once_with()

    def test_explicit_pace_for_scene_and_branch(self):
        for pace, continuous, hz in (("realtime", True, PHYSICS_HZ),
                                     ("adaptive", True, None),
                                     ("lockstep", False, PHYSICS_HZ)):
            for source, spawn, fork in (("world", "track", False), ("room", "continue", True)):
                with self.subTest(source=source, pace=pace):
                    self.room.reset_mock()
                    reply = self.start(source=source, spawn=spawn, fork=fork, pace=pace, restart=True)
                    self.assertEqual(reply.status_code, 200)
                    self.assertEqual(reply.json["pace"], pace)
                    self.room.assert_called_once_with(self.rt, spawn=spawn, fork=fork,
                                                      continuous=continuous, wall_hz=hz)
                    self.room.return_value.start.assert_called_once_with()

    def test_invalid_pace_preserves_running_session(self):
        existing = self.rt.drive_run = Mock()
        existing.is_alive.return_value = True
        for source in ("world", "room"):
            for pace in ("", "fast", "REALTIME", None, False, 60, [], {}):
                with self.subTest(source=source, pace=pace):
                    reply = self.start(source=source, pace=pace, restart=True)
                    self.assertEqual(reply.status_code, 400)
                    self.assertFalse(reply.json["ok"])
                    self.assertIn("pace", reply.json["error"])
        existing.stop.assert_not_called()
        self.room.assert_not_called()

    def test_no_restart_does_not_claim_a_change_of_pace(self):
        existing = self.rt.drive_run = Mock()
        existing.is_alive.return_value = True
        reply = self.start(source="world", pace="adaptive")
        self.assertEqual(reply.json, {"ok": True, "already_running": True})
        existing.stop.assert_not_called()
        self.room.assert_not_called()
