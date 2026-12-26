"""The scripts below are probes of the apparatus. No commands from these fixtures enter RoomRun."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from world.kiosk import Kiosk
from world.rewind import Rewind
from world.room_link import Room, SENSES, SITES


class CityTests(TestCase):
    def test_camera_handover_is_not_a_change(self):
        from io import BytesIO
        from PIL import Image

        log = Rewind()
        for n, level in enumerate([0, 150, 150, 0, 0, 170, 170], 1):
            buf = BytesIO()
            Image.new("RGB", (128, 72), (level, 0, 0)).save(buf, "JPEG")
            log.push(n, (buf.getvalue(),) * 2, {"region": "home" if n <= 3 else "1,0"})
        self.assertEqual(log.history(0, .5, .5), [7])
        self.assertEqual(log.history(0, .5, .5, seq=2), [3])
        self.assertEqual(log.history(1, .5, .5, seq=4), [7])
        self.assertEqual(log.history(1, .5, .5, seq=99), [])

    def test_bad_sources_cannot_stop_a_running_world(self):
        from api.app import app
        rt = SimpleNamespace(drive_run=SimpleNamespace(is_alive=lambda: True))
        with patch("api.routes.sensors.get_runtime", return_value=rt), app.test_client() as client:
            for bad in [{"source": "fake"}, {"source": "world", "spawn": "../../.."}]:
                reply = client.post("/api/sim/drive/start", json={**bad, "restart": True})
                self.assertEqual(reply.status_code, 400)
            html = client.get("/").data.decode()
            for site in SITES:
                self.assertIn(f'value="{site}"', html)

    def test_lookup_is_text_only_rate_limited_and_does_not_follow_redirects(self):
        with patch("world.kiosk.HTTPSConnection") as connect:
            kiosk = Kiosk()
            for query in ["", "http://x", "А"*19, "ЛЁД\n"]:
                self.assertEqual(kiosk.lookup(query), "Введите слово")
            connect.assert_not_called()
            response = connect.return_value.getresponse.return_value.__enter__.return_value
            response.status = 200
            response.read.return_value = json.dumps({"query": {"pages": [{"extract": "Текст\nиз книги"}]}})
            self.assertEqual(kiosk.lookup("ЛЁД"), "Текст из книги")
            self.assertIn("Подождите", kiosk.lookup("ЛЁД"))
            connect.assert_called_once_with("ru.wikipedia.org", timeout=2)
            response.status = 302
            self.assertEqual(Kiosk().lookup("СОН"), "Сеть недоступна")
            self.assertEqual(connect.call_count, 2)

    def test_branch_is_immutable_and_load_does_not_switch_autosave_target(self):
        from api.app import app
        from house.runtime import Runtime

        with TemporaryDirectory() as tmp, app.test_client() as client:
            path = Path(tmp) / "life.baddle"
            rt = Runtime(auto_load=False, data_path=path)
            api = "/api/sim/world/"
            with patch("api.routes.sensors.get_runtime", return_value=rt):
                self.assertEqual(client.post(api+"branches").status_code, 409)
                rt.world_state = {"physics": {"ticks": 36}}
                name = client.post(api+"branches").json["name"]
                self.assertEqual(client.get(api+"branches").json["names"], [name])
                rt.world_state = {"physics": {"ticks": 72}}
                self.assertEqual(client.post(api+"restore", json={"name": "../life"}).status_code, 404)
                rt.drive_run = SimpleNamespace(is_alive=lambda: True)
                self.assertEqual(client.post(api+"restore", json={"name": name}).status_code, 409)
                rt.drive_run = None
                restored = client.post(api+"restore", json={"name": name}).json
                self.assertTrue(restored["ok"], restored)
                self.assertEqual(rt.world_state["physics"]["ticks"], 36)
                self.assertEqual(rt.data_path, path)
                self.assertFalse(path.exists())
                self.assertIn(restored["backup"], client.get(api+"branches").json["names"])
                self.assertTrue(rt.save()["ok"])
                self.assertTrue(path.exists())
                backup = client.post(api+"restore", json={"name": restored["backup"]})
                self.assertTrue(backup.json["ok"])
                self.assertEqual(rt.world_state["physics"]["ticks"], 72)


def apply(room, steps, **commands):
    for _ in range(steps):
        frame = room.step(**commands)
    return frame


@skipUnless(os.environ.get("BADDLE_TEST_ROOM") == "1", "needs Godot and a graphical session")
class CityPhysicsTests(TestCase):
    def test_night_consolidates_once_and_continues(self):
        from house.runtime import Runtime
        from world.room import RoomRun

        rt = Runtime(auto_load=False)
        with Room("night") as scene:
            sunset = scene.step().state
        # Put the clock two samples before 23:00, leaving all motors to the learner.
        sunset.update(ticks=38988, hour=22.996)
        rt.world_state = dict(physics=sunset, nights=0, baseline=0., error=1.,
                              rng=rt.substrate.belief_core._motor_rng.bit_generator.state)
        active = RoomRun(rt)
        with patch.object(rt, "sleep", wraps=rt.sleep) as consolidate:
            active.start()
            try:
                deadline = time.monotonic()+75
                while active.is_alive() and active.frames < 6 and time.monotonic() < deadline:
                    time.sleep(.03)
            finally:
                active.stop(10)
            self.assertFalse(active.error, active.error_tb)
            self.assertGreaterEqual(active.frames, 6)
            self.assertEqual(consolidate.call_count, 1)
            self.assertEqual(active.stats["nights"], 1)

    def test_monitor_can_replay_the_robots_own_view(self):
        with Room("screen") as room:
            self.assertEqual(apply(room, 10, pan=.05).state["review"], 0)
            replay = apply(room, 6, reach=1)
            self.assertGreaterEqual(replay.state["review"], 10)
            self.assertGreater(replay.state["playhead"], 0)
            self.assertEqual(apply(room, 16, reach=-1).state["review"], 0)

    def test_door_connects_to_street(self):
        with Room("home") as room:
            self.assertEqual(room.step().state["zone"], "home")
            opened = apply(room, 19, drive=-1)
            self.assertGreater(opened.state["door"], .9)
            outside = apply(room, 32, drive=-1)
            self.assertEqual(outside.state["zone"], "street")
            self.assertGreater(outside.state["pose"][2], 5.8)
            self.assertLess(outside.state["door"], .1)
            self.assertEqual(set(outside.senses.body), set(SENSES))

    def test_car_requires_contact_moves_and_can_be_restored_and_exited(self):
        with Room("garage") as room:
            self.assertFalse(room.step(grip=1).state["in_car"])
            self.assertTrue(apply(room, 9, grip=1, reach=.67).state["in_car"])
            driven = apply(room, 20, drive=.94)
            self.assertEqual(driven.state["zone"], "street")
            self.assertGreater(driven.state["distance"], 6)
            self.assertGreater(driven.senses.pcm.std(), .001)
        with Room(resume=driven.state) as room:
            after = room.step()
            self.assertTrue(after.state["in_car"])
            self.assertGreater(after.state["distance"], driven.state["distance"])
            self.assertEqual(after.state["ticks"], driven.state["ticks"] + 6)
        with Room("track") as room:
            self.assertEqual(room.step().state["zone"], "track")
            self.assertFalse(apply(room, 8, grip=-1).state["in_car"])

    def test_car_latch_opens_with_maintained_equilibrium(self):
        from world.room_link import PORTS
        with Room("track") as room:
            neutral = room.drive()
            for _ in range(9):
                self.assertTrue(room.drive().state["in_car"])
            goal = dict(zip(PORTS, neutral.state["servo"]["intent"]))
            goal["grip"] = -1.
            room.drive(goal)
            for _ in range(16):
                after = room.drive()
            self.assertFalse(after.state["in_car"])

    def test_library_page_and_voice(self):
        with Room("library") as room:
            self.assertEqual(room.step().state["page"], 0)
            apply(room, 4, lift=-1)
            apply(room, 4, slide=.87)
            sample = apply(room, 6, reach=1)
            self.assertEqual(sample.state["page"], 1)
            self.assertGreater(sample.state["read"], 0)
            audio = np.concatenate([room.step().senses.pcm for _ in range(7)])
            self.assertGreater(audio.std(), .001)
            self.assertFalse(sample.query)

    def test_scale_switch_and_drawer(self):
        with Room("lab") as room:
            self.assertEqual(apply(room, 3).state["weight"], 150)
            room.step(lift=.93)
            apply(room, 6, grip=1, reach=1)
            lifted = apply(room, 6, lift=1)
            self.assertGreaterEqual(lifted.state["held"], 0)
            self.assertEqual(lifted.state["weight"], 0)
        with Room("school") as room:
            self.assertFalse(room.step().state["lamp"])
            apply(room, 5, reach=-1)
            apply(room, 8, slide=1)
            self.assertTrue(apply(room, 6, reach=1).state["lamp"])
        with Room("workshop") as room:
            self.assertEqual(room.step().state["drawer"], 0)
            apply(room, 5, lift=-.62)
            apply(room, 7, reach=1)
            self.assertGreater(apply(room, 12, drive=-.8, reach=-1).state["drawer"], .8)

    def test_night_and_park(self):
        with Room("night") as room:
            sample = room.step()
            self.assertTrue(sample.state["hour"] > 21)
            self.assertTrue(sample.senses.left.std() > 5)
        with Room("park") as room:
            sample = room.step()
            self.assertEqual(sample.state["zone"], "park")
            self.assertNotEqual(sample.views[0], apply(room, 4).views[0])
