"""Baddle World contract, external-only memory, motor feedback and optional renderer."""
from dataclasses import fields
from io import BytesIO
import json
import os
import time
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
from PIL import Image

from world.rewind import Rewind
from world.room import RoomBody
from world.room_link import command, DT, Observation, PORTS, DUAL_PORTS, Room, SENSES, SHAPE, SUBSTEPS


def jpg(level):
    buf = BytesIO()
    Image.new("RGB", (128, 72), (level, 0, 0)).save(buf, "JPEG")
    return buf.getvalue()


class RoomTests(TestCase):
    def test_anatomy_is_the_entire_contract(self):
        self.assertEqual({f.name for f in fields(Observation)}, {"left", "right", "body", "pcm"})
        self.assertEqual(json.loads(command({"turn": -1})), [0, -1, 0, 0, 0, 0, 0, 0])
        for bad in [{"object": 1}, {"lift": 1.01}, {"pan": float("nan")}, {"reach": float("inf")}]:
            with self.assertRaises(ValueError):
                command(bad)

    def test_local_two_frame_confirmation_and_eviction(self):
        a, b = jpg(0), jpg(200)
        history = Rewind(capacity=4)
        for n, v in enumerate([a, b, a, b, b, b], 1):
            history.push(n, (v, a))
        self.assertEqual(history.limits(), (3, 6))
        self.assertEqual(history.history(0, 0, 0), [5])
        self.assertEqual(history.history(1, 1, 1), [])
        self.assertIsNone(history.jpeg(1, 2))
        self.assertEqual(history.jpeg(0, 6), b)
        self.assertEqual(history.jpeg(1, 6), a)

    def test_observer_api(self):
        from api.app import app
        rt = SimpleNamespace(drive_run=SimpleNamespace(rewind=Rewind()))
        a, b = jpg(0), jpg(170)
        for n, v in enumerate([a, b, b], 1):
            rt.drive_run.rewind.push(n, (v, a), {"seq": n})
        with patch("api.routes.sensors.get_runtime", return_value=rt):
            with app.test_client() as client:
                api = "/api/sim/rewind/"
                self.assertEqual(client.get(api + "0/3.jpg").data, b)
                self.assertEqual(client.get(api + "1/3.jpg").data, a)
                self.assertEqual(client.get(api + "2/1.jpg").status_code, 404)
                self.assertEqual(client.get(api + "0/0.jpg").status_code, 404)
                self.assertEqual(client.get(api + "body/2").json["telemetry"], {"seq": 2})
                self.assertEqual(client.get(api + "0/history?x=0&y=1").json["changes"], [3])
                html = client.get(api + "archive").data
                saved = json.loads(html.split(b'id="rw-record">')[1].split(b"</script>")[0])
                self.assertEqual(len(saved["frames"]), 3)
                self.assertEqual(saved["frames"][2]["telemetry"], {"seq": 3})
                self.assertIn(0, saved["frames"][2]["changes"][0])
                self.assertEqual(saved["frames"][2]["changes"][1], [])
                for query in ("", "?x=-1&y=0", "?x=nan&y=0", "?x=1&y=2"):
                    self.assertEqual(client.get(api + "0/history" + query).status_code, 400)

    def test_body_observes_every_tick_without_reward_or_credit_across_sleep(self):
        from house.runtime import Runtime
        from world.room_link import DriveHistory

        rt = Runtime(auto_load=False)
        learner = RoomBody(rt)
        bc = rt.substrate.belief_core
        tick = np.zeros((12, len(SENSES)))
        tick[:, :2] = .2
        tick[1:4, -2] = .9
        tick[6, -1] = .8
        history = DriveHistory(np.full((12, len(PORTS)), .1), tick, 6)
        obs = Observation(np.zeros(SHAPE, np.uint8), np.zeros(SHAPE, np.uint8),
                          dict.fromkeys(SENSES, 0.), np.zeros(4410, np.float32))
        with patch.object(rt, "motor_step", side_effect=AssertionError("invented reward")), \
                patch.object(rt, "see", return_value={"paired": True}) as see, \
                patch.object(learner.ear, "listen", return_value=([], [])) as hear:
            action, paired = learner.respond(obs, history)
            self.assertEqual(set(action), set(PORTS))
            self.assertTrue(paired)
            self.assertIs(see.call_args.args[0], obs.left)
            self.assertIs(see.call_args.args[1], obs.right)
            self.assertIs(hear.call_args.args[0], obs.pcm)
            self.assertIsNone(bc.MM)
            self.assertEqual(learner.touches, 1)
            self.assertAlmostEqual(learner.elapsed, .2)
            self.assertAlmostEqual(rt.body.yaw_sum, .2 * 1.6 * .2)
            tick[:, 0] = .75
            with patch.object(bc, "motor_return", wraps=bc.motor_return) as correction, \
                    patch.object(bc, "motor_advance", wraps=bc.motor_advance) as advance, \
                    patch.object(bc, "motor_flow", wraps=bc.motor_flow) as flow:
                learner.respond(obs, history)
                # Two windows of physical integration, one visual comparison.
                self.assertEqual(correction.call_args.args[-1], .1)
                self.assertAlmostEqual(sum(call.args[1] for call in advance.call_args_list), .2)
                flow.assert_called_once_with(learner.channels)
            self.assertEqual(learner.updates, 1)
            self.assertGreater(learner.comparison["observed"], 0.)
            self.assertGreater(float(bc.MM.norm()), 0.)
            rt.sleep(60.)
            learner.respond(obs, history)
            self.assertEqual(learner.updates, 1)
            self.assertIsNone(learner.comparison)


@skipUnless(os.environ.get("BADDLE_TEST_ROOM") == "1", "needs Godot and a graphical session")
class PhysicsTests(TestCase):
    def test_one_intention_survives_silence_and_brakes_on_new_input(self):
        with Room("park", continuous=True) as room:
            initial = room.drive()
            goal = dict(zip(PORTS, initial.state["servo"]["intent"]))
            goal.update(drive=.55, slide=.68)
            first = room.drive(goal)
            time.sleep(1.5)  # the learner is absent and no packets are sent
            held = room.drive()
            self.assertGreater(held.state["ticks"] - first.state["ticks"], 48)
            integral = held.state["servo"]["integral"]
            self.assertEqual(integral["ticks"], held.state["ticks"] - first.state["ticks"])
            self.assertEqual(held.senses.pcm.size, 2205 * integral["ticks"] // SUBSTEPS)
            self.assertAlmostEqual(integral["pull"][0], integral["speed"], delta=.001)
            self.assertAlmostEqual(integral["speed"] / 60, held.state["route"] - first.state["route"], delta=.001)
            self.assertEqual(len(held.state["servo"]["stroke"]), SUBSTEPS)
            self.assertGreater(held.state["route"] - first.state["route"], .35)
            self.assertAlmostEqual(held.senses.body["speed"], .55, delta=.01)
            self.assertAlmostEqual(held.senses.body["slide"] * .72, .05+.68*.67, delta=.01)
            goal["drive"] = 0.
            braking = room.drive(goal)
            self.assertGreater(braking.senses.body["speed"], .1)
            time.sleep(1.3)
            stopped = room.drive()
            self.assertAlmostEqual(stopped.senses.body["speed"], 0., delta=.01)
            self.assertAlmostEqual(stopped.senses.body["slide"], held.senses.body["slide"], delta=.01)

    def test_resume_preserves_an_accelerating_joint(self):
        with Room("park") as room:
            initial = room.drive()
            goal = dict(zip(PORTS, initial.state["servo"]["intent"]))
            goal.update(turn=.55, slide=-.55)
            moving = room.drive(goal).state
            scheduled = room.drive()
        with Room(resume=moving) as room:
            continued = room.drive()
            np.testing.assert_allclose(continued.state["servo"]["stroke"],
                                       scheduled.state["servo"]["stroke"], atol=2e-4)
            self.assertAlmostEqual(scheduled.senses.body["slide"], continued.senses.body["slide"], delta=1e-4)

    def test_server_session_and_archive(self):
        from api.app import app
        from house.runtime import Runtime
        rt = Runtime(auto_load=False)
        with patch("api.routes.sensors.get_runtime", return_value=rt), app.test_client() as client:
            url = "/api/sim/"
            self.assertIn(b'id="src-room"', client.get("/").data)
            reply = client.post(url + "drive/start", json={"source": "room"})
            self.assertEqual(reply.json["mode"], "room")
            try:
                deadline = time.monotonic() + 60
                while rt.drive_run.is_alive() and rt.drive_run.frames < 4 and time.monotonic() < deadline:
                    time.sleep(.1)
                state = client.get(url + "drive/state").json
                self.assertIsNone(state["error"], rt.drive_run.error_tb)
                self.assertEqual(state["pace"], "realtime")
                self.assertEqual(state["stats"]["target_hz"], 60)
                self.assertTrue(1 <= state["stats"]["wall_hz"] <= 60)
                self.assertEqual(state["stats"]["ticks"], SUBSTEPS)
                self.assertAlmostEqual(state["stats"]["interval_s"], state["stats"]["ticks"] / 60)
                self.assertAlmostEqual(state["stats"]["body_s"], state["stats"]["substrate_s"])
                self.assertTrue(state["paired"])
                self.assertGreaterEqual(state["range"][1], 4)
                self.assertEqual(client.get(url + "drive/frame.jpg").mimetype, "image/jpeg")
            finally:
                stopped = client.post(url + "drive/stop").json
            self.assertFalse(stopped["running"])
            self.assertIsNotNone(rt.drive_run.room.proc.poll())
            first = client.get(url + "rewind/body/1").json["telemetry"]
            self.assertEqual(first["wall_hz"], 60)
            self.assertTrue(first["recognized"])
            self.assertEqual(first["command_id"], 0)
            # All exposures arrive even when the host has to slow down.
            overloaded = first["overloaded"]
            for seq in range(2, state["range"][1] + 1):
                sample = client.get(url + f"rewind/body/{seq}").json["telemetry"]
                if not overloaded:
                    self.assertEqual(sample["wall_hz"], 60)
                overloaded |= sample["overloaded"]
                self.assertEqual(sample["ticks"], SUBSTEPS)
                self.assertEqual(sample["recognitions"], seq)
                self.assertAlmostEqual(sample["body_s"], seq * DT)
                self.assertAlmostEqual(sample["substrate_s"], seq * DT)
            self.assertEqual(first["motors"], dict.fromkeys(DUAL_PORTS, 0.))
            self.assertEqual(first["ticks"], SUBSTEPS)
            self.assertIn("servo", rt.world_state["physics"])
            self.assertEqual(set(client.get(url + "rewind/body/2").json["telemetry"]["motors"]), set(DUAL_PORTS))
            self.assertEqual(client.get(url + "rewind/1/1.jpg").mimetype, "image/jpeg")
            self.assertIn(b'id="rw-record"', client.get(url + "rewind/archive").data)

    def test_grasp_release_and_stereo(self):
        with Room() as room:
            initial = room.step()
            self.assertEqual(initial.senses.left.shape, SHAPE)
            self.assertGreater(initial.senses.left.std(), 10)
            self.assertFalse(np.array_equal(initial.senses.left, initial.senses.right))
            self.assertEqual(set(initial.senses.body), set(SENSES))
            self.assertFalse(np.any(initial.senses.pcm))
            self.assertNotEqual(*initial.views)
            for _ in range(4):
                sample = room.step(grip=1, reach=.52)
            self.assertGreater(sample.senses.body["touch"], .5)
            for _ in range(4):
                sample = room.step(lift=.9)
            self.assertGreater(sample.senses.body["lift"], initial.senses.body["lift"] + .15)
            self.assertGreater(sample.senses.body["touch"], .5)
            for _ in range(5):
                sample = room.step(grip=-1)
            self.assertEqual(sample.senses.body["touch"], 0)
            self.assertNotEqual(sample.views[1], initial.views[1])

    def test_switch_changes_sound(self):
        with Room() as room:
            for _ in range(3):
                room.step(reach=-1)
            for _ in range(10):
                room.step(slide=-1)
            for _ in range(4):
                room.step(reach=1)
            samples = np.concatenate([room.step().senses.pcm for _ in range(10)])
            self.assertGreater(samples.std(), .001)
