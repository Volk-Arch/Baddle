"""End-to-end organism tests for Baddle-Zero (Runtime + Vision + Cochlea + Chat-to-Sound + Flask UI + Godot)."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
from unittest import TestCase, skipUnless

import numpy as np

from house.runtime import Runtime
from speech import mouth
from world.room import RoomBody
from world.room_link import Room


class BaddleZeroOrganismTests(TestCase):
    def test_01_audio_and_vision_roundtrip_with_baddle_save_load(self):
        rt = Runtime(auto_load=False, n=512, k=16, seed=19)
        # Feed a 0.3 s pure tone + textured RGB image
        t = np.linspace(0.0, 0.3, int(0.3 * 22050), endpoint=False, dtype=np.float32)
        tone = 0.4 * np.sin(2.0 * np.pi * 660.0 * t)
        res_a = rt.hear_audio(tone, sr=22050, source="test")
        self.assertGreater(res_a["frames"], 10)
        self.assertEqual(rt.cortex.traces, 1)

        rng = np.random.default_rng(3)
        img = rng.integers(30, 220, (96, 128, 3), dtype=np.uint8)
        res_v = rt.see(img, img, {"fov_deg": 90.0, "toe": 0.0}, dt=0.1)
        self.assertTrue(res_v["paired"])
        self.assertGreater(float(rt.core.W_tot.norm().item()), 0.0)

        # Sleep consolidates W into deep Benna-Fusi layers
        rt.sleep(7200.0)
        self.assertGreater(float(rt.core.W[1:].norm().item()), float(rt.core.W[0].norm().item()))

        # Binary .baddle save & load into a fresh Runtime
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "zero.baddle"
            sv = rt.save(path)
            self.assertTrue(sv["ok"], sv)
            rt2 = Runtime(auto_load=False, n=512, k=16, seed=19)
            ld = rt2.load(path)
            self.assertTrue(ld["ok"], ld)
            self.assertAlmostEqual(float(rt2.core.W_tot.norm().item()), float(rt.core.W_tot.norm().item()), places=2)
            self.assertEqual(rt2.cortex.traces, 1)

    @skipUnless(mouth.available(), "needs Piper TTS")
    def test_02_chat_text_to_sound_to_zerocore_to_raw_wave_audio(self):
        rt = Runtime(auto_load=False, n=512, k=16, seed=21)
        note, audio_b64 = rt.chat("Привет, малыш.")
        self.assertIn("волна", note)
        self.assertGreater(len(audio_b64), 1000)
        self.assertGreater(float(rt.core.W_tot.norm().item()), 0.0)
        self.assertEqual(len(rt.turns), 2)

    def test_03_flask_api_routes_without_llm(self):
        os.environ["BADDLE_AUTO_LOAD"] = "0"
        from api.app import app

        with app.test_client() as client:
            r_idx = client.get("/")
            self.assertEqual(r_idx.status_code, 200)
            r_st = client.get("/api/mind/state").get_json()
            self.assertTrue(r_st["ok"])
            self.assertIn("w_mass", r_st)
            r_exp = client.get("/api/mind/expectation").get_json()
            self.assertIn("image", r_exp)
            self.assertEqual(client.get("/api/mind/crystal.jpg").status_code, 200)
            self.assertEqual(client.get("/api/mind/imagery.jpg").status_code, 200)
            self.assertEqual(client.get("/api/sim/drive/state").status_code, 200)
            if mouth.available():
                r_chat = client.post("/api/chat", json={"text": "море шумит"}).get_json()
                self.assertEqual(r_chat["speech_mode"], "wave")
                self.assertGreater(len(r_chat["audio"]), 1000)
                self.assertEqual(client.post("/api/voice/wave_audio").status_code, 200)

    @skipUnless(os.environ.get("BADDLE_TEST_ROOM") == "1", "needs Godot and Baddle_World")
    def test_04_live_godot_cradle_autonomous_exploration_on_zerocore(self):
        rt = Runtime(auto_load=False, n=1024, k=32, seed=42)
        body = RoomBody(rt, dual=True, effort=True, explore=True)
        with Room("cradle", dual=True, continuous=True, effort=True, muscles=True,
                  audio_channels=2, wall_hz=None) as room:
            cmd = None
            gaze = []
            for _ in range(35):
                frame = room.drive(cmd)
                cmd, paired = body.respond(frame.senses, frame.history)
                self.assertTrue(paired)
                self.assertEqual(body.last_pcm.shape[1], 2)
                self.assertIsNotNone(frame.history.force)
                gaze.append(rt.vision.eye)
            self.assertGreater(float(np.ptp(gaze, axis=0).max()), 0.)
            self.assertAlmostEqual(rt.core.lived_to, body.elapsed)
            self.assertEqual(rt.core.steps, body.steps)
            self.assertGreater(body.steps, 30)
            self.assertGreater(float(rt.core.W_tot.norm().item()), 0.0)
            self.assertGreater(float(frame.state["route"]), 0.05)
