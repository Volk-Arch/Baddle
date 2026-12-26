"""The observer can replay the actual sound without affecting the learner."""
from base64 import b64decode
from io import BytesIO
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

from api.rewind_export import export_html
from world.rewind import Rewind


def record(html):
    return json.loads(html.split(b'id="rw-record">')[1].split(b"</script>")[0])


class RewindAudio(TestCase):
    def setUp(self):
        image = BytesIO()
        Image.new("RGB", (80, 45)).save(image, "JPEG")
        self.views = (image.getvalue(),) * 2
        self.log = Rewind(capacity=3)

    def test_pcm16_round_trip_without_gain_or_variable_interval_truncation(self):
        for i, length in enumerate((2205, 6615), start=7):
            raw = np.arange(length, dtype="<i2")
            raw[:3] = [-32768, 32767, -1]
            samples = raw.astype(np.float32) / 32768.
            self.log.push(i, self.views, pcm=samples)
            samples.fill(0)
            self.assertEqual(self.log.exposure(i).pcm, raw.tobytes())
        self.assertTrue(self.log.has_audio())
        data = record(b"".join(export_html(self.log.snapshot())))
        self.assertEqual(data["audioRate"], 22050)
        self.assertEqual([b64decode(f["pcm"]) for f in data["frames"]], [f.pcm for f in self.log.snapshot()])
        self.assertNotIn("audioRate", record(b"".join(export_html(self.log.snapshot(), single=True))))

    def test_silent_legacy_frames_and_eviction(self):
        self.log.push(1, self.views, pcm=np.zeros(2205))
        for seq in range(2, 5):
            self.log.push(seq, self.views)
        self.assertFalse(self.log.has_audio())
        data = record(b"".join(export_html(self.log.snapshot())))
        self.assertNotIn("audioRate", data)
        self.assertTrue(all("pcm" not in f for f in data["frames"]))

    def test_observer_audio_range_matches_html(self):
        from api.app import app
        run = SimpleNamespace(rewind=self.log, state=lambda: {"mode": "room"}, is_alive=lambda: True, stop=lambda: None)
        self.log.push(4, self.views, pcm=np.ones(3))
        self.log.push(5, self.views)
        self.log.push(6, self.views, pcm=np.array([-.5, .25]))
        api = "/api/sim/rewind/"
        with patch("api.routes.sensors.get_runtime", return_value=SimpleNamespace(drive_run=run)), app.test_client() as client:
            self.assertTrue(client.get("/api/sim/drive/state").json["has_audio"])
            self.assertTrue(client.post("/api/sim/drive/stop").json["has_audio"])
            response = client.get(api + "audio/4/6")
            self.assertEqual(response.headers["Cache-Control"], "no-store")
            self.assertEqual(response.json["audioRate"], 22050)
            self.assertEqual(response.json["pcm"], [f.get("pcm") for f in record(client.get(api + "archive").data)["frames"]])
            self.assertIsNone(response.json["pcm"][1])
            self.assertEqual(b64decode(response.json["pcm"][0]), b"\xff\x7f"*3)
            self.assertEqual(b64decode(client.get(api + "audio/6/6").json["pcm"][0]), b"\x00\xc0\x00\x20")
            self.assertEqual(client.get(api + "audio/6/4").status_code, 400)
            for clip in ("3/5", "5/5", "4/7"):
                self.assertEqual(client.get(api + "audio/" + clip).status_code, 404)
