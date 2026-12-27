"""The web observer reads a single projection without stimulating the runtime."""
from base64 import b64decode
from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from api.app import app
from house.runtime import Runtime
from house.substrate import Substrate
from memory.field import BeliefCore
from memory.hippocampus import Hippocampus


class MindObserverTests(TestCase):
    def setUp(self):
        self.bc = BeliefCore(n_units=256, k_bonds=16)
        with patch.object(Substrate, "fresh", return_value=Substrate(Hippocampus(), self.bc)), \
                patch.object(Runtime, "_apply_runtime_config_file"):
            self.rt = Runtime(auto_load=False)
        self.client = app.test_client()
        self.bc.H.fill_(1.)
        self.rt.imagery.imprint("bright", self.bc.H, np.full((32, 32, 3), 255, np.uint8), full_frame=True)

    def read(self):
        with patch("api.routes.sensors.get_runtime", return_value=self.rt):
            response = self.client.get("/api/mind/expectation")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.cache_control.no_store)
        sample = response.get_json()
        kind, encoded = sample.pop("image").split(",", 1)
        self.assertEqual(kind, "data:image/jpeg;base64")
        jpeg = b64decode(encoded, validate=True)
        with Image.open(BytesIO(jpeg)) as image:
            self.assertEqual((image.format, image.size), ("JPEG", (192, 192)))
            pixels = np.asarray(image)
        return sample, pixels

    def test_silence_cannot_fall_back_to_the_active_field(self):
        self.assertTrue(self.rt.imagery.imagine(self.bc.H).any())
        values, pixels = self.read()
        self.assertFalse(pixels.any())
        self.assertEqual(values, dict(rms=None, heat=None, confirmed_energy=0.))

    def test_measurements_use_the_residual_without_rescaling_or_consuming_it(self):
        bc, v1 = self.bc, self.rt.imagery
        pattern = bc.H.clone()
        pattern[::2] *= -1
        green = np.zeros((32, 32, 3), dtype=np.uint8)
        green[:, :, 1] = 255
        v1.imprint("other", pattern, green, full_frame=True)
        bc._pending = bc.H + .25 * pattern
        bc._absorbed = bc.H.clone()
        bc._heat = bc.H.real.new_tensor(.125)
        bc.confirmed_energy = bc.H.real.new_tensor(1.5)
        original = (bc.H, bc._pending, bc._absorbed, v1.M_vis)
        before = [v.clone() for v in original]
        with patch.object(bc, "feel", side_effect=AssertionError("observer generated input")):
            for _ in range(2):
                values, pixels = self.read()
                self.assertEqual(values, dict(rms=.25, heat=.125, confirmed_energy=1.5))
                self.assertGreater(pixels[:, :, 1].min(), 250)
                self.assertLess(pixels[:, :, 0].max(), 5)
        for ref, actual in zip(before, (bc.H, bc._pending, bc._absorbed, v1.M_vis), strict=True):
            torch.testing.assert_close(ref, actual, rtol=0., atol=0.)
        self.assertEqual(bc.lived_to, 0.)
        bc._absorbed = bc._pending.clone()
        values, pixels = self.read()
        self.assertEqual(values["rms"], 0.)
        self.assertFalse(pixels.any())

    def test_both_observer_tabs_offer_the_same_readings(self):
        html = self.client.get("/").get_data(as_text=True)
        self.assertEqual(html.count("data-expectation-image"), 2)
        for field in ("rms", "heat", "confirmed_energy"):
            self.assertEqual(html.count(f'data-expectation-value="{field}"'), 2)
        self.assertIn("Нормировка меняет яркость", html)
