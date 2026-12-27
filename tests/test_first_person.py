"""Read-only decoding. No world coordinates, labels or motor calls."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch

from memory.core import MotionReturn
from memory.crystal import SKIN
from memory.field import BeliefCore
from scripts.first_person import Electrodes, FirstPerson, comparison, export
from world.room import RoomBody
from world.room_link import DriveHistory, LOAD_SENSES, Observation


class FirstPersonTests(TestCase):
    def test_load_display_uses_actual_polarities_and_preserves_physical_ticks(self):
        bc = BeliefCore(n_units=512, k_bonds=16)
        rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        rt = SimpleNamespace(_clock=0., substrate=SimpleNamespace(belief_core=bc),
                             imagery=SimpleNamespace(imagine=lambda _: rgb),
                             gaze=SimpleNamespace(jump=0., retinal_overlap=None, spatial_overlap=None),
                             vision=SimpleNamespace(_current=None, _sight=SimpleNamespace(gaze=(0., 0.), verge=0.)))
        body = RoomBody(rt, dual=True, effort=True)
        reader = FirstPerson(body)
        self.assertEqual(reader.loads, LOAD_SENSES)
        contact = bc.medium.wire(bc._z(body.phases["wheel_pull", -1]), SKIN)
        self.assertAlmostEqual(reader.contacts.read(contact)["components"]["wheel_pull"], -1., places=4)
        loads = np.linspace(-.9, .9, 6*len(LOAD_SENSES)).reshape(6, -1)
        for channels in (None, loads):
            h = DriveHistory(np.zeros((6, 12)), np.zeros((6, 15)), 0, channels)
            reader.record(body, Observation(rgb, rgb, {}, np.zeros(8)), h, {}, None, "free")
        self.assertIsNone(reader.rows[0]["loads"])
        self.assertEqual(reader.rows[1]["loads"]["left_wheel_load"], loads[-1, LOAD_SENSES.index("left_wheel_load")])
        np.testing.assert_array_equal(reader.rows[1]["load_history"], loads)
        self.assertIsNone(bc.MM)

    def test_signed_components_with_nonorthogonal_modes_and_unrelated_activity(self):
        a, b, c, d, unknown = torch.eye(5, dtype=torch.complex64)
        basis = torch.stack([a, b, a+c, d])
        reader = Electrodes(basis, ["one", "two"])
        wave = a + 3*b + 2*(a+c) + 4j*d + 5*unknown
        original = wave.clone()
        sample = reader.read(wave)
        self.assertAlmostEqual(sample["components"]["one"], 2., places=5)
        self.assertAlmostEqual(sample["components"]["two"], -2., places=5)
        self.assertAlmostEqual(sample["fraction"], 22/63, places=5)
        torch.testing.assert_close(original, wave, atol=0., rtol=0.)
        self.assertIsNone(reader.read(wave*0)["fraction"])
        self.assertIsNone(reader.read(None))

    def test_forecast_error_compares_same_two_signals_before_learning(self):
        a = torch.ones(16, dtype=torch.complex64)
        self.assertIsNone(comparison(None))
        self.assertEqual(comparison(MotionReturn(a, a, a))["error"], 0.)
        self.assertEqual(comparison(MotionReturn(a, -a, a*0))["error"], 4.)

    def test_export_escapes_inline_json(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "experience.json"
            path.write_text(json.dumps([{"field":"</script><script>"}]))
            export(path)
            page = path.with_suffix(".html").read_text(encoding="utf-8")
            self.assertNotIn("</script><script>", page)
            self.assertNotIn("/*RECORDING*/", page)
            self.assertIn('id="contact"', page)
