"""The silent observer has only one camera and no motor feedback."""
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from memory.field import BeliefCore
from scripts import rewind_watch as replay


def jpeg(rgb):
    with BytesIO() as stream:
        Image.fromarray(rgb).save(stream, "JPEG")
        return stream.getvalue()


class RewindWatchTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.archive = Path(folder.name)
        self.index = self.archive / "timeline.jsonl"
        self.views = self.archive / "views.bin"
        rng = np.random.default_rng(81)
        with self.index.open("w", encoding="utf-8") as log, self.views.open("wb") as images:
            for n in range(6):
                rgb = rng.integers(0, 256, (12, 20, 3), dtype=np.uint8).repeat(9, 0).repeat(9, 1)
                gray = np.full(rgb.shape[:2], n * 30, dtype=np.uint8)
                parts = (jpeg(rgb), jpeg(gray), b"not a camera frame")
                row = dict(offset=images.tell(), sizes=list(map(len, parts)), elapsed=99-n,
                           stats={"motors": {"drive": 1}, "reward": 1}, events={"held": n})
                log.write(json.dumps(row) + "\n")
                images.writelines(parts)

    def test_second_camera_in_reverse_has_only_rgb_and_a_fixed_clock(self):
        spans = replay.clip(self.archive, 1, 2, 3)
        rt = Mock()
        rt.substrate.belief_core = BeliefCore(512, k_bonds=16)
        with patch.object(replay, "Runtime", return_value=rt) as make:
            replay.trial(replay.pixels(self.archive, reversed(spans)))
        make.assert_called_once_with(auto_load=False)
        self.assertEqual(rt.see.call_count, 3)
        for i, call in enumerate(rt.see.call_args_list):
            rgb, right, law, dt = call.args
            self.assertEqual(rgb.shape, (108, 180, 3))
            self.assertEqual(rgb.dtype, np.uint8)
            self.assertTrue((rgb == (3-i)*30).all())
            self.assertIsNone(right)
            self.assertEqual(dt, replay.DT)
            self.assertAlmostEqual(law["t"], (i+1)*dt)
        rt.motor_step.assert_not_called()
        rt.hear_stream.assert_not_called()
        rt.feel.assert_not_called()
        rt.save.assert_not_called()

    def test_deleting_all_telemetry_leaves_the_same_pixels(self):
        spans = replay.clip(self.archive, 0, 1, 6)
        original = list(replay.pixels(self.archive, spans))
        rows = [json.loads(line) for line in self.index.read_text(encoding="utf-8").splitlines()]
        with self.index.open("w", encoding="utf-8") as log:
            for row in rows:
                log.write(json.dumps({key: row[key] for key in ("offset", "sizes")}) + "\n")
        index = replay.clip(self.archive, 0, 1, 6)
        np.testing.assert_array_equal(original, list(replay.pixels(self.archive, index)))

    def test_unintended_motor_write_is_detected_even_if_later_erased(self):
        rt = Mock()
        core = rt.substrate.belief_core = BeliefCore(512, k_bonds=16)
        core.MM = core.ME.clone()
        with patch.object(replay, "Runtime", return_value=rt), \
                patch.object(replay.RoomBody, "watch") as show:
            show.side_effect = lambda rgb, dt: core.MM.fill_(float(rgb.flat[0]))
            _, unchanged = replay.trial([np.ones((1, 1, 3)), np.zeros((1, 1, 3))])
        self.assertFalse(unchanged)
        self.assertFalse(core.MM.any())

    def test_channel_boundaries_and_incomplete_recordings(self):
        for args in [(2, 1, 1), (-1, 1, 1), (0, 0, 1), (1, 1, 0), (0, 6, 2)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                replay.clip(self.archive, *args)
        self.views.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "Truncated"):
            replay.clip(self.archive, 0, 1, 1)

    def test_visual_order_changes_me_without_a_motor_trial(self):
        # A small lattice keeps this integration test independent of GPU capacity.
        with patch("house.substrate.BeliefCore", side_effect=lambda **kw: BeliefCore(512, k_bonds=16, **kw)), \
                patch.object(replay.Runtime, "save", side_effect=AssertionError), \
                patch.object(replay.RoomBody, "respond", side_effect=AssertionError):
            result = replay.probe(self.archive, frames=6)
        self.assertTrue(result["MM_unchanged"])
        self.assertGreater(result["ME_change"], 0)
        self.assertGreater(result["ME_opposite_change"], 0)
        self.assertGreater(result["ME_reverse_distance"], result["ME_repeat_distance"])
        self.assertGreater(result["ME_middle_reverse_distance"], result["ME_repeat_distance"])
