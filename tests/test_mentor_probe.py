"""Checks for the observer. Success on the behavioral test is not assumed."""
from collections import Counter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from scripts import mentor_probe as probe


class MentorProbeTests(TestCase):
    def test_shuffling_keeps_picture_order_and_exactly_balances_words(self):
        for seed in range(5):
            aligned = probe.schedule(seed, 4, False)
            control = probe.schedule(seed, 4, True)
            self.assertEqual([p for p, _ in aligned], [p for p, _ in control])
            self.assertEqual(Counter(aligned), {(0, 0): 4, (1, 1): 4})
            self.assertEqual(Counter(control), {(0, 0): 2, (0, 1): 2, (1, 0): 2, (1, 1): 2})
        with self.assertRaises(ValueError):
            probe.schedule(42, 3, True)

    def test_first_fixation_is_geometric_and_not_a_later_hit(self):
        x = probe.OFFSET
        path = [[0, 0], [-x, 6], [x, 0], [-x, 0]]
        self.assertEqual(probe.read_gaze(path, [-x, x]), (1, 2))
        self.assertEqual(probe.read_gaze(path, [x, -x]), (0, 2))
        self.assertEqual(probe.read_gaze(path[:2], [x, -x]), (None, None))

    def test_bias_and_abstentions_are_reported(self):
        rows = [dict(first="ball", asked=asked, ball_left=left)
                for asked in probe.TOYS for left in (True, False)]
        rows.append(dict(first=None, asked="ball", ball_left=True))
        self.assertEqual(probe.summarize(rows), dict(total=5, correct=2, missed=1, ball=4, left=2))

    def test_matching_audio_power_preserves_timing_and_avoids_clipping(self):
        clips = [np.array([0., .5, -.5, 0.]), np.array([0., .01, .02, -.01, 0., 0.])]
        level = probe.match_levels({"a": clips[:1], "b": clips[1:]})
        for clip in clips:
            self.assertAlmostEqual(float(np.sqrt(np.mean(clip[clip != 0] ** 2))), level)
            self.assertLessEqual(float(np.max(abs(clip))), .5)
        np.testing.assert_array_equal(np.nonzero(clips[1])[0], [1, 2, 3])

    def test_runtime_boundary_receives_only_rgb_and_pcm(self):
        rt = Mock()
        rt.substrate.belief_core._labels = {}
        rt.see.return_value = {"next_gaze": Mock()}
        rt.gaze = SimpleNamespace(eye=(0., 0.))
        signal = np.arange(2 * probe.BLOCK - 1, dtype=np.float32)
        slot = probe.blocks(signal, 4, lead=1)
        self.assertFalse(slot[0].any())
        np.testing.assert_array_equal(slot[1:3].flatten()[:-1], signal)
        self.assertFalse(slot[3].any())
        ear = object()
        block = slot[1]
        probe.expose(rt, ear, probe.BLANK, block)
        rt.hear_stream.assert_called_once_with(ear, block, source="room", live_out=False, exposure=probe.DT)
        rt.see.assert_called_once_with(probe.BLANK, None, dict(fov_deg=probe.FOV), probe.DT, defer_gaze=True)
        rt.live.assert_called_once_with(probe.DT)
        rt.hear.assert_not_called()
