"""One sensor interval, one change of the world and one efferent copy."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch

from hearing.cochlea import SR, pickup
from house.runtime import Runtime
from world.radio import RadioFeed
from world.room import RoomBody
from world.room_link import DriveHistory, Observation


IMAGE = np.full((96, 128, 3), 128, np.uint8)
TONE = (.2 * np.sin(2 * np.pi * 440 * np.arange(SR // 10) / SR)).astype(np.float32)


class SensoryIntervalTests(TestCase):
    def test_room_change_compares_two_simultaneous_exposures(self):
        rt = Runtime(n=512, k=16, seed=19)
        body = RoomBody(rt)
        drive = np.full((6, len(body.channels)), .03, np.float32)
        history = DriveHistory(drive, np.zeros((6, len(body.senses))), 6)
        obs = Observation(IMAGE, IMAGE, {}, np.column_stack([TONE, TONE]))
        body.respond(obs, history, fov_deg=150.)
        previous = rt.core.prev_z.clone()
        # Для сравнения двух идентичных входов фиксируем позу глаза в самом тесте.
        rt.core.motor_wave.zero_()
        body.respond(obs, history, fov_deg=150.)
        self.assertEqual(rt.law["fov_deg"], 150.)
        self.assertEqual(set(body.last_expectation_effect), set(body.windings))
        self.assertEqual(rt.core.steps, 2)
        self.assertEqual(rt.cortex.traces, 2)
        self.assertAlmostEqual(rt.core.lived_to, .2)
        self.assertAlmostEqual(rt._clock, body.elapsed)
        torch.testing.assert_close(rt.core.prev_z, previous)

    def test_stereo_swap_changes_level_and_phase_signs_without_boosting_mono(self):
        mono, _ = pickup(TONE)
        same, odd = pickup(np.column_stack([TONE, TONE]))
        np.testing.assert_allclose(same, mono)
        np.testing.assert_allclose(odd, 0., atol=1e-8)
        stereo = np.column_stack([TONE, np.roll(TONE, 4) * .8])
        a, b = pickup(stereo)
        c, d = pickup(stereo[:, ::-1])
        np.testing.assert_allclose(a, c)
        np.testing.assert_allclose(b, -d, atol=1e-8)
        self.assertGreater(np.linalg.norm(b.real), .01)
        self.assertGreater(np.linalg.norm(b.imag), .01)

    def test_standalone_duration_includes_silence_and_partial_frame(self):
        rt = Runtime(n=512, k=16)
        rt.hear_audio(np.zeros((2205, 2)))
        self.assertAlmostEqual(rt.core.lived_to, .1)
        self.assertEqual(rt.cortex.traces, 0)
        rt.hear_audio(TONE, sr=16000)
        self.assertAlmostEqual(rt.core.lived_to, .1 + len(TONE) / 16000)
        self.assertAlmostEqual(rt.core.lived_to, rt._clock)

    def test_live_source_plays_only_as_camera_advances(self):
        rt = Runtime(n=512, k=16)
        rt.drive_run = Mock()
        rt.drive_run.is_alive.return_value = True
        waiting = Event()
        wait = rt._played.wait

        def ready(timeout):
            waiting.set()
            return wait(timeout)

        audio = np.concatenate((TONE, TONE[:100]))
        with ThreadPoolExecutor(1) as player, patch.object(rt._played, "wait", ready):
            heard = player.submit(rt.hear_audio, audio, source="user")
            self.assertTrue(waiting.wait(3))
            first = rt.see(IMAGE, IMAGE, pcm=np.zeros((len(TONE), 2), np.float32))
            self.assertFalse(heard.done())
            second = rt.see(IMAGE, IMAGE)
            self.assertTrue(heard.result(timeout=2)["live"])
        np.testing.assert_array_equal(first["pcm"][:, 0], TONE)
        np.testing.assert_array_equal(second["pcm"][:100, 1], TONE[:100])
        self.assertFalse(np.any(second["pcm"][100:]))
        self.assertEqual(rt.core.steps, 2)
        self.assertAlmostEqual(rt._clock, .2)
        self.assertFalse(rt._playing)

    def test_realtime_radio_file_uses_standalone_clock(self):
        rt = Runtime(n=512, k=16)
        feed = RadioFeed(rt, "tone.wav", chunk_s=.05)
        with patch("world.radio.load_audio", return_value=(SR, TONE)):
            feed._run_file()
        self.assertGreater(feed.chunks_fed, 1)
        self.assertAlmostEqual(rt.core.lived_to, .1)

    def test_live_radio_uses_camera_boundaries_without_silent_tails(self):
        rt = Runtime(n=512, k=16)
        rt.drive_run = Mock()
        rt.drive_run.is_alive.return_value = True
        feed = RadioFeed(rt, "tone.wav", chunk_s=.12)
        audio = np.tile(TONE, 2)
        waiting = Event()
        wait = rt._played.wait

        def ready(timeout):
            waiting.set()
            return wait(timeout)

        with (ThreadPoolExecutor(1) as player, patch.object(rt._played, "wait", ready),
              patch("world.radio.load_audio", return_value=(SR, audio))):
            radio = player.submit(feed._run_file)
            self.assertTrue(waiting.wait(3))
            for _ in range(2):
                frame = rt.see(IMAGE, IMAGE, pcm=np.zeros_like(TONE))
                np.testing.assert_array_equal(frame["pcm"], TONE)
            radio.result(timeout=2)
        self.assertEqual(feed.chunks_fed, 1)
        self.assertAlmostEqual(rt.core.lived_to, .2)
