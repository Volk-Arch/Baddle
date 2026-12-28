"""The guide is an external participant. A clean sensory boundary matters more than test scores."""
import base64
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch
import wave

import numpy as np
from PIL import Image

from scripts.mentor_demo import compare, summary
from speech.mouth import wav_bytes
from world import mentor_voice
from world.rewind import Rewind
from world.room_link import Observation, Room, SENSES
from world.vocal_feedback import VocalFeedback


class FeedbackTests(TestCase):
    def test_a_learned_wave_can_sound_without_letters_or_phonemes(self):
        from house.runtime import Runtime
        from house.substrate import Substrate
        from memory.field import BeliefCore
        from memory.hippocampus import Hippocampus

        bc = BeliefCore(512, k_bonds=16)
        with patch.object(Substrate, "fresh", return_value=Substrate(Hippocampus(), bc)):
            rt = Runtime(auto_load=False)
        rt.use_text_labels = bc._use_labels = False
        rt.speech_mode = "wave"
        f = VocalFeedback()
        rt.subscribe(f)
        rng = np.random.default_rng(12)
        for key in ("тело:a", "тело:b"):
            bc._alloc(key, rng.uniform(0., 2*np.pi, bc.n))
        chain, = rt.thought.moment([(.03, [("тело:a", 1)]), (.06, [("тело:b", 2)]), (.09, [])])
        self.assertEqual(bc.now().voices(chain["path"]), [])
        rt._settled(chain, bc.H)
        self.assertIsNone(rt.voice_thread)
        bc.H.copy_(bc._z(rng.uniform(0., 2*np.pi, bc.n)))
        rt.cortex.imprint("sound", bc.H, wav=.01 * rng.standard_normal(4410))
        self.assertFalse(rt.cortex._has_ph)
        heard = bc.H.clone()
        bc.H.zero_()
        # One long packet. By the time the reader runs, the field is
        # already silent. Only the settlement of a -> b can drive the ear.
        packet = [(.03, [("тело:a", 1)], bc.H), (.06, [("тело:b", 2)], bc.H),
                  (.09, [], heard), (.12, [], bc.H)]
        with patch.object(bc, "live_to", return_value=packet):
            rt.live(.12)
        rt.voice_thread.join(10.)
        self.assertFalse(rt.voice_thread.is_alive())
        clips = f.begin()
        self.assertEqual(len(clips), 1)
        self.assertGreater(np.abs(clips[0]).max(), 0.)
        self.assertLess(np.abs(clips[0]).max(), .5)
        self.assertFalse(bc._incident)
        self.assertEqual(f.begin(), [])

    def test_self_sound_respects_time_and_survives_a_boundary(self):
        f = VocalFeedback()
        body = dict.fromkeys(SENSES, 0.)
        obs = Observation(None, None, body, np.zeros(2205, np.float32))
        frame = SimpleNamespace(senses=obs, history=SimpleNamespace(previous_ticks=1))
        wav = wav_bytes(22050, np.ones(2205, np.float32))
        audio = base64.b64encode(wav).decode()
        f.put_nowait(dict(kind="thought", audio=audio, mode="llm", text="мяч"))
        f.put_nowait(dict(kind="settled", audio=audio, mode="wave"))
        f.put_nowait(dict(kind="thought", text="мяч", mode="phonemes"))
        self.assertIs(f.mix(frame, f.begin()), obs)
        f.put_nowait(dict(kind="thought", mode="wave", audio=audio))
        heard = f.mix(frame, f.begin())
        self.assertFalse(heard.pcm[:368].any())
        self.assertTrue((heard.pcm[368:] > 0.).all())
        self.assertFalse(obs.pcm.any())
        self.assertIs(heard.body, body)
        restored = VocalFeedback(f.snapshot())
        continued = restored.mix(frame, [])
        self.assertTrue((continued.pcm[:368] > 0.).all())
        self.assertFalse(continued.pcm[368:].any())
        self.assertEqual(restored.snapshot(), "")
        np.testing.assert_equal(continued.pcm, f.mix(frame, []).pcm)

    def test_generated_clips_are_reusable_and_local(self):
        with TemporaryDirectory() as directory, patch.object(mentor_voice, "render") as render:
            scene = Path(directory)
            (scene / "media").mkdir()
            manifest = scene/"media"/"mentor.ru.json"
            manifest.write_text(json.dumps({"one": "Привет!"}), encoding="utf-8")
            render.return_value = (22050, np.array([-.25, .25]))
            bank = mentor_voice.prepare(scene)
            self.assertEqual(bank, mentor_voice.prepare(scene))
            render.assert_called_once_with("Привет!")
            with wave.open(str(bank/"one.wav")) as clip:
                self.assertEqual(clip.getparams()[:4], (1, 2, 22050, 2))
            manifest.write_text(json.dumps({"one": "Здравствуй!"}), encoding="utf-8")
            mentor_voice.prepare(scene)
            self.assertEqual(render.call_count, 2)
            manifest.write_text(json.dumps({"../outside": "!"}))
            with self.assertRaises(ValueError):
                mentor_voice.prepare(scene)

    def test_motion_of_adult_cannot_count_as_child_travel(self):
        def frame(n, x):
            guide = dict(action="invite", distance=x, position=[x, 0, 0], utterances=2)
            return SimpleNamespace(seq=n, telemetry=dict(mentor=guide, pose=[0, 0, 0], route=0))
        result = summary([frame(1, 3), frame(2, 1)])
        self.assertEqual(result["invitations"][0]["closest"], 3)

    def test_two_replays_have_a_shared_prefix_and_restart_camera_numbering(self):
        buf = BytesIO()
        Image.new("RGB", (64, 36)).save(buf, "JPEG")

        def clip(action, sample):
            archive = Rewind()
            mentor = dict(action=action, position=[1, 0, 0], distance=1., utterances=0)
            stats = dict(mentor=mentor, route=0., pose=[0, 0, 0])
            archive.push(1, (buf.getvalue(),)*2, stats, pcm=np.array([sample]))
            return archive.snapshot()

        prefix, a, b = clip("walk", .25), clip("invite", .5), clip("waiting", -.25)
        with TemporaryDirectory() as tmp, patch("scripts.mentor_demo.observe", side_effect=[prefix, a, b]) as read, \
                patch("scripts.mentor_demo.write_replay") as write:
            compare(Path(tmp))
        self.assertEqual(read.call_args_list[0].kwargs["save"], read.call_args_list[1].kwargs["fork"])
        self.assertEqual(read.call_args_list[1].kwargs["fork"], read.call_args_list[2].kwargs["fork"])
        self.assertEqual([c.kwargs["invite"] for c in read.call_args_list[1:]], [True, False])
        self.assertEqual(write.call_count, 2)
        for call, tail in zip(write.call_args_list, (a, b)):
            frames = call.args[1]
            self.assertEqual([f.seq for f in frames], [1, 2])
            self.assertEqual([f.pcm for f in frames], [prefix[0].pcm, tail[0].pcm])


@skipUnless(os.environ.get("BADDLE_TEST_ROOM") == "1", "requires local Godot and Russian speech bank")
class LessonTests(TestCase):
    def test_mentor_and_card_are_external_and_voice_resumes(self):
        with Room("reading") as scene:
            for _ in range(10):
                frame = scene.drive()
            self.assertEqual(frame.state["lesson"]["key"], "read_ball")
            self.assertTrue(frame.senses.pcm.any())
            original = scene.drive()
        with Room(resume=json.loads(json.dumps(frame.state))) as scene:
            resumed = scene.drive()
        self.assertEqual(resumed.state["lesson"], original.state["lesson"])
        np.testing.assert_array_equal(resumed.senses.pcm, original.senses.pcm)
        self.assertEqual(set(vars(resumed.senses)), {"left", "right", "body", "pcm"})
        self.assertEqual(set(resumed.senses.body), set(SENSES))

    def test_actual_rolling_and_observed_speech_with_no_action_from_learner(self):
        with Room("show") as scene:
            frames = [scene.drive() for _ in range(79)]
        start = frames[0].state
        x = start["props"][int(start["mentor"]["ball"])][0][0]
        rolling = [f for f in frames if f.state["lesson"]["key"] in ("roll", "roll2")]
        self.assertTrue(rolling)
        self.assertTrue(any(f.senses.pcm.any() for f in rolling))
        first = rolling[0].state
        self.assertGreater(first["props"][int(start["mentor"]["ball"])][0][0], x)
        self.assertEqual(first["pose"], start["pose"])
        self.assertLess(first["ticks"], 480)
