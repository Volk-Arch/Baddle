"""Stereo capture and replay preserve one sample clock, with no world coordinates."""
from base64 import b64decode
from io import BytesIO
import json
import math
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from api.rewind_export import export_html
from world.rewind import Rewind
from world.room import RoomRun
from world.room_link import PORTS, SENSES, SHAPE, SUBSTEPS, Observation, Room, decode_pcm
from world.vocal_feedback import VocalFeedback


def packet(seq, samples, *, history=False, **state):
    tail = b""
    if history:
        ticks = len(samples) // 2205 * SUBSTEPS
        state["servo"] = dict(speed=[0.] * len(PORTS), intent=[0.] * len(PORTS),
                              integral=dict(ticks=ticks, previous_ticks=1))
        rows = np.zeros((ticks, len(PORTS) + len(SENSES)), "<f4")
        rows[-1, 0] = -.5
        tail = rows.tobytes()
    header = [seq, [0.] * len(SENSES), 1, 1, samples.nbytes, state, ""]
    return (json.dumps(header) + "\n").encode() + bytes(2 * math.prod(SHAPE)) + b"ab" + samples.tobytes() + tail


def link(data, **options):
    with patch("world.room_link.installation", return_value=(None, None)):
        room = Room(**options)
    room.conn, room.stream = Mock(), BytesIO(data)
    return room


class BinauralTransportTests(TestCase):
    def test_stereo_history_and_large_wave_checkpoint_keep_time_and_alignment(self):
        samples = np.zeros((4410, 2), "<i2")
        samples[5, 0], samples[9, 1] = -32768, 32767
        first = packet(1, samples, history=True, audio_channels=2, waves="x"*80000)
        second = packet(2, samples[:2205], history=True, audio_channels=2)
        room = link(first + second, audio_channels=2)
        a, b = room.drive(), room.drive()
        self.assertEqual((a.history.ticks, b.history.ticks), (12, 6))
        self.assertEqual((a.history.drive[-1, 0], b.history.drive[-1, 0]), (-.5, -.5))
        np.testing.assert_array_equal(a.senses.pcm * 32768, samples)
        self.assertEqual(set(vars(a.senses)), {"left", "right", "body", "pcm"})
        self.assertEqual(room.stream.read(), b"")
        start, follow = [json.loads(c.args[0]) for c in room.conn.sendall.call_args_list]
        self.assertEqual(start["audio_channels"], 2)
        self.assertNotIn("audio_channels", follow)
        resumed = link(packet(1, samples[:2205], audio_channels=2), resume=a.state)
        np.testing.assert_array_equal(resumed.step().senses.pcm, b.senses.pcm)

    def test_running_city_requests_two_ears_but_legacy_world_can_return_mono(self):
        with patch("world.room_link.installation", return_value=(None, None)), \
                patch("world.room.Terminal"), patch("world.room.RoomBody"):
            run = RoomRun(SimpleNamespace(world_state=None))
        self.assertEqual(run.room.startup["audio_channels"], 2)
        mono = np.zeros(2205, "<i2")
        room = link(packet(1, mono), audio_channels=2)
        self.assertEqual(room.step().senses.pcm.shape, (2205,))
        self.assertEqual(room.audio_channels, 1)

    def test_swapping_ears_changes_the_live_front_without_doubling_time(self):
        from house.runtime import Runtime
        from house.substrate import Substrate
        from memory.field import BeliefCore
        from memory.hippocampus import Hippocampus
        from world.room import RoomBody

        # One off-centre delayed sound, no speech labels or source identity.
        x = np.rint(6000*np.sin(np.arange(3*2205) * .14)).astype("<i2")
        samples = np.column_stack((x, np.r_[np.zeros(7, "<i2"), x[:-7]]))
        fronts = []
        for pcm in (samples, samples[:, ::-1]):
            data = packet(1, pcm, history=True, audio_channels=2)
            sample = link(data, audio_channels=2).drive()
            bc = BeliefCore(512, k_bonds=16)
            with patch.object(Substrate, "fresh", return_value=Substrate(Hippocampus(), bc)):
                rt = Runtime(auto_load=False)
            body = RoomBody(rt)
            with patch.object(rt, "see", return_value={"paired": True}):
                body.respond(sample.senses, sample.history)
            self.assertAlmostEqual(bc.lived_to, .3)
            self.assertAlmostEqual(rt._clock, .3)
            fronts.append(bc.sensory_front().clone())
        self.assertGreater(float((fronts[0] - fronts[1]).norm()), 0.)

    def test_malformed_or_changing_channels_cannot_reinterpret_an_interval(self):
        mono = np.zeros(2205, "<i2")
        stereo = packet(1, np.zeros((2205, 2), "<i2"), audio_channels=2)
        with self.assertRaises(ValueError):
            link(stereo).step()
        for count in (0, True, 2., 2, 3):
            with self.subTest(channels=count), self.assertRaises(ValueError):
                link(packet(1, mono, audio_channels=count), audio_channels=2).step()
        room = link(stereo + packet(2, mono), audio_channels=2)
        room.step()
        with self.assertRaises(ValueError):
            room.step()

    def test_midline_voice_preserves_interaural_difference_and_tail_duration(self):
        ambient = np.tile(np.array([-.25, .125], np.float32), (2205, 1))
        obs = Observation(None, None, {}, ambient)
        f = SimpleNamespace(senses=obs, history=SimpleNamespace(previous_ticks=1))
        speaker = VocalFeedback()
        heard = speaker.mix(f, [np.full(2205, .5, np.float32)]).pcm
        np.testing.assert_array_equal(heard[:368], ambient[:368])
        np.testing.assert_array_equal(heard[368:], ambient[368:] + .5)
        continued = VocalFeedback(speaker.snapshot()).mix(f, []).pcm
        np.testing.assert_array_equal(continued[:368], ambient[:368] + .5)
        np.testing.assert_array_equal(continued[368:], ambient[368:])

    def test_mixed_rewind_keeps_both_ears_in_live_and_standalone_formats(self):
        from api.app import app
        jpg = BytesIO()
        Image.new("RGB", (64, 36)).save(jpg, "JPEG")
        views = (jpg.getvalue(),) * 2
        log = Rewind()
        samples = np.array([[-32768, 0], [0, 32767], [-55, 122]], "<i2")
        log.push(1, views, pcm=np.zeros(3))
        log.push(2, views, pcm=decode_pcm(samples.tobytes(), 2))
        self.assertEqual(log.exposure(2).pcm, samples.tobytes())
        html = b"".join(export_html(log.snapshot()))
        frames = json.loads(html.split(b'id="rw-record">')[1].split(b"</script>")[0])["frames"]
        self.assertEqual([f.get("audioChannels", 1) for f in frames], [1, 2])
        run = SimpleNamespace(rewind=log)
        with patch("api.routes.sensors.get_runtime", return_value=SimpleNamespace(drive_run=run)), \
                app.test_client() as client:
            clip = client.get("/api/sim/rewind/audio/1/2").json
        self.assertEqual(clip["audioChannels"], [1, 2])
        self.assertEqual(clip["pcm"], [f["pcm"] for f in frames])
        self.assertEqual(b64decode(clip["pcm"][1]), samples.tobytes())
