"""Physical time, camera gaps and effort at the room boundary."""
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch

from house.runtime import Runtime
from house.substrate import Substrate
from memory.core import GRAIN_S
from memory.field import BeliefCore
from memory.hippocampus import Hippocampus
from world.room import RoomBody
from world.room_link import DT, PORTS, SENSES, SUBSTEPS, DriveHistory, Observation, Room, SHAPE


class WallTimeTests(TestCase):
    def test_host_pacing_uses_only_elapsed_computation_and_preserves_tick_units(self):
        def packet(seq, rate):
            servo = dict(intent=[0.]*len(PORTS), speed=[0.]*len(PORTS), integral=dict(ticks=6))
            header = [seq, [0.]*len(SENSES), 1, 1, 4410, dict(wall_hz=rate, servo=servo), ""]
            return (json.dumps(header)+"\n").encode() + bytes(2*np.prod(SHAPE)+2+4410)

        with patch("world.room_link.installation", return_value=(None, None)):
            room = Room(continuous=True, wall_hz=None)
        room.conn = Mock()
        room.stream = BytesIO(packet(1, 6) + packet(2, 20) + packet(3, 60))
        with patch("world.room_link.time.monotonic", side_effect=[1., 1.3, 2., 2.01, 3.]):
            for _ in range(3):
                self.assertEqual(len(room.drive().senses.pcm), 2205)
        sent = [json.loads(c.args[0]) for c in room.conn.sendall.call_args_list]
        self.assertEqual([p["wall_hz"] for p in sent], [6, 20, 60])

    def test_concurrent_windows_reader_cannot_interrupt_status_publication(self):
        from scripts.world_life import write
        from os import replace
        with TemporaryDirectory() as tmp:
            target = Path(tmp)/"status.json"
            write(target, {"frame": 1})
            blocked = PermissionError()
            blocked.winerror = 5
            with patch("scripts.world_life.os.replace", side_effect=[blocked, None]) as publish:
                write(target, {"frame": 2})
                self.assertEqual(publish.call_count, 2)
                self.assertEqual(json.loads(target.read_bytes()), {"frame": 1})
                replace(*publish.call_args.args)
            self.assertEqual(json.loads(target.read_bytes()), {"frame": 2})


class RoomClockTests(TestCase):
    def setUp(self):
        self.bc = BeliefCore(n_units=512, k_bonds=16)
        with patch.object(Substrate, "fresh", return_value=Substrate(Hippocampus(), self.bc)):
            self.rt = Runtime(auto_load=False)
        self.learner = RoomBody(self.rt, effort=True)

    def packet(self, windows):
        n = windows * SUBSTEPS
        skin = np.zeros((n, len(SENSES)))
        drive = np.zeros((n, len(PORTS)))
        pcm = np.zeros(2205 * windows, np.float32)
        return Observation(None, None, {}, pcm), DriveHistory(drive, skin, n - SUBSTEPS)

    def test_one_late_image_and_a_full_interval_of_body_sound_and_inertia(self):
        obs, hist = self.packet(3)
        # Start clear so the first onset is observable inside the packet.
        hist.body[1:6, SENSES.index("touch")] = 1.
        obs.pcm[:] = .1 * np.sin(np.arange(len(obs.pcm)) * .1)
        rt, bc = self.rt, self.bc
        times, levels = [], []
        for at in (.06, .15, .27):
            rt.at(at, lambda: levels.append(float(bc.sensory_front().norm())))

        def camera(left, right, law, dt, **kw):
            times.append((rt._clock, dt, law["exposure_s"], law["t"]))
            return {"paired": True}

        with patch.object(rt, "see", side_effect=camera), \
                patch.object(bc, "motor_advance", wraps=bc.motor_advance) as advance, \
                patch.object(bc, "_age", wraps=bc._age) as age, \
                patch.object(self.learner.ear, "listen", wraps=self.learner.ear.listen) as listen:
            self.learner.respond(obs, hist)
        np.testing.assert_allclose(times, [[.2, .3, .1, .3]])
        np.testing.assert_allclose(listen.call_args.kwargs["window"], [0., .3])
        np.testing.assert_allclose([call.args[-1] for call in advance.call_args_list], [.2, .1])
        age.assert_not_called()
        self.assertGreater(levels[0], 0.)
        self.assertEqual(self.learner.touches, 1)
        self.assertEqual(self.learner.steps, 1)
        self.assertAlmostEqual(rt._clock, self.learner.elapsed)
        self.assertAlmostEqual(bc.lived_to, 10 * GRAIN_S)

    def test_effort_is_felt_while_stationary_without_retroactive_tone(self):
        obs, hist = self.packet(3)
        hist.drive[hist.previous_ticks:] = .5
        samples = []
        for at in (.06, .15, .27):
            self.rt.at(at, lambda: samples.append(self.rt.acts.tone))
        with patch.object(self.rt, "see", return_value={"paired": False}):
            self.learner.respond(obs, hist)
            self.assertEqual(samples, [0., 0., .25])
            self.assertAlmostEqual(self.learner.load_s, .25*DT)
            # Another 900 ms of holding, spanning a real systole.
            obs, hist = self.packet(9)
            hist.drive[:] = .5
            self.learner.respond(obs, hist)
            self.assertAlmostEqual(self.rt.heart.t_next, 1.8)
            self.assertAlmostEqual(self.learner.load_s, .25)
            self.learner.respond(*self.packet(1))
            self.assertEqual(self.rt.acts.tone, 0.)
            self.assertAlmostEqual(self.learner.load_s, .25)

    def test_receptor_projection_is_shared_only_while_the_basis_is_unchanged(self):
        bc = self.bc
        bc.feel("тело:a", np.zeros(bc.n), 0., .06, 5.)
        r = bc._r("тело:a")
        bc.live_to(.06)
        torch.testing.assert_close(bc._skin_hops[r], bc._lat.hop(bc.Z[r]))
        stored = bc._skin_hops[r]
        bc._restructure()
        self.assertFalse(bc._skin_hops)
        bc.Z[r].mul_(1j)
        bc.feel("тело:a", np.zeros(bc.n), .06, .09, 5.)
        bc.live_to(.09)
        torch.testing.assert_close(bc._skin_hops[r], 1j * stored)
