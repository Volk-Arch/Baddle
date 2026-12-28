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
from memory.core import GRAIN_S, THING
from memory.field import BeliefCore
from memory.hippocampus import Hippocampus
from world.room import ExposureClock, RoomBody, sampled_emission
from world.room_link import DT, PORTS, SENSES, SUBSTEPS, DriveHistory, Observation, Room, SHAPE


class WallTimeTests(TestCase):
    def test_queued_light_slows_the_host_until_it_recovers(self):
        clock = ExposureClock()
        periods = [clock.budget(.16, pending=3, hz=60) for _ in range(10)]
        self.assertTrue(clock.overloaded)
        self.assertTrue(all(p > .16 for p in periods))
        for _ in range(10):
            budget = clock.budget(.06, pending=0, hz=60)
        self.assertFalse(clock.overloaded)
        self.assertEqual(budget, DT)
        self.assertEqual(clock.budget(.06, pending=0, hz=20), .3)

    def test_busy_actuator_keeps_the_latest_intention_without_replaying_old_commands(self):
        with patch("world.room_link.installation", return_value=(None, None)):
            room = Room(continuous=True)
        room.conn = Mock()
        room._reader = Mock()
        room.seq = 1
        room._ack = 0
        self.assertEqual(room.actuate(dict.fromkeys(PORTS, .1), elapsed=DT), 1)
        self.assertEqual(room.actuate(dict.fromkeys(PORTS, .2), elapsed=DT), 2)
        self.assertEqual(room.actuate(dict.fromkeys(PORTS, .3), elapsed=DT), 2)
        self.assertEqual(room.conn.sendall.call_count, 1)
        room._ack = 1
        room._flush_motor()
        sent = [json.loads(c.args[0]) for c in room.conn.sendall.call_args_list]
        self.assertEqual([p["command_id"] for p in sent], [1, 2])
        self.assertEqual([p["intent"][0] for p in sent], [.1, .3])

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
    @staticmethod
    def fresh_body():
        bc = BeliefCore(n_units=512, k_bonds=16)
        with patch.object(Substrate, "fresh", return_value=Substrate(Hippocampus(), bc)):
            rt = Runtime(auto_load=False)
        return RoomBody(rt, effort=True), bc

    def setUp(self):
        self.learner, self.bc = self.fresh_body()
        self.rt = self.learner.rt

    def packet(self, windows):
        n = windows * SUBSTEPS
        skin = np.zeros((n, len(SENSES)))
        drive = np.zeros((n, len(PORTS)))
        pcm = np.zeros(2205 * windows, np.float32)
        return Observation(None, None, {}, pcm), DriveHistory(drive, skin, n - SUBSTEPS)

    def test_callbacks_observe_their_own_time_inside_an_unsplit_packet(self):
        seen = []
        rt = self.rt

        def first():
            seen.append(rt._clock)
            rt.at(rt._clock + .06, lambda: seen.append(rt._clock))

        rt.at(.03, first)
        rt.live(.3)
        np.testing.assert_allclose(seen, [.03, .09])
        self.assertAlmostEqual(rt._clock, .3)

    def test_room_body_has_no_road_controller(self):
        obs, hist = self.packet(1)
        frame = np.full(SHAPE, 127, np.uint8)
        with patch.object(type(self.rt.path), "rider", side_effect=AssertionError("road observer")):
            self.learner.respond(Observation(frame, frame, {}, obs.pcm), hist)

    def test_camera_cut_does_not_train_a_stop_into_the_motor_return(self):
        from scripts.vision_probe import image

        def show(frame):
            obs, history = self.packet(1)
            self.learner.respond(Observation(frame, None, {}, obs.pcm), history)
            return self.learner.motion_sample

        a, b = image((-96, 0)), image((-90, 0))
        with patch.object(self.rt.gaze, "next"):
            show(a)
            show(b)
            # The image stops moving. The same cells measured both currents.
            stop = show(b)
            self.assertGreater(float(stop.optical.norm()), 0.)
            show(a)
            show(b)
            self.rt.vision.interrupt()
            # Identical final image, but there is no pair across a cut.
            cut = show(b)
            self.assertFalse(cut.optical.any())
            self.assertTrue(self.bc.optical_modes())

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
        np.testing.assert_allclose([call.args[-1] for call in advance.call_args_list], [GRAIN_S] * 10)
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

    def test_a_late_step_reaches_the_same_bonds_in_a_split_packet(self):
        def trial(learner, bc, split):
            with patch.object(learner.rt, "see", return_value={"paired": False}):
                for windows, change in [(1, False)] + ([(2, False), (1, True)] if split else [(3, True)]):
                    obs, history = self.packet(windows)
                    history.body[:, SENSES.index("tilt")] = -.2
                    if change:
                        history.drive[-SUBSTEPS:, PORTS.index("lift")] = .5
                        history.body[-SUBSTEPS:, SENSES.index("lift")] = .5
                    learner.respond(obs, history)
            self.assertEqual(learner.updates, 1)
            self.assertGreater(float(bc._MM_tot.norm()), 0.)
            return bc._MM_tot
        torch.testing.assert_close(trial(self.learner, self.bc, False), trial(*self.fresh_body(), True))

    def test_no_motor_edge_is_lost_or_backdated_across_a_partial_grain(self):
        obs, hist = self.packet(3)
        p = hist.ticks - 1
        hist = DriveHistory(hist.drive, hist.body, p)
        hist.drive[p:, 0] = .9
        # At .4 s the last complete grain is [.36, .39).
        # The step starts at .38333... and occupies 2/9 of the grain.
        delay, sample, carry = sampled_emission(hist, .1)
        self.assertAlmostEqual(delay, p * DT / SUBSTEPS)
        self.assertAlmostEqual(sample[0], .2)
        self.assertAlmostEqual(.9 - carry[0], .7)
        # One window later it falls entirely after .48, the measured end.
        delay, sample, carry = sampled_emission(hist, .2)
        self.assertEqual(delay, 0.)
        self.assertFalse(sample.any())
        self.assertFalse(carry.any())

    def test_old_opening_keeps_radiating_until_a_late_command(self):
        # Same static sensors. At .3 s the held opening reverses. Cutting
        # the physical record there must not add a second leading edge or
        # silently drop the intervening grains of a non-zero drive.
        def run(split):
            learner, bc = self.fresh_body()
            snapshots = []
            original = bc.open_motion

            def capture(*args, **kwargs):
                snapshots.append(torch.stack(bc._outward) if bc._outward else torch.zeros_like(bc.H)[None])
                original(*args, **kwargs)

            with patch.object(learner.rt, "see", return_value={"paired": False}), \
                    patch.object(bc, "open_motion", capture):
                for windows, switch in [(1, False)] + ([(2, False), (1, True)] if split else [(3, True)]):
                    obs, history = self.packet(windows)
                    history.body[:, SENSES.index("tilt")] = -.2
                    history.drive[:, PORTS.index("lift")] = .35
                    if switch:
                        history.drive[-SUBSTEPS:, PORTS.index("lift")] = -.2
                    learner.respond(obs, history)
            self.assertGreater(float(snapshots[-1].norm()), 0.)
            return snapshots[-1], torch.stack(bc._outward)

        torch.testing.assert_close(run(False), run(True))

    def test_missing_camera_ticks_cannot_turn_a_steady_view_into_motion(self):
        for at in (0, 6, 9, 11):
            with self.subTest(at=at):
                body, bc = self.fresh_body()
                rt = body.rt
                lamp = bc._motor_port("phase")[0]
                phase = lamp.angle().cpu().numpy()

                def frame(*args, **kwargs):
                    bc.input(THING, phase, rt._clock, rt._clock+DT, key="вещь:свет")
                    rt.gaze.eye = (.45, -.35)
                    return {"paired": False}

                with patch.object(rt, "see", side_effect=frame):
                    for windows in (1, 2):
                        obs, history = self.packet(windows)
                        history.body[:, SENSES.index("lift")] = .4
                        if windows == 2:
                            history = DriveHistory(history.drive, history.body, at)
                            history.drive[at:, 1] = .1
                        body.respond(obs, history)
                self.assertLess(body.comparison["observed"], 1.e-6)

    def test_delayed_comparison_keeps_old_light_and_the_latest_proprioception(self):
        bc = self.bc
        first, second = bc._motor_port("retina")
        skin = bc._motor_port("joint")[0]
        bc._turn([(first, 1.), (skin, .1)], 1.1, optical=1)
        old = bc.optical_modes()
        bc._turn([(skin, .8)], .8)
        measured = bc.sensory_front().clone()
        bc.expect_motion(skin*0, previous_light=old)
        torch.testing.assert_close(bc.sensory_front(), measured)
        bc._turn([(second, 1.), (skin, .9)], 1.9, optical=1)
        result = bc.settle_motion(None, DT)
        target = bc._lat.hop(second) - bc._lat.hop(first) + .1 * bc._lat.hop(skin)
        torch.testing.assert_close(result.observed, target)
        bc.wake_at(0.)
        self.assertFalse(bc.optical_modes())
