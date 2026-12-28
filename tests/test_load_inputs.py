"""Signed load histories, receptor transduction and electrical effort without Godot."""
from hashlib import sha256
from io import BytesIO
import json
import math
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch

from body.self_motion import Body
from body.vestibular import Vestibular
from memory.crystal import SKIN
from memory.field import BeliefCore, GRAIN_S
from world.room import RoomBody, telemetry
from world.room_link import (DT, SUBSTEPS, DUAL_PORTS, DUAL_SENSES, LOAD_SENSES, PORTS,
                             SENSES, SHAPE, DriveHistory, Observation, Room)


def link(data, *, dual=True, effort=True, muscles=False):
    with patch("world.room_link.installation", return_value=(None, None)):
        room = Room(dual=dual, effort=effort, muscles=muscles)
    room.conn, room.stream = Mock(), BytesIO(data)
    return room


def packet(seq, rows, *, version=1, dual=True, effort=True, muscles=None):
    n = len(DUAL_PORTS if dual else PORTS)
    width = len(DUAL_SENSES if dual else SENSES)
    integral = dict(ticks=len(rows), previous_ticks=2)
    if version is not None:
        integral["loads"] = version
    servo = dict(intent=[0.]*n, speed=[0.]*n, effort=effort, integral=integral)
    if muscles is not None:
        integral["muscles"] = muscles
        servo["muscles"] = dict(version=1, reserve=[1.]*n)
    state = dict(arms=2 if dual else 1, servo=servo, zone="home", region="home", hour=10,
                 pose=[0., 0., 0.], yaw=0., in_car=False, route=0., hits=0, distance=0.)
    audio = 4410 * (len(rows) // SUBSTEPS)
    header = [seq, rows[-1, n:n+width].tolist(), 1, 1, audio, state, ""]
    return ((json.dumps(header)+"\n").encode() + bytes(2*math.prod(SHAPE)) + b"ab" +
            bytes(audio) + rows.astype("<f4").tobytes())


class LoadWireTests(TestCase):
    def test_muscle_rows_keep_signal_force_power_and_feedback_separate(self):
        rows = np.arange(SUBSTEPS*70, dtype="<f4").reshape(SUBSTEPS, 70)/512
        raw = packet(1, rows, muscles=1)
        room = link(raw + packet(2, rows[::-1], muscles=1), muscles=True)
        for expected in (rows, rows[::-1]):
            frame = room.drive()
            np.testing.assert_array_equal(frame.history.drive, expected[:, :12])
            np.testing.assert_array_equal(frame.history.loads, expected[:, 27:57])
            np.testing.assert_array_equal(frame.history.force, expected[:, 57:69])
            np.testing.assert_array_equal(frame.history.power, expected[:, 69])
            stats = telemetry(frame, {})
            self.assertEqual(stats["power"], expected[:, 69].mean())
            self.assertEqual(stats["force"]["grip"], expected[:, 64].mean())
            self.assertEqual(stats["reserve"]["grip"], 1.)
        self.assertEqual(room.stream.read(), b"")
        first, second = [json.loads(x.args[0]) for x in room.conn.sendall.call_args_list]
        self.assertIs(first["muscles"], True)
        self.assertEqual(second, {"intent": None})
        with self.assertRaises(ValueError):
            link(raw).drive()
        for version in (0, True, "1", 2, None):
            room = link(raw + packet(2, rows, muscles=version), muscles=True)
            room.drive()
            with self.assertRaises(ValueError):
                room.drive()
        with self.assertRaises(ConnectionError):
            link(raw[:-4], muscles=True).drive()

    def test_two_packets_keep_per_tick_alignment_and_original_encoder_width(self):
        joints = tuple(f"{prefix}{joint}_{axis}" for prefix in ("", "left_")
                       for joint in ("wrist", "elbow", "shoulder") for axis in "xyz")
        support = ("wheel_pull", "left_wheel_pull", "wheel_load", "left_wheel_load")
        tension = tuple(prefix+"tension_"+port for prefix in ("", "left_") for port in DUAL_PORTS[4:8])
        self.assertEqual(LOAD_SENSES, joints+support+tension)
        rows = np.arange(12*57, dtype="<f4").reshape(12, 57)/1024
        rows[:, 27::2] *= -1.
        rows[:, -1] = np.linspace(-1., 1., 12)
        room = link(packet(1, rows) + packet(2, rows[5::-1]))
        for expected in (rows, rows[5::-1]):
            frame = room.drive()
            self.assertEqual(tuple(frame.senses.body), DUAL_SENSES)
            self.assertEqual(frame.history.previous_ticks, 2)
            np.testing.assert_array_equal(frame.history.drive, expected[:, :12])
            np.testing.assert_array_equal(frame.history.body, expected[:, 12:27])
            np.testing.assert_array_equal(frame.history.loads, expected[:, 27:])
            stats = telemetry(frame, {})
            self.assertEqual(tuple(stats["loads"]), LOAD_SENSES)
            np.testing.assert_array_equal(list(stats["loads"].values()), expected[:, 27:].mean(0, dtype=float))
        self.assertEqual(room.stream.read(), b"")
        first, second = [json.loads(x.args[0]) for x in room.conn.sendall.call_args_list]
        self.assertIs(first["history"], True)
        self.assertEqual(first["loads"], 1)
        self.assertEqual(second, {"intent": None})

    def test_older_world_and_other_modes_have_no_tail_extension(self):
        for dual, effort in ((True, True), (True, False), (False, True)):
            with self.subTest(dual=dual, effort=effort):
                rows = np.zeros((SUBSTEPS, 27 if dual else 18))
                raw = packet(1, rows, version=None, dual=dual, effort=effort)
                room = link(raw, dual=dual, effort=effort)
                frame = room.drive()
                first = json.loads(room.conn.sendall.call_args.args[0])
                self.assertEqual("loads" in first, dual and effort)
                self.assertIsNone(frame.history.loads)
                self.assertNotIn("loads", telemetry(frame, {}))
                self.assertEqual(room.stream.read(), b"")

    def test_matched_probes_retain_legacy_digests_and_include_every_reaction_tick(self):
        from scripts.drive_intervention import _add_prefix
        from scripts.life_evaluate import fingerprint
        from scripts.sleep_transfer import _initial_digest

        rows = np.zeros((SUBSTEPS, 57), dtype="<f4")
        rows[:, :27] = np.arange(27)/32.
        old = link(packet(1, rows[:, :27], version=None)).drive()
        s, h = old.senses, old.history
        legacy = b"".join(a.tobytes() for a in (s.left, s.right, s.pcm, h.drive, h.body))
        previous = fingerprint(s).encode() + h.body.tobytes()
        self.assertEqual(_initial_digest(old), sha256(legacy).hexdigest())
        prefix = sha256()
        _add_prefix(prefix, old)
        self.assertEqual(prefix.digest(), sha256(previous).digest())
        for level in (0., .5, -.5):
            rows[1, -1], rows[2, -1] = level, -level
            sample = link(packet(1, rows)).drive()
            block = rows[:, 27:].tobytes()
            self.assertEqual(_initial_digest(sample), sha256(legacy+block).hexdigest())
            _add_prefix(prefix, sample)
            previous += fingerprint(s).encode() + h.body.tobytes() + block
            self.assertEqual(prefix.digest(), sha256(previous).digest())

    def test_unknown_unrequested_or_changing_version_cannot_shift_the_binary_stream(self):
        rows = np.zeros((SUBSTEPS, 57))
        for v in (0, 2, "1", True):
            with self.subTest(version=v), self.assertRaisesRegex(ValueError, "load history"):
                link(packet(1, rows, version=v)).drive()
        for dual, effort in ((False, True), (True, False)):
            raw = packet(1, rows, dual=dual, effort=effort)
            with self.assertRaisesRegex(ValueError, "load history"):
                link(raw, dual=dual, effort=effort).drive()
        room = link(packet(1, rows) + packet(2, rows[:, :27], version=None))
        room.drive()
        with self.assertRaisesRegex(ValueError, "Load history changed"):
            room.drive()
        with self.assertRaises(ConnectionError):
            link(packet(1, rows)[:-4]).drive()

    def test_reject_invalid_reaction_rows_before_transduction(self):
        rows = np.zeros((SUBSTEPS, 57))
        for bad in (-1.01, 1.01, np.nan, np.inf):
            rows[-1, -1] = bad
            with self.subTest(level=bad), self.assertRaisesRegex(ValueError, "load history"):
                link(packet(1, rows)).drive()
        for shape in ((6, 22), (5, 30), (6, 31)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "load history"):
                DriveHistory(rows[:, :12], rows[:, 12:27], 0, np.zeros(shape))
        with self.assertRaisesRegex(ValueError, "load history"):
            DriveHistory(np.zeros((6, 8)), np.zeros((6, 10)), 0, np.zeros((6, 30)))


class LoadReceptorTests(TestCase):
    def setUp(self):
        bc = self.bc = BeliefCore(n_units=512, k_bonds=16)
        self.rt = SimpleNamespace(substrate=SimpleNamespace(belief_core=bc), _clock=0.,
                                  body=Body(), vestibular=Vestibular(bc.seed, bc.n),
                                  acts=SimpleNamespace(tone=0.), gaze=SimpleNamespace(eye=None),
                                  see=Mock(return_value={"paired": False}), hear_stream=Mock())
        self.animal = RoomBody(self.rt, dual=True, effort=True)

    def test_existing_phases_unchanged_and_reaction_polarities_independent(self):
        rng = np.random.default_rng(self.bc.seed+79)
        for key in DUAL_SENSES:
            for sign in (-1, 1):
                np.testing.assert_array_equal(self.animal.phases[key, sign],
                                              rng.uniform(0, 2*np.pi, self.bc.n))
        unique = {phase.tobytes() for phase in self.animal.phases.values()}
        self.assertEqual(len(unique), 2*(len(DUAL_SENSES)+len(LOAD_SENSES)))
        self.assertEqual(self.animal.strength, math.sqrt(self.bc.n/len(SENSES)))

    def test_reversing_load_and_skin_reach_same_grain_as_separate_signed_currents(self):
        skin = np.zeros((SUBSTEPS, len(DUAL_SENSES)))
        loads = np.zeros((SUBSTEPS, len(LOAD_SENSES)))
        skin[:2, DUAL_SENSES.index("slide")] = [.9, -.9]
        loads[:2, LOAD_SENSES.index("left_tension_grip")] = [.9, -.9]
        self.animal._sense(skin, DT/SUBSTEPS, loads)
        self.bc.live_to(GRAIN_S)
        expected = 0.
        for name in ("slide", "left_tension_grip"):
            for sign, fraction in ((1, 5/9), (-1, 4/9)):
                gain = .9*fraction*self.animal.strength/math.sqrt(self.bc.n)
                z = self.bc.medium.wire(self.bc._z(self.animal.phases[name, sign]), SKIN)
                expected += gain*self.bc._lat.hop(z)
        torch.testing.assert_close(self.bc.sensory_front(), expected)
        self.assertIsNone(self.bc._strain)

    def test_every_tick_reaches_skin_but_reactions_add_no_electrical_cost(self):
        def live(dt):
            self.rt._clock += dt
            self.bc.live_to(self.rt._clock)

        self.rt.live = live
        n = SUBSTEPS*2
        drive = np.full((n, len(DUAL_PORTS)), .5)
        skin = np.zeros((n, len(DUAL_SENSES)))
        loads = np.linspace(-1., 1., n*len(LOAD_SENSES)).reshape(n, -1)
        history = DriveHistory(drive, skin, 0, loads)
        obs = Observation(None, None, {}, np.zeros(4410, np.float32))
        with patch.object(self.bc, "feel", wraps=self.bc.feel) as feel:
            self.animal.respond(obs, history)
        for col, name in enumerate(LOAD_SENSES):
            for sign in (1, -1):
                key = f"тело:room.{name}.{sign}"
                received = [c for c in feel.call_args_list if c.args[0] == key]
                self.assertTrue(received)
                self.assertTrue(all(not c.kwargs.get("elastic") for c in received))
                area = sum(c.args[4]*GRAIN_S for c in received)
                expected = np.maximum(0., sign*loads[:, col]).sum()*self.animal.strength*DT/SUBSTEPS
                self.assertAlmostEqual(area, expected)
        self.assertEqual(self.rt.acts.tone, .25)
        self.assertAlmostEqual(self.animal.load_s, .25*DT*2)
        self.assertEqual(self.animal.touches, 0)
