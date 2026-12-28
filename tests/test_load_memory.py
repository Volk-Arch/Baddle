"""External interventions on the load wires. No pose change, reward or object labels.

An examiner holds the joints in a fixed pose and alternates two opposite currents.
Only the sensor wiring changes between trials. Predictions are read before the
incoming sample can update MM. The examiner never sends a target wave.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from body.self_motion import Body
from body.vestibular import Vestibular
from house.runtime import Runtime
from house.substrate import Substrate
from memory.field import BeliefCore
from memory.hippocampus import Hippocampus
from world.room import RoomBody, emission
from world.room_link import (
    DT, DUAL_PORTS, DUAL_SENSES, LOAD_SENSES, SHAPE, SUBSTEPS, DriveHistory, Observation,
)


def command(sign):
    drive = np.zeros((SUBSTEPS, len(DUAL_PORTS)))
    drive[:, DUAL_PORTS.index("slide")] = .25 * sign
    return drive


def packet(sign, wiring, only=None):
    pose = np.zeros((SUBSTEPS, len(DUAL_SENSES)))
    pose[:, 4:7] = (.3, .5, .4)
    pose[:, 10:13] = (-.3, .5, .4)
    loads = np.zeros((SUBSTEPS, len(LOAD_SENSES)))
    for i, channel in enumerate(LOAD_SENSES):
        if only is not None and channel != only:
            continue
        # The two vertical wheel reactions exchange load, keeping their sum fixed.
        level = sign * wiring
        if channel == "wheel_load":
            loads[:, i] = .5 + .25 * level
        elif channel == "left_wheel_load":
            loads[:, i] = .5 - .25 * level
        else:
            loads[:, i] = .75 * level
    return DriveHistory(command(sign), pose, previous_ticks=0, loads=loads)


def echo(body, sign):
    """Only the two actuator outputs are available to the forward prediction."""
    bc = body.rt.substrate.belief_core
    before, after = command(-sign)[-1], command(sign)[0]
    stroke, change = emission(bc, before, after)
    return bc.motor_echo(body.channels, stroke, change=change)


def relative_error(predicted, observed):
    return float((predicted - observed).norm() / observed.norm())


def forecast(body, sign):
    # Compare the live prediction with a read made before this packet.
    # The raw MM probe omits the earlier waves and cannot test this boundary.
    motor, _ = echo(body, sign)
    rt = body.rt
    return rt.substrate.belief_core.motion_forecast(motor, rt._clock, rt._clock + DT)[0]


def single_wire(channel):
    """Isolate one sensor and its real crystal on a fresh, small lattice."""
    bc = BeliefCore(512, k_bonds=16)
    rt = SimpleNamespace(substrate=Substrate(Hippocampus(), bc), body=Body(),
                         vestibular=Vestibular(bc.seed, bc.n), _clock=0.)
    body = RoomBody(rt, dual=True, effort=True)
    first = None
    for step in range(9):  # one initial pose, then four full cycles
        sign = 1 if step % 2 else -1
        history = packet(sign, 1, only=channel)
        if step:
            motor, prediction = echo(body, sign)
            bc.expect_motion(prediction)
        body._sense(history.body, DT / SUBSTEPS, loads=history.loads)
        rt._clock += DT
        bc.live_to(rt._clock)
        if step:
            result = bc.settle_motion(motor, DT)
            if step == 1:
                first = result
    return first, result.observed, echo(body, 1)[1]


def small_runtime(seed):
    # Only the initial lattice size is reduced. The bundle writer and loader
    # operate normally, outside this context and on separate Runtime instances.
    substrate = Substrate(Hippocampus(), BeliefCore(512, seed=seed, k_bonds=16))
    with patch.object(Substrate, "fresh", return_value=substrate):
        return Runtime(auto_load=False)


class LoadMemoryTests(TestCase):
    def test_each_load_alone_can_teach_a_signed_change(self):
        self.assertEqual(len(set(LOAD_SENSES)), 30)
        for channel in LOAD_SENSES:
            with self.subTest(channel=channel):
                first, reverse, learned = single_wire(channel)
                self.assertGreater(float(first.observed.norm()), 0.)
                self.assertEqual(float(first.expected.norm()), 0.)
                torch.testing.assert_close(first.observed, -reverse)
                before = relative_error(first.expected, first.observed)
                self.assertLess(relative_error(learned, first.observed), before)
                self.assertGreater(relative_error(learned, reverse), before)

    def test_same_actuation_learns_opposite_loads_and_survives_bundle(self):
        frame = np.zeros(SHAPE, np.uint8)
        obs = Observation(frame, frame, {}, np.zeros(2205, np.float32))
        trials = []
        for wiring in (1, -1):
            rt = small_runtime(42)
            body = RoomBody(rt, dual=True, effort=True)
            body.respond(obs, packet(-1, wiring))
            for sign in (1, -1) * 4:
                # The real room path also includes eyes, hearing and actuator load.
                before = forecast(body, sign)
                body.respond(obs, packet(sign, wiring))
                sample = body.motion_sample
                torch.testing.assert_close(sample.expected, before)
            motor, predicted = echo(body, 1)

            with TemporaryDirectory() as folder:
                path = Path(folder) / "load.baddle"
                saved = rt.save(path, activate=False)
                self.assertTrue(saved["ok"], saved)
                fresh = small_runtime(93)
                self.assertIsNone(fresh.substrate.belief_core.MM)
                loaded = fresh.load(path, activate=False)
                self.assertTrue(loaded["ok"], loaded)
            restored = RoomBody(fresh, dual=True, effort=True)
            _, recalled = echo(restored, 1)
            # The binary bundle stores the real and imaginary parts in float16.
            self.assertLess(relative_error(fresh.substrate.belief_core.MM, rt.substrate.belief_core.MM), 1.e-3)
            self.assertLess(relative_error(recalled, predicted), 1.e-3)
            # First test after loading. The entire comparison precedes the next MM write.
            restored.respond(obs, packet(-1, wiring))
            before = forecast(restored, 1)
            restored.respond(obs, packet(1, wiring))
            test = restored.motion_sample
            torch.testing.assert_close(test.expected, before)
            self.assertLess(relative_error(test.expected, test.observed), 1.)
            self.assertGreater(relative_error(test.expected, sample.observed), 1.)
            self.assertLess(relative_error(recalled, test.observed), 1.)
            self.assertGreater(relative_error(recalled, sample.observed), 1.)
            trials.append((motor, recalled, test.observed))

        (drive_a, pred_a, measured_a), (drive_b, pred_b, measured_b) = trials
        torch.testing.assert_close(drive_a, drive_b)
        torch.testing.assert_close(measured_a, -measured_b)
        self.assertGreater(relative_error(pred_a, measured_b), 1.)
        self.assertGreater(relative_error(pred_b, measured_a), 1.)
        # Swapping the load wires also changes the pre-action front.
        self.assertLess(float((pred_a.conj() @ pred_b).real), 0.)

    def test_identical_context_and_opposite_load_changes_are_exactly_odd(self):
        readings = []
        for wiring in (1, -1):
            bc = BeliefCore(512, seed=42, k_bonds=16)
            fixed, load = bc._motor_port("fixture")
            m = bc.motor_source(["terminal"], [.25], change=[3.])
            for _ in range(8):
                bc.release_motion()
                bc._turn([(fixed, .5)], .5)
                bc.open_motion(m, 0., DT)
                bc._turn([(fixed, .5), (wiring*load, .75)], 1.25)
                bc.settle_motion(m, DT)
            readings.append(bc.motor_echo(["terminal"], [.25], change=[3.])[1])
        self.assertGreater(float(readings[0].norm()), 0.)
        self.assertLess(relative_error(readings[0], -readings[1]), 1.e-4)
