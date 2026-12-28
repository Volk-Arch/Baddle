"""Motor and retinal waves meet without a designated target or named effector."""
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch

from memory.core import GRAIN_S
from memory.field import BeliefCore
from memory.perirhinal import Familiarity
from scripts.mentor_life import FovealTrace
from scripts.vision_probe import expose, image
from vision.look import Vision
from world.room import RoomBody, couple_drive, emission
from world.room_link import DT


class EyeReturn(TestCase):
    def setUp(self):
        self.bc = BeliefCore(512, k_bonds=16)

    def test_light_alone_recalls_unlabelled_drive_and_sign_after_sleep(self):
        # The rig controls two independent translations. Neither its
        # coordinates nor the assignment of the two wires enter the eye.
        def frames(axis, sign, seed):
            shift = [0, 0]
            shift[axis] = 6 * sign
            fixed, moved = image((0, 0), seed=seed), image(tuple(shift), seed=seed)
            v = Vision()
            expose(v, fixed, right=fixed)
            return expose(v, fixed, right=fixed), expose(v, moved, right=moved)

        def flash(bc, view, t):
            bc.retina(view["current"], t, t + DT)
            bc.retina(view["contrast"], t, t + DT, spatial=True)
            bc.live_to(t + DT)
            return t + DT

        trials = [(axis, sign) for axis in (0, 1) for sign in (1, -1)]
        practice = [frames(*trial, seed=10) for trial in trials]
        unseen = [frames(*trial, seed=11)[1] for trial in trials]
        ports = ("a", "b")
        for wiring in ((0, 1), (1, 0)):
            bc = BeliefCore(512, k_bonds=16)
            couple_drive(bc, ports)
            rng = np.random.default_rng(42)
            t = 0.
            for _ in range(3):
                for j in rng.permutation(len(trials)):
                    axis, sign = trials[j]
                    drive = .65 * sign * np.eye(2)[wiring[axis]]
                    stroke, slope = emission(bc, np.zeros(2), drive)
                    motor = bc.motor_source(ports, stroke, change=slope)
                    bc.release_motion()
                    before, after = practice[j]
                    t = flash(bc, before, t)
                    bc.open_motion(motor, t, t + DT)
                    t = flash(bc, after, t)
                    bc.settle_motion(motor, DT, optical_change=(after["current_change"], after["contrast_change"]))

            bc.wake_at(t + 7200., slept=7200.)
            basis = []
            for drive in np.eye(2):
                stroke, slope = emission(bc, np.zeros(2), drive)
                basis.append(bc.motor_echo(ports, stroke, change=slope)[1])
            readout = torch.stack(basis).conj()
            for (axis, sign), view in zip(trials, unseen):
                delta = sum(bc.optical_changes(view["current_change"], view["contrast_change"]))
                response = (readout @ delta).real
                self.assertEqual(int(response.abs().argmax()), wiring[axis])
                self.assertGreater(sign * float(response[wiring[axis]]), 0.)

    def test_foveal_comparison_freezes_the_earlier_expectation_and_background(self):
        bc, cortex = self.bc, Familiarity()
        a, b = np.eye(2, 32)[:, None, :]
        trace = FovealTrace()
        target = bc._z(bc.project(cortex.codes(b)[0]))
        bc._pending = target.clone()
        self.assertIsNone(trace.compare(bc, cortex, a, continuous=True))
        # Change the adaptation and reverse the target between exposures.
        # The old target should still give a positive approach on the next view.
        cortex.code(a[0])
        bc._pending.neg_()
        measured = trace.compare(bc, cortex, b, continuous=False)
        self.assertFalse(measured["continuous"])
        self.assertAlmostEqual(measured["after"], 1., places=5)
        self.assertGreater(measured["gain"], .5)
        self.assertEqual(cortex._n, 1)
        torch.testing.assert_close(bc.expectation(), -target)
        self.assertIsNone(bc.MM)
        same = trace.compare(bc, cortex, b, continuous=True)
        self.assertAlmostEqual(same["gain"], 0., places=5)
        self.assertIsNone(trace.compare(bc, cortex, b*0, continuous=True))
        self.assertIsNone(trace.compare(bc, cortex, a, continuous=True))

    def test_unmet_prediction_is_available_at_actual_gaze_time_only(self):
        bc = self.bc
        cue = bc._motor_port("arbitrary")[0]
        cues = torch.stack([cue, 1j*cue]).angle().cpu().numpy()
        bc.expect_motion(bc._lat.hop(cue))
        response = bc.settle_motion(None, DT)
        self.assertIsNone(bc._efference)
        self.assertIsNone(bc.expectation())
        self.assertFalse(response.observed.any())
        self.assertTrue(bc.orienting())
        self.assertGreater(*bc.orient(cues))
        self.assertEqual(bc.motor_flow(["actuator"], DT), [0.])
        bc.live_to(GRAIN_S)
        self.assertFalse(bc.orienting())
        np.testing.assert_allclose(bc.orient(cues), 1.)

    def test_cancellation_uses_the_actual_phase_of_each_retinal_candidate(self):
        bc = self.bc
        cues = np.random.default_rng(4).uniform(0., 2*np.pi, (48, bc.n))
        modes = torch.stack([bc._lat.hop(bc._z(p)) for p in cues])
        bc.expect_motion(modes[0])
        bc._turn([(bc._z(cues[0]), 1.)], 1.)
        measured = bc.settle_motion(None, DT)
        expected = (1. - bc._projection(measured.cancelled, modes)).clamp_min(0.).square()
        np.testing.assert_allclose(bc.orient(cues), expected.cpu().numpy(), atol=2.e-6)

    def test_motion_direction_and_site_survive_a_learned_round_trip(self):
        bc = self.bc
        # Learn different changes for two unrelated actuators. Equal physical
        # contrast in both apertures at test time, only the emitted wave differs.
        fields = np.zeros((2, 4, 5), dtype=np.complex64)
        fields[0, 1, 4], fields[1, 2, 0] = 1j, -1.
        ports = ["a", "b"]
        for command, field in zip(np.eye(2), fields):
            bc.wake_at(0.)
            bc.retina(field, 0., GRAIN_S)
            bc.live_to(GRAIN_S)
            seen = bc.sensory_front()
            for _ in range(36):
                m, prediction = bc.motor_echo(ports, command)
                bc.motor_return(m, seen - prediction, DT)
        for command, field in zip(np.eye(2), fields):
            bc.wake_at(0.)
            both = fields.sum(0)
            self.assertIsNone(bc.retinal_return(both))
            bc.expect_motion(bc.motor_echo(ports, command)[1])
            bc.retina(both, 0., GRAIN_S)
            bc.live_to(GRAIN_S)
            result = bc.settle_motion(None, DT)
            self.assertGreater(float(result.cancelled.norm()), 0.)
            before = bc.sensory_front().clone()
            gain = bc.retinal_return(both)
            self.assertGreater(gain.max(), .15)
            self.assertEqual(gain.argmax(), abs(field).argmax())
            self.assertTrue((gain[both == 0] == 0).all())
            self.assertLessEqual(gain.sum(), 1.)
            self.assertFalse(bc.retinal_return(-field).any())
            self.assertIsNone(bc.retinal_return(0*field))
            torch.testing.assert_close(bc.sensory_front(), before)
            bc.release_motion()
            self.assertIsNone(bc.retinal_return(field))

    def test_comparison_stops_across_camera_changes_and_saccades(self):
        vision = Vision()
        a, b = image((-96, 0)), image((-90, 0))
        self.assertIsNone(expose(vision, a)["current_change"])
        x = expose(vision, b)
        self.assertIsNone(x["current_change"])
        y = expose(vision, a)
        np.testing.assert_allclose(y["current_change"], y["current"]-x["current"])
        self.assertIsNone(expose(vision, b, jump=True)["current_change"])
        self.assertIsNone(expose(vision, a)["current_change"])
        vision.interrupt()
        self.assertIsNone(expose(vision, b)["current_change"])

    def test_actual_orbital_angle_not_held_target_enters_mm(self):
        bc = self.bc
        rt = SimpleNamespace(substrate=SimpleNamespace(belief_core=bc), _clock=0.,
                             gaze=SimpleNamespace(eye=(.3, -.15), held=(-.5, 0.)))
        body = RoomBody(rt, dual=True)
        body._sense_eye()
        bc.live_to(DT)
        self.assertIn("тело:room.eye_x.1", bc)
        self.assertIn("тело:room.eye_y.-1", bc)
        self.assertNotIn("тело:room.eye_x.-1", bc)
        self.assertGreater(float(bc.sensory_front().norm()), 0.)
        self.assertEqual(len(body.channels), 12)
