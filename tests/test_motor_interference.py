"""No source labels. Only the emitted wave and the measured change meet."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from house.runtime import Runtime
from memory.core import GRAIN_S, THING
from memory.field import BeliefCore
from world.room import RoomBody
from world.room_link import DT, PORTS, SENSES, SHAPE, SUBSTEPS, DriveHistory, Observation


class InterferenceTests(TestCase):
    def setUp(self):
        self.bc = BeliefCore(n_units=512, k_bonds=16)
        self.z = self.bc._motor_port("unlabelled")[0]
        self.p = self.bc._lat.hop(self.z)
        self.ports = ["a"]

    def measure(self, prediction, first, second):
        bc = self.bc
        bc._turn([(self.z, .25)], .25)
        before = bc.sensory_front().clone()
        bc.expect_motion(prediction)
        # A quadrature signal gives exact real orthogonality even at small n.
        bc._turn([(self.z, .25 + first), (1j*self.z, second)], .25 + first + second)
        raw = bc.sensory_front().clone()
        result = bc.settle_motion(None, DT)
        torch.testing.assert_close(result.error, result.residual - result.unmet)
        torch.testing.assert_close(bc.sensory_front(), raw)
        torch.testing.assert_close(bc.return_front(), before + result.residual)
        self.assertIsNone(bc.settle_motion(None, DT))
        self.assertIsNone(bc._pending)
        self.assertIsNone(bc._absorbed)
        return result

    def test_only_the_explained_part_of_a_simultaneous_change_cancels(self):
        bc = self.bc
        result = self.measure(self.p, 1., .6)
        torch.testing.assert_close(result.cancelled, self.p)
        torch.testing.assert_close(result.residual, .6j*self.p)
        torch.testing.assert_close(result.unmet, self.p * 0)
        cues = torch.stack([self.z, 1j*self.z]).angle().cpu().numpy()
        gains = bc.orient(cues)
        self.assertLess(gains[0], .02)
        self.assertGreater(gains[1], .99)
        bc.live_to(GRAIN_S)
        self.assertFalse(bc.orienting())
        self.assertFalse(bc.return_front().any())

    def test_silence_mismatch_opposition_and_no_drive(self):
        for p, own, external, cancelled in ((1, 0., 0., 0.), (1, 0., 1., 0.),
                                            (-1, 1., 0., 0.), (0, 1., .5, 0.),
                                            (1, .25, 0., .25), (.5, 1., 0., .5)):
            with self.subTest(p=p, own=own, external=external):
                result = self.measure(p*self.p, own, external)
                torch.testing.assert_close(result.cancelled, cancelled*self.p)
                torch.testing.assert_close(result.unmet, (p-cancelled)*self.p)
                torch.testing.assert_close(result.residual, (own-cancelled+1j*external)*self.p)
                self.assertLessEqual(float(result.residual.norm()), float(result.observed.norm()) + 1e-5)

    def test_unfulfilled_mode_cannot_leak_into_an_independent_sensation(self):
        result = self.measure(self.p + 1j*self.p, 1., 0.)
        torch.testing.assert_close(result.cancelled, self.p)
        torch.testing.assert_close(result.residual, self.p*0)
        torch.testing.assert_close(result.unmet, 1j*self.p)
        torch.testing.assert_close(result.error, -1j*self.p)

    def test_a_fading_contact_uses_the_previous_mode_with_opposite_sign(self):
        b = self.bc
        b._turn([(self.z, 1.)], 1.)
        b.expect_motion(-.75*self.p)
        b._turn([(self.z, .25)], .25)
        result = b.settle_motion(None, DT)
        torch.testing.assert_close(result.cancelled, -.75*self.p)
        torch.testing.assert_close(result.residual, self.p*0)

    def test_no_motor_self_excitation_and_blocked_prediction_still_unlearns(self):
        bc = self.bc
        for _ in range(32):
            m, p = bc.motor_echo(self.ports, [1.])
            bc.motor_return(m, self.p - p, DT)
        m, p = bc.motor_echo(self.ports, [1.])
        self.assertGreater(float(p.norm()), 0.)
        bc.expect_motion(p)
        self.assertEqual(bc.motor_flow(self.ports, DT), [0.])
        with patch.object(bc, "motor_return", wraps=bc.motor_return) as write:
            result = bc.settle_motion(m, DT)
            write.assert_called_once()
            torch.testing.assert_close(write.call_args.args[1], -p)
            self.assertIsNone(bc.settle_motion(m, DT))
        self.assertFalse(result.residual.any())
        self.assertFalse(bc.return_front().any())
        self.assertEqual(bc.motor_flow(self.ports, DT), [0.])
        self.assertLess(float(bc.motor_echo(self.ports, [1.])[1].norm()), float(p.norm()))

    def test_same_raw_sight_and_memory_different_return_and_motor_current(self):
        bc = self.bc
        for _ in range(32):
            m, p = bc.motor_echo(self.ports, [1.])
            bc.motor_return(m, self.p - p, DT)
        p = bc.motor_echo(self.ports, [1.])[1]
        readings = []
        for prediction in (p, p*0):
            b = BeliefCore.from_dict(bc.to_dict())
            b.expect_motion(prediction)
            b.input(THING, self.z.angle().cpu().numpy(), 0., DT, key="вещь:0")
            b.live_to(DT)
            result = b.settle_motion(None, DT)
            readings.append((b, result, b.motor_flow(self.ports, DT)[0]))
        (a, actual, on), (b, control, off) = readings
        for x, y in [(a.H, b.H), (a.sensory_front(), b.sensory_front()),
                     (a.MM, b.MM), (a.ME, b.ME), (a.MA, b.MA)]:
            torch.testing.assert_close(x, y)
        self.assertLess(float(actual.residual.norm()), float(control.residual.norm()))
        self.assertGreater(on, off)
        # ME receives this return only once, without replacing the raw front.
        filtered = a.return_front().clone()
        with patch.object(a, "_reflection", wraps=a._reflection) as reflect:
            a.live_to(a.lived_to + GRAIN_S)
            # The final 10 ms of light also meet the next grain and can
            # cause a second read of ME, after propagation of the old front.
            sources = [call.args[0] for call in reflect.call_args_list]
            torch.testing.assert_close(sources[0], filtered)
            self.assertEqual(sum(torch.allclose(u, filtered) for u in sources), 1)
        self.assertIsNone(a._matched)

    def test_sleep_discards_in_flight_and_confirmed_waves(self):
        bc = self.bc
        self.measure(self.p, 1., 0.)
        bc.expect_motion(self.p)
        bc.wake_at(0., slept=60.)
        self.assertIsNone(bc.settle_motion(None, DT))
        self.assertFalse(bc.orienting())
        self.assertFalse(bc.return_front().any())


class RoomBoundaryTests(TestCase):
    def test_one_meeting_per_exposure_precedes_next_gaze_and_motor_read(self):
        rt = Runtime(auto_load=False)
        bc = rt.substrate.belief_core
        body = RoomBody(rt)
        image = np.zeros(SHAPE, np.uint8)
        rows = np.full((SUBSTEPS, len(SENSES)), .1, dtype=np.float32)
        obs = Observation(image, image, dict(zip(SENSES, rows[-1])), np.zeros(2205, np.float32))
        body.respond(obs, DriveHistory(np.zeros((SUBSTEPS, len(PORTS))), rows, 0))
        order = []

        def trace(name, method):
            def wrapper(*args, **kwargs):
                order.append(name)
                return method(*args, **kwargs)
            return wrapper

        with patch.object(bc, "expect_motion", trace("copy", bc.expect_motion)), \
                patch.object(bc, "settle_motion", trace("settle", bc.settle_motion)), \
                patch.object(bc, "_turn", trace("sense", bc._turn)), \
                patch.object(rt.gaze, "next", trace("eye", rt.gaze.next)), \
                patch.object(bc, "motor_flow", trace("drive", bc.motor_flow)):
            body.respond(obs, DriveHistory(np.full((SUBSTEPS, len(PORTS)), .3), rows*2, 0))
        self.assertGreater(order.count("sense"), 1)
        self.assertEqual(order, ["copy"] + ["sense"]*order.count("sense") + ["settle", "eye", "drive"])
        self.assertEqual(body.updates, 1)
        self.assertEqual(body.comparison["residual"], body.comparison["observed"])
        body.watch(image)
        self.assertIsNone(body.comparison)
        self.assertIsNone(bc._efference)
        self.assertIsNone(bc._matched)
