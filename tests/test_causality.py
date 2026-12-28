"""Causal ordering, polarity and reciprocity at the motor boundary."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from house.runtime import Runtime
from memory.field import BeliefCore
from scripts.causal_probe import assay
from scripts.record_cause import excitation
from world.room import RoomBody, emission
from world.room_link import DT, PORTS, SENSES, SUBSTEPS, DriveHistory, Observation


class BoundaryTests(TestCase):
    def test_a_velocity_crossing_zero_still_has_an_edge(self):
        bc = BeliefCore(n_units=256, k_bonds=16)
        idle = np.zeros(len(PORTS))
        x, edge = emission(bc, idle + 1/SUBSTEPS, idle)
        self.assertFalse(x.any())
        # Unit negative slope for one tick, zero for the rest of the
        # window. The signed equivalent must spend exactly one tick.
        self.assertTrue((edge < 0).all())
        np.testing.assert_allclose(edge**2 * DT, DT/SUBSTEPS)
        source, _ = bc.motor_echo(PORTS, x, change=edge)
        self.assertGreater(float(source.norm()), 0.)
        x, edge = emission(bc, idle + .2, idle + .2)
        self.assertFalse(edge.any())
        np.testing.assert_allclose(x, bc.motor_stroke(np.full((SUBSTEPS, len(PORTS)), .2), DT/SUBSTEPS))

    def test_later_motion_and_all_new_inputs_are_invisible_until_forecast(self):
        rt = Runtime(auto_load=False)
        bc = rt.substrate.belief_core
        body = RoomBody(rt)
        prior = bc._motor_port("arbitrary")[0]
        bc._turn([(prior, 1.)], 1.)
        opening = np.linspace(-.4, .4, len(PORTS))
        stroke, change = emission(bc, opening, opening)
        source, _ = bc.motor_echo(body.channels, stroke, change=change)
        bc.motor_return(source, prior, DT)

        class Exposed(Exception):
            pass

        def read(sign, first):
            body.last_drive = opening.copy()
            drive = np.full((SUBSTEPS, len(PORTS)), sign, dtype=np.float32)
            drive[0] = first
            senses = np.full((SUBSTEPS, len(SENSES)), .5 + .25 * sign)
            # No valid pixels or samples exist yet. Stop at the first sensation.
            with patch.object(bc, "expect_motion") as forecast, patch.object(body, "_sense", side_effect=Exposed):
                with self.assertRaises(Exposed):
                    body.respond(Observation(None, None, {}, None), DriveHistory(drive, senses, 0))
                forecast.assert_called_once()
                return forecast.call_args.args[0]

        a = read(1, opening)
        self.assertGreater(float(a.norm()), 0.)
        torch.testing.assert_close(read(-1, opening), a)
        self.assertFalse(torch.allclose(read(1, -opening), a))

    def test_balanced_external_stimuli_do_not_depend_on_scene(self):
        drive = excitation(101, seed=97)
        np.testing.assert_allclose(drive.sum(0), 0., atol=1e-12)
        self.assertTrue((np.ptp(drive, axis=0) > 0.).all())
        np.testing.assert_array_equal(drive, excitation(101, seed=97))


class LocalCurrentTests(TestCase):
    def setUp(self):
        self.bc = BeliefCore(n_units=256, k_bonds=16)
        self.change = self.bc._motor_port("sensor")[0]

    def test_same_bonds_conduct_the_directed_part_both_ways(self):
        bc = self.bc
        stroke = np.array([.8, -.2])
        ports = ["i", "j"]
        edge = np.array([-.1, .3])
        source, cold = bc.motor_echo(ports, stroke, change=edge)
        self.assertFalse(cold.any())
        self.assertIsNone(bc.MM)
        bc.motor_return(source, self.change, DT)
        forward = bc.motor_echo(ports, stroke, change=edge)[1]
        reversed_poles = bc.motor_echo(ports, -stroke, change=-edge)[1]
        torch.testing.assert_close(reversed_poles, -forward)
        odd = (forward - bc.motor_echo(ports, -stroke, change=edge)[1]) / 2
        direct = bc.motor_echo(ports, stroke)[1]
        torch.testing.assert_close(odd, direct)
        # Reciprocal work on the same MM. This is the component read by motor_flow.
        poles = bc._poles(ports)
        current = poles.new_tensor(stroke) @ poles / np.sqrt(2.)
        back = bc._read_hop(bc._MM_tot, self.change)
        torch.testing.assert_close(torch.vdot(odd, self.change), torch.vdot(current, back))
        self.assertGreater(float((forward - odd).norm()), 0.)

    def test_local_error_falls_then_a_blocked_response_removes_the_echo(self):
        bc = self.bc

        def expose(measurement):
            m, p = bc.motor_echo(["p"], [-.4], change=[.7])
            error = measurement - p
            bc.motor_return(m, error, DT)
            return float(error.norm())

        for observed in (self.change, self.change * 0):
            errors = [expose(observed) for _ in range(24)]
            self.assertGreater(errors[0], 0.)
            self.assertTrue(np.all(np.diff(errors) < 0.))

    def test_rewiring_a_receptor_reverses_the_prediction_without_a_port_map(self):
        bc = self.bc
        # A single anonymous actuator and a reversible transducer on the bench.
        # Only the measured consequence changes at the middle boundary.
        ports = ["unmapped"]
        for polarity in (1., -1.):
            for sign in [1., -1.] * 32:
                m, forecast = bc.motor_echo(ports, [0.], change=[sign])
                bc.motor_return(m, self.change * (sign * polarity) - forecast, DT)
            predicted = bc.motor_echo(ports, [0.], change=[1.])[1]
            agreement = (torch.vdot(predicted, self.change).real / bc.n).item()
            self.assertGreater(polarity * agreement, .7)

    def test_external_checkpoint_gets_no_feedback_even_from_the_training_prefix(self):
        bc = self.bc
        drive = np.repeat(excitation(30, 11)[:, None, :], SUBSTEPS, axis=1)
        waves = np.stack([x.cpu().numpy() for x in bc._motor_port("sensor")] * 15)
        with patch.object(bc, "motor_return", side_effect=AssertionError("feedback")), \
                patch.object(bc, "_age", side_effect=AssertionError("changed clock")):
            result = assay(waves, drive, bc.seed, bc._lat.k, skin=waves, frozen=bc)
        self.assertEqual(result["train"], 0)
        self.assertEqual(result["body_meter"]["matched"]["skill"], 0.)
        self.assertIsNone(bc.MM)
        with self.assertRaisesRegex(ValueError, "geometry"):
            assay(waves, drive, bc.seed + 1, bc._lat.k, frozen=bc)

    def test_exogenous_changes_alone_cannot_teach_a_motor_response(self):
        waves = np.stack([x.cpu().numpy() for x in self.bc._motor_port("sensor")] * 6)
        drive = np.zeros((len(waves), SUBSTEPS, len(PORTS)))
        result = assay(waves, drive, self.bc.seed, self.bc._lat.k)
        self.assertEqual(result["test"]["matched"]["power"], 0.)
        self.assertEqual(result["test"]["matched"]["skill"], 0.)
        self.assertGreater(result["test"]["passive"]["skill"], 0.)
        self.assertEqual(result["train"] + result["held"], len(waves) - 1)
