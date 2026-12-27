"""Observable actuator commands from unlabelled receptor changes."""
from copy import copy
from unittest import TestCase

import torch

from memory.field import BeliefCore
from world.room_link import DT


class MotorWavePathTests(TestCase):
    ports = ["unassigned"]

    def prepare(self, polarity):
        bc = self.bc = BeliefCore(n_units=512, k_bonds=16)
        self.a, self.b = bc._motor_port("unrelated")
        change = bc._lat.hop(self.b) - bc._lat.hop(self.a)
        for _ in range(32):
            motor, prediction = bc.motor_echo(self.ports, [polarity])
            bc.motor_return(motor, change - prediction, DT)

    def present(self, first, second, *, motor=None, prediction=None):
        bc = self.bc
        bc.wake_at(0.)
        if first is not None:
            bc._turn([(first, 1.)], 1.)
        bc.expect_motion(prediction)
        bc._turn([(second, 1.)], 1.)
        bc.settle_motion(motor, DT)
        # Interrogate the drive before the apparatus has moved. No additional
        # expectation, reward, posture or prior actuator inertia is supplied.
        return copy(bc).motor_flow(self.ports, DT)[0]

    def test_reversal_of_either_experience_or_observed_order_reverses_the_actuator(self):
        for polarity in (1., -1.):
            self.prepare(polarity)
            bc = self.bc
            untouched = bc.MM.clone()
            for first, second, order in ((self.a, self.b, 1.), (self.b, self.a, -1.)):
                drive = self.present(first, second)
                self.assertGreater(drive * order * polarity, 0.)
                muted = copy(bc)
                muted.MM = muted._MM_tot = None
                self.assertEqual(muted.motor_flow(self.ports, DT), [0.])
                # The same two exposures with zero emitted power.
                self.assertAlmostEqual(drive, self.present(first, second, prediction=0.*self.a))
            self.assertTrue(torch.equal(untouched, bc.MM))

    def test_first_view_fixed_view_confirmed_change_and_reset_cannot_supply_work(self):
        self.prepare(1.)
        self.assertEqual(self.present(None, self.b), 0.)
        self.assertEqual(self.present(self.b, self.b), 0.)
        bc = self.bc
        # A quadrature pair has zero real overlap even on small lattices.
        change = bc._lat.hop(1j*self.a) - bc._lat.hop(self.a)
        self.assertAlmostEqual(self.present(self.a, 1j*self.a, prediction=change), 0., places=4)
        self.assertGreater(self.present(self.a, self.b), 0.)
        bc.release_motion()
        self.assertEqual(bc.motor_flow(self.ports, DT), [0.])

    def test_a_first_motor_write_cannot_excite_itself(self):
        bc = self.bc = BeliefCore(n_units=512, k_bonds=16)
        first, second = bc._motor_port("unrelated")
        m, prediction = bc.motor_echo(self.ports, [1.])
        self.assertEqual(self.present(first, second, motor=m, prediction=prediction), 0.)
        self.assertGreater(float(bc.MM.norm()), 0.)
        self.assertGreater(self.present(first, second), 0.)

    def test_already_emitted_component_loads_the_actuator_in_both_directions(self):
        for polarity in (1., -1.):
            self.prepare(polarity)
            motor, prediction = self.bc.motor_echo(self.ports, [polarity])
            free = self.present(self.a, self.b, prediction=prediction)
            loaded = self.present(self.a, self.b, motor=motor, prediction=prediction)
            self.assertGreater((free - loaded) * polarity, 0.)

    def test_inertia_uses_only_current_present_during_each_interval(self):
        self.prepare(1.)
        self.present(self.a, self.b)
        bc = self.bc
        drive = bc.motor_current(None)
        twin = copy(bc)
        bc.motor_advance(drive, 3*DT)
        for _ in range(3):
            twin.motor_flow(self.ports, DT)
        torch.testing.assert_close(bc._motor_wave, twin._motor_wave)
        bc.wake_at(0.)
        self.assertEqual(bc.motor_flow(self.ports, DT), [0.])

    def test_vanishing_confirmation_cannot_remove_finite_background(self):
        self.prepare(1.)
        bc = self.bc
        bc.H.copy_(self.b)
        initial = bc.motor_current(None)
        bc._absorbed = self.b * 1.e-7
        torch.testing.assert_close(initial, bc.motor_current(None))
        bc._absorbed = self.b.clone()
        self.assertGreater(float((initial - bc.motor_current(None)).norm()), 0.)
