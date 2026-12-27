"""The actuator transducer and its MM return agree on virtual work."""
from unittest import TestCase

import torch

from scripts.interruption_probe import new_core, PORT, DT
from scripts.port_reciprocity import Port, emit, experiment, work
from scripts.mentor_life import ExpectationTrace
from world.room import couple_drive


class PortReciprocityTests(TestCase):
    def test_coupled_return_uses_the_actual_opening_and_leaves_direct_noise_alone(self):
        bc = new_core(2)
        port = Port(bc)
        couple_drive(bc, PORT)
        base, response = (v / bc.n for v in bc._motor_port("other"))
        y = bc.motor_output(PORT, base+response, base)
        expected = work(port.difference, base) + work(port.opening, response)
        self.assertAlmostEqual(float(y.item()), float(torch.tanh(torch.tensor(expected))), places=6)
        direct = (bc._poles(PORT).conj() @ base).real.tanh()
        torch.testing.assert_close(bc.motor_output(PORT, base, base), direct)
        bc.H.copy_(base)
        for _ in range(5):
            actual = bc.motor_flow(PORT, DT)
            torch.testing.assert_close(bc._motor_wave, bc._direct_wave)
            self.assertAlmostEqual(actual[0], float((bc._poles(PORT).conj() @ bc._motor_wave).real.tanh().item()))

    def test_observer_and_control_use_identical_inertia_and_opening(self):
        bc = new_core(0)
        couple_drive(bc, PORT)
        z = bc._motor_port("pattern")[0]
        bc._turn([(z, 1.)], 1.)
        motor, prediction = emit(bc, 0., .3)
        bc.motor_return(motor, bc._lat.hop(z) - prediction, DT)
        bc.H.copy_(bc._motor_port("noise")[0])
        bc._pending = .02*z
        bc.motor_flow(PORT, DT)
        prior = bc._motor_wave, bc._direct_wave, bc._opening
        output = bc.motor_flow(PORT, DT)
        effect = ExpectationTrace().read(bc, PORT, 2*DT)["delta"][0]
        bc._motor_wave, bc._direct_wave, bc._opening = prior
        bc._pending = None
        self.assertAlmostEqual(output[0]-bc.motor_flow(PORT, DT)[0], effect, places=5)
        bc.wake_at(0.)
        self.assertEqual(bc._direct_wave, 0.)
        self.assertEqual(bc._opening, 0.)
        self.assertEqual(bc.motor_flow(PORT, DT), [0.])

    def test_learned_inertia_opposes_only_the_change_in_opening(self):
        bc = new_core(0)
        couple_drive(bc, PORT)
        response = bc._motor_port("pattern")[0]
        port = Port(bc)
        wave = port.opening / port.opening.norm().square()
        direct = wave*0.
        free = bc.motor_output(PORT, wave, direct)
        self.assertGreater(free.item(), 0.)
        bc.motor_return(port.opening, response, DT)
        step = bc.motor_output(PORT, wave, direct)
        self.assertGreater(step.item(), 0.)
        self.assertLess(step.item(), free.item())
        reflected = emit(bc, -1., 0.)[1]
        torch.testing.assert_close(step*(1+reflected.norm().square()/bc.n), free)
        torch.testing.assert_close(bc.motor_output(PORT, wave, direct, previous=free), free)
        torch.testing.assert_close(bc.motor_output(PORT, -wave, direct), -step)
        self.assertFalse(bc.motor_output(PORT, direct, direct).any())

    def test_unit_perturbation_changes_the_next_emission_as_well(self):
        bc = new_core(0)
        port = Port(bc)
        first, second = bc._motor_port("independent")
        for delta in (-.25, .25):
            entry = emit(bc, -.7, .3 + delta)[0] - emit(bc, -.7, .3)[0]
            exit_ = emit(bc, .3 + delta, -.2)[0] - emit(bc, .3, -.2)[0]
            actual = work(entry, first) + work(exit_, second)
            expected = delta * port.project(first, second)["pair"] / port.pulse_scale
            self.assertAlmostEqual(actual, expected, delta=2.e-4)

    def test_slope_cancels_for_a_steady_return(self):
        bc = new_core(1)
        port = Port(bc)
        steady = emit(bc, 1., 1.)[0]
        torch.testing.assert_close(port.opening + port.closing, steady)
        self.assertAlmostEqual(work(port.common, steady), 0., delta=1.e-4)
        self.assertGreater(work(port.common, port.opening), 0.)
        self.assertLess(work(port.common, port.closing), 0.)

    def test_signed_work_reverses_with_both_contact_and_wiring(self):
        result = experiment(1)
        seen = set()
        for row in result["trials"]:
            flux = row["work"]
            self.assertAlmostEqual(flux["expected"], flux["returned"], delta=2.e-5)
            for p in row["projections"].values():
                self.assertAlmostEqual(p["output"] - p["without"], p["effect"])
                self.assertAlmostEqual(p["output"] - p["without_path"], p["path_effect"])
            if row["case"] == "interrupted":
                seen.add((row["side"], row["wiring"]))
                self.assertGreater(row["side"] * row["wiring"] * flux["returned"], 0.)
        self.assertEqual(seen, {(1, 1), (1, -1), (-1, 1), (-1, -1)})
