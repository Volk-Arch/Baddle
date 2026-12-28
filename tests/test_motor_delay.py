"""Interventions on wave timing and phase, without object names or a policy."""
from copy import deepcopy
from unittest import TestCase

import numpy as np
import torch

from memory.core import GRAIN_S
from memory.crystal import ScatteringPort
from memory.field import BeliefCore
from world.room import couple_drive, emission
from world.room_link import DT


class PropagationTests(TestCase):
    def setUp(self):
        self.b = BeliefCore(512, seed=31, k_bonds=16)
        self.x, self.y = self.b._motor_port("independent")

    def test_free_motor_current_carries_outgoing_power_in_the_source_phase(self):
        """Independently measure the outgoing flux with the lattice generator."""
        b = self.b
        ports = ["free"]
        couple_drive(b, ports)
        reference = (GRAIN_S * b._lat.omega * b._lat.weights).square().sum() / b.n
        torch.testing.assert_close(b._motor_coupling.reference_power, reference)
        b.H[0] = 1j
        first = b.motor_current(None)
        self.assertGreater(float(b.motor_output(ports, first).abs().max()), 0.)
        self.assertIsNone(b.MM)

        def check_flux():
            emitted = b._lat.velocity(b.H, area=b.medium.area) * GRAIN_S
            incident = b.motor_current(None)
            # Undo the common passive impedance, then compare total powers.
            power = incident.norm().square()
            torch.testing.assert_close(b.n * reference * power / (1. - power), emitted.norm().square(),
                                       atol=1.e-10, rtol=1.e-5)
            self.assertFalse(incident[1:].any())
            self.assertEqual(float(incident[0].real), 0.)
            self.assertGreater(float(incident[0].imag), 0.)

        check_flux()
        other = torch.zeros_like(b.H)
        neighbor = b._lat.neighbors[0, b._lat.weights[0].abs().argmax()]
        other[neighbor] = 1j
        b.medium.record(b.H, other)
        changed = b.motor_current(None)
        self.assertLess(float(changed.norm()), float(first.norm()))
        check_flux()
        b.H.neg_()
        torch.testing.assert_close(b.motor_current(None), -changed)

    def test_winding_reference_is_independent_of_learning_and_scene(self):
        for n in (512, 2048):
            b = BeliefCore(n, k_bonds=16)
            couple_drive(b, ["first", "second"])
            b.H.fill_(1.)
            self.assertAlmostEqual(float(b.motor_current(None).norm().square()), .5, places=5)
            b.medium.record(*b._motor_port("external"))
            deformed = b.motor_current(None)
            self.assertLess(float(deformed.norm().square()), .5)
            couple_drive(b, ["second", "first"])
            torch.testing.assert_close(deformed, b.motor_current(None))
            b.H.zero_()
            self.assertFalse(b.motor_current(None).any())

    def test_split_is_lossless_per_site_and_both_paths_are_local(self):
        for scale in (0., .3, 1., 100.):
            port = ScatteringPort(self.b._lat, scale * self.x)
            first, second = port.scatter(self.x, self.y)
            torch.testing.assert_close(first.abs().square() + second.abs().square(),
                                       self.x.abs().square() + self.y.abs().square())
            x, y = port.scatter(first, second, adjoint=True)
            torch.testing.assert_close(x, self.x)
            torch.testing.assert_close(y, self.y)

    def test_reversing_the_record_gives_the_full_adjoint_for_moving_context(self):
        # The physical return always travels forward in time. Only this
        # offline work integral presents a record backwards.
        lat = self.b._lat
        ports = [ScatteringPort(lat, self.b._motor_port(str(i))[0])
                 for i in range(4 * lat.delays[-1])]
        xs = [self.b._motor_port("x"+str(i))[0] for i in range(len(ports))]
        ys = [self.b._motor_port("y"+str(i))[0] for i in range(len(ports))]
        history = None
        work = 0.
        for port, x, y in zip(ports, xs, ys, strict=True):
            out, history = port.step(x, history)
            work += torch.vdot(out, y)
        history = None
        returned = 0.
        for port, x, y in zip(ports[::-1], xs[::-1], ys[::-1], strict=True):
            out, history = port.step(y, history, adjoint=True)
            returned += torch.vdot(x, out)
        torch.testing.assert_close(work, returned, atol=1e-4, rtol=1e-5)

    def test_dark_path_has_no_instantaneous_leak_and_no_permanent_storage(self):
        b = self.b
        # Destructive interference at the direct output.
        port = ScatteringPort(b._lat, -torch.ones_like(self.x))
        first, history = port.step(self.x, None)
        self.assertFalse(first.any())
        later = []
        for _ in range(b._lat.delays[-1]+1):
            out, history = port.step(first, history)
            later.append(out)
        self.assertGreater(float(later[0].norm()), 0.)
        self.assertFalse(later[-1].any())
        self.assertFalse(torch.stack(history).any())

    def test_reading_forecast_and_cutting_a_grain_cannot_advance_a_wave(self):
        b = self.b
        b.couple_motor(["one"], 1., 1.)
        b._turn([(self.x, .5)], .5)
        b.open_motion(self.y, 0., GRAIN_S)
        self.assertIsNone(b._outward)
        b.settle_motion(self.y, GRAIN_S)
        saved = torch.stack(b._outward)
        for _ in range(3):
            b.motion_forecast(None, GRAIN_S, 4*GRAIN_S)
            b.motor_current(self.x)
        self.assertTrue(torch.equal(torch.stack(b._outward), saved))
        self.assertIsNone(b._inward)
        with b.motor_interval(0., GRAIN_S/2):
            b.live_to(GRAIN_S/2)
        self.assertIsNone(b._inward)
        with b.motor_interval(GRAIN_S/2, GRAIN_S):
            b.live_to(GRAIN_S)
        self.assertIsNotNone(b._inward)
        self.assertFalse(torch.equal(torch.stack(b._outward), saved))
        b.wake_at(0., slept=7200.)
        self.assertIsNone(b._outward)
        self.assertIsNone(b._inward)
        self.assertIsNone(b._travelling)

    def test_a_late_observation_teaches_the_earlier_sign_and_survives_sleep(self):
        b = self.b
        m = b.motor_source(["one"], [.25], change=[3.])
        dt = 3 * GRAIN_S
        target = b._lat.hop(self.y)

        def episode(sign, learn):
            b.release_motion()
            b._turn([(self.x, .4)], .4)
            b.open_motion(m*sign, 0., dt)
            immediate = b.settle_motion(m*sign, dt)
            b.open_motion(None, dt, 2*dt)
            delayed = b._efference[1]
            if learn:
                b._turn([(self.x, .4), (sign*self.y, 1.)], 1.4)
                result = b.settle_motion(None, dt)
                torch.testing.assert_close(result.observed, target*sign)
            return [float((p.conj() @ target).real/b.n)*sign for p in (immediate.expected, delayed)]

        self.assertEqual(episode(1., True), [0., 0.])
        for sign in (-1., 1.) * 16:
            episode(sign, True)
        for sign in (-1., 1.):
            b.wake_at(0., slept=7200.)
            now, late = episode(sign, False)
            self.assertGreater(late, abs(now))
            self.assertGreater(late, 0.)
        b.release_motion()
        self.assertFalse(b.motion_forecast(None, 0., dt)[0].any())

    def test_identical_opening_can_have_opposite_immediate_effects(self):
        b = self.b
        m = b.motor_source(["one"], [.25], change=[3.])
        target = b._lat.hop(self.y)
        for sign in (1., -1.) * 24:
            b.release_motion()
            b._turn([(sign*self.x, 1.)], 1.)
            b.open_motion(m, 0., GRAIN_S)
            b._turn([(sign*self.x, 1.), (sign*self.y, 1.)], 2.)
            b.settle_motion(m, GRAIN_S)
        b.wake_at(0., slept=7200.)
        for sign in (-1., 1.):
            b._turn([(sign*self.x, 1.)], 1.)
            forecast = b.motion_forecast(m, 0., GRAIN_S)[0]
            self.assertLess(float((forecast - sign*target).norm()), float(target.norm()))
            b.couple_motor(["one"], .25, 3.)
            # Changing the desired sensory displacement reverses work on
            # the same winding. No body model or trajectory is supplied.
            for direction in (1., -1.):
                current = b.motor_current(direction * self.y)
                work = float(b.motor_output(["one"], current)[0])
                self.assertGreater(work * direction * sign, 0.)


def optical_displacement(seed):
    """One free coordinate. The examiner alone knows its value.

    The motor terminals are calibrated like the room. Two unlabelled
    optical currents share the eye. The first rotates with the coordinate,
    the second stays fixed. There is no restoring spring in this apparatus.
    """
    b = BeliefCore(512, seed=seed, k_bonds=16)
    ports = ["port"]
    couple_drive(b, ports)
    rng = np.random.default_rng(seed)
    phase, phi = rng.uniform(0., 2*np.pi, (2, 16))
    axis = rng.uniform(-2., 2., 16)
    fixed = .2 * np.exp(1j*phase)
    clock = 0.

    def expose(theta, seconds=GRAIN_S):
        nonlocal clock
        t0, t1 = clock, clock + seconds
        clock = t1
        b.retina(.2 * np.exp(1j*(phi + theta*axis)), t0, t1)
        b.retina(fixed, t0, t1)
        with b.motor_interval(t0, t1):
            b.live_to(t1)

    # Match the window of the physical electrode. The reset between
    # trials is not a motor effect.
    for sign in (1., -1.) * 12:
        b.release_motion()
        expose(0., DT)
        drive = np.array([.25 * sign])
        stroke, slope = emission(b, drive * 0., drive)
        motor = b.motor_source(ports, stroke, change=slope)
        b.open_motion(motor, clock, clock + DT)
        expose(.25 * sign, DT)
        b.settle_motion(motor, DT)
    for _ in range(120):
        expose(0.)
    b.wake_at(0., slept=7200.)
    frozen = b.to_dict()

    def trial(theta, mode):
        nonlocal b, clock
        b = BeliefCore.from_dict(deepcopy(frozen))
        b.wake_at(0.)
        couple_drive(b, ports)
        clock = 0.
        if mode == "no_mm":
            b.MM = b._MM_tot = None
        if mode == "no_rest":
            incident = b._motor_incident
            b._motor_incident = lambda rest, elastic: incident(None, elastic)
        # Probe the retained motor mapping without new motor lessons.
        for _ in range(80):
            expose(theta)
            theta += GRAIN_S * b.motor_flow(ports)[0]
        return theta

    return {mode: [trial(theta, mode) for theta in (-.8, 0., .8)]
            for mode in ("full", "no_rest", "no_mm")}


class RecoveryTests(TestCase):
    def test_learned_optical_mismatch_does_work_after_sleep_in_both_directions(self):
        data = optical_displacement(11)
        for index in (0, 2):
            error = abs(data["full"][index])
            self.assertLess(error, .8)
            for control in ("no_rest", "no_mm"):
                self.assertLess(error, abs(data[control][index]))
                # Remove spontaneous drift measured at zero displacement.
                self.assertLess(abs(data["full"][index] - data["full"][1]),
                                abs(data[control][index] - data[control][1]))
