"""Causal integration, free activity and the read-only clocks of the observer."""
from unittest import TestCase

import numpy as np
import torch

from memory.field import BeliefCore, GRAIN_S, THING, WORD
from memory.thought import Thought, GOES
from scripts.crystal_times import measure


class CrystalTimesTests(TestCase):
    def test_geometry_sets_rates_and_free_emissions_have_different_lifetimes(self):
        slow, fast = measure()
        for sample in (slow, fast):
            self.assertAlmostEqual(sample["measured_rad_s"], sample["predicted_rad_s"], places=4)
            self.assertEqual(sample["first_onset_s"], GRAIN_S)
            self.assertIsNotNone(sample["first_emission_s"])
        self.assertLess(abs(slow["measured_rad_s"]), abs(fast["measured_rad_s"]))
        self.assertGreater(slow["first_emission_s"], fast["first_emission_s"])

    def test_an_unchanged_field_cannot_know_the_origin_of_world_time(self):
        bc = BeliefCore(512, k_bonds=16)
        ports = ["motor"]
        self.assertEqual(bc.motor_flow(ports), [0.])
        z = bc._poles(ports)[0]
        bc.H.copy_(z)
        drive = bc.motor_current(None)
        bc.wake_at(7.35)
        bc.H.copy_(z)
        torch.testing.assert_close(bc.motor_current(None), drive)
        for t in (.03, .2, 2.):
            response = bc.motor_response(0., drive, t)
            overlap = (drive.conj() @ response)
            self.assertAlmostEqual(float(overlap.imag), 0., places=6)
            self.assertGreater(float(overlap.real), 0.)
            self.assertLess(float(response.norm()), float(drive.norm()))

    def test_motor_terminal_is_the_adjoint_for_work_per_site(self):
        from world.room import couple_drive, emission

        ports = ["a", "b"]
        change = np.array([.03, -.02])
        for n in (512, 2048):
            bc = BeliefCore(n, k_bonds=16)
            couple_drive(bc, ports)
            stroke, slope = emission(bc, np.zeros_like(change), change)
            copy, _ = bc.motor_echo(ports, stroke, change=slope)
            sensed, _ = bc._motor_port("independent")
            bc._motor_deposit(bc._bond_write(None, sensed, copy))
            _, prediction = bc.motor_echo(ports, stroke, change=slope)
            u = bc._lat.hop(sensed)
            work = (prediction.conj() @ u).real / n
            response = bc._read_hop(bc._MM_tot, u) / np.sqrt(n)
            command = bc.motor_output(ports, response)
            measured = torch.atanh(command) @ command.new_tensor(change)
            self.assertGreater(float(work), 0.)
            torch.testing.assert_close(measured, work)

    def test_learned_sign_survives_sleep_with_every_body_port_connected(self):
        from world.room import couple_drive, emission
        from world.room_link import DT, DUAL_PORTS

        ports = ["room." + name for name in DUAL_PORTS]
        target = DUAL_PORTS.index("slide")
        for sign in (-1., 1.):
            bc = BeliefCore(512, k_bonds=16)
            couple_drive(bc, ports)
            cue, _ = bc._motor_port("independent")
            sensed = bc._lat.hop(cue)
            opening = np.zeros(len(ports))
            opening[target] = .2 * sign
            stroke, slope = emission(bc, opening * 0., opening)

            def response():
                return bc.motor_output(ports, bc.motor_response(0., bc.motor_current(cue), DT))

            self.assertFalse(response().any())
            for _ in range(32):
                m, prediction = bc.motor_echo(ports, stroke, change=slope)
                bc.motor_return(m, sensed - prediction, DT)
            before = response()
            bc.wake_at(0., slept=7200.)
            after = response()
            for command in (before, after):
                self.assertEqual(int(command.abs().argmax()), target)
                self.assertGreater(float(command[target]) * sign, 0.)
            torch.testing.assert_close(after, before, atol=.001, rtol=.001)

    def test_tactile_onset_does_not_drive_the_past_or_count_as_a_free_ignition(self):
        bc = BeliefCore(512, k_bonds=16)
        bc.feel("тело:test", np.zeros(bc.n), 0., GRAIN_S, np.sqrt(bc.n))
        with bc.motor_interval(0., GRAIN_S):
            events = bc.live_to(GRAIN_S, with_activity=True)
        self.assertEqual([entry[:2] for entry in events], [(GRAIN_S, [])])
        self.assertIs(events[0][2], bc.H)
        self.assertEqual(float(bc._motor_wave.norm()), 0.)
        drive = bc.motor_current(bc.expectation())
        self.assertGreater(float(drive.norm()), 0.)
        with bc.motor_interval(GRAIN_S, GRAIN_S + .01):
            bc.live_to(GRAIN_S + .01)
        torch.testing.assert_close(bc._motor_wave, bc.motor_response(0., drive, .01))

    def test_packet_cuts_and_repeated_readout_do_not_move_a_loaded_winding(self):
        def run(cuts):
            bc = BeliefCore(512, k_bonds=16)
            ports = ["motor"]
            bc.couple_motor(ports, 1., 1.)
            phase = np.random.default_rng(100).uniform(0., np.pi * 2, bc.n)
            bc.feel("тело:test", phase, 0., .21, np.sqrt(bc.n), elastic=True)
            bc._motor_deposit(bc._bond_write(None, bc.Z[0], bc._poles(ports)[0]))
            start = 0.
            for end in cuts:
                with bc.motor_interval(start, end):
                    bc.live_to(end)
                command = bc.motor_flow(ports)
                self.assertEqual(bc.motor_flow(ports), command)
                if end == .1:
                    self.assertGreater(float(bc._recoil.norm()), 0.)
                start = end
            self.assertIsNone(bc._recoil)
            return bc.H, bc._motor_wave

        whole = run([.3])
        split = run([.004, .027, .1, .171, .2, .21, .22, .3])
        for a, b in zip(whole, split, strict=True):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)

    def test_each_grain_keeps_its_own_field_until_the_packet_is_read(self):
        def capture(ends):
            bc = BeliefCore(512, k_bonds=16)
            bc.feel("тело:test", np.zeros(bc.n), 0., GRAIN_S, np.sqrt(bc.n))
            return [field for t in ends for _, _, field in bc.live_to(t, with_activity=True)]

        packet = capture([4 * GRAIN_S])
        split = capture([i * GRAIN_S for i in range(1, 5)])
        self.assertEqual(len(packet), 4)
        self.assertFalse(torch.allclose(packet[0], packet[-1]))
        for value, expected in zip(packet, split, strict=True):
            torch.testing.assert_close(value, expected)

    def test_only_sounding_members_can_hold_or_extend_a_path(self):
        reader = Thought()
        start = [(GRAIN_S, [("a", 1)])]
        held = [(k * GRAIN_S, [("a", -1)]) for k in range(2, 101)]
        self.assertEqual(reader.moment(start + held), [])
        self.assertEqual(reader.active, 1)
        self.assertEqual(reader.ignitions, 1)
        paths = reader.moment([(3.03, [("b", GOES)]), (3.06, [])])
        self.assertEqual(paths, [dict(path=["a", "b"], at=[.03, 3.03], seconds=3.03)])
        self.assertEqual(reader.episodes, 1)
        self.assertEqual(reader.active, 0)
        burst = reader.moment([(3.09, [("a", 1), ("b", 1)]), (3.12, [])])
        self.assertEqual(burst[0]["seconds"], GRAIN_S)
        self.assertEqual(reader.episodes, 1)
        reader.moment([(3.15, [("a", 1)])])
        reader.reset()
        self.assertEqual(reader.moment([(3.18, [])]), [])

    def test_a_continuous_visual_arc_is_not_required_to_last_six_grains(self):
        def arc(steps, angle):
            bc = BeliefCore(512, k_bonds=16)
            for i, a in enumerate(np.linspace(0., angle, steps)):
                start = i * GRAIN_S
                bc.input(THING, np.full(bc.n, a), start, start + GRAIN_S, onset=i == 0)
                bc.live_to(start + GRAIN_S)
            self.assertEqual(bc._m, 1)
            # A fold starts a new trace at the last observed phase. A static
            # view also writes MK, so its norm alone cannot identify a fold.
            return bc._views[0][0]

        self.assertLess(arc(5, np.pi * .75), 5 * GRAIN_S)
        self.assertLess(arc(10, np.pi * .75), 10 * GRAIN_S)
        self.assertAlmostEqual(arc(10, 0.), 10 * GRAIN_S)

    def test_three_pictures_keep_their_true_exposure_and_order_at_grain_edges(self):
        from memory import timewaves

        def run(length):
            bc = BeliefCore(512, k_bonds=16)
            phases = np.random.default_rng(12).uniform(0., 2 * np.pi, bc.n)
            expected = None
            for i, angle in enumerate((0., .6, 1.2)):
                view = phases + angle
                expected = timewaves.observe(expected, bc._z(view), bc._lat.omega, length)
                start = length * i
                key = bc.input(THING, view, start, start + length, onset=i == 0, derived=True)
                bc.live_to(start + length)
            self.assertEqual(bc._m, 1)
            trace = bc._views[bc._r(key)]
            self.assertAlmostEqual(trace[0], expected[0])
            torch.testing.assert_close(trace[1], expected[1], rtol=1e-5, atol=1e-6)

        run(.1)
        run(.01)

    def test_a_new_fixation_on_the_same_row_starts_after_the_old_tail(self):
        bc = BeliefCore(512, k_bonds=16)
        phases = np.zeros(bc.n)
        with self.assertRaises(ValueError):
            bc.input(THING, phases, .1, .1)
        self.assertEqual(bc._m, 0)
        key = bc.input(THING, phases, 0., .1)
        bc.live_to(.1)
        bc.input(THING, phases + .4, .1, .3, key=key)
        bc.live_to(.3)
        duration, modes = bc._views[bc._r(key)]
        self.assertAlmostEqual(duration, .2)
        torch.testing.assert_close(modes[0], .2 * bc._z(phases + .4))

    def test_a_frame_boundary_cannot_teach_the_eye_to_associate_with_itself(self):
        def integrate(ends, paired):
            bc = BeliefCore(512, k_bonds=16)
            x = np.array([0., 1.j, .5])
            t = 0.
            for end in ends:
                bc.retina(x, t, end)
                if paired:
                    bc.retina(x, t, end, spatial=True)
                bc.live_to(end)
                t = end
            return bc.H, bc._MA_tot, bc._ME_tot

        for paired in (False, True):
            whole = integrate([.3], paired)
            split = integrate([.1, .2, .3], paired)
            self.assertEqual(bool(float(whole[1].norm())), paired)
            for a, b in zip(whole, split, strict=True):
                torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)

    def test_repacketising_one_fixation_preserves_its_association_and_motor_output(self):
        def run(parts):
            bc = BeliefCore(512, k_bonds=16)
            phase = np.random.default_rng(123).uniform(0., 2*np.pi, bc.n)
            bc.input(WORD, phase * .2, 0., .3)
            for i, angle in enumerate((0., .6, 1.2)):
                for j in range(parts):
                    start = (i + j / parts) * .1
                    end = start + .1 / parts
                    bc.input(THING, phase + angle, start, end, onset=i == j == 0, derived=True)
                    bc.retina(np.array([1., .5, .2]), start, end)
                    with bc.motor_interval(start, end):
                        bc.live_to(end)
            self.assertGreater(float(bc._MA_tot.norm()), 0.)
            return bc.H, bc._MA_tot, bc._ME_tot, bc._motor_wave

        sample = run(1)
        for parts in (2, 5, 10):
            for a, b in zip(sample, run(parts), strict=True):
                torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
