from collections import Counter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from body.self_motion import Body
from body.vestibular import Vestibular
from memory.field import BeliefCore
from scripts.guided_motion import (FREE, SNAPSHOTS, GuidedRun, before_motion, free_motion, freeze,
                                   lagged, probe_currents, readout, schedule)
from world.room import RoomBody, RoomRun, couple_drive
from world.room_link import DT, DUAL_PORTS, DUAL_SENSES, DriveHistory, LOAD_SENSES, SUBSTEPS


class GuidedMotionTests(TestCase):
    def test_each_sweep_covers_every_port_in_both_directions(self):
        steps = schedule(3, 6, 120, 42)
        for phase in ("guided-1", "guided-2", "guided-3", "probe"):
            visits = Counter((name, sign) for label, name, sign in steps if label == phase and name)
            self.assertEqual(visits, {(name, sign): 6 for name in DUAL_PORTS for sign in (1, -1)})
        for phase in FREE:
            self.assertEqual(steps.count((phase, None, 0)), 120)
        self.assertEqual(steps[steps.index(("wake", None, 0)) - 1], ("sleep", None, 0))

    def test_reverse_measure_is_blind_to_the_requested_port(self):
        basis = np.eye(len(DUAL_PORTS), dtype=np.complex64)
        signals = {("turn", 1): (1., basis[1]), ("lift", -1): (1., -basis[5])}
        self.assertEqual(readout(basis, signals)["exact"], 2)
        for wrong in (basis * 0, -basis, np.roll(basis, 1, axis=0)):
            self.assertEqual(readout(wrong, signals)["exact"], 0)

    def test_lags_are_fixed_at_the_edge_and_never_bridge_gaps_or_reversals(self):
        rows, readings = [], {}
        for seq, sign, level in ((1, 0, 0.), (2, 1, 1.), (3, 1, .5), (4, -1, -.2), (6, -1, -5.)):
            command = np.zeros(len(DUAL_PORTS))
            command[1] = sign
            rows.append(dict(frame=seq, phase="probe", port="turn" if sign else None, sign=sign, applied=command))
            values = np.zeros((len(SNAPSHOTS), len(DUAL_PORTS)))
            values[:, 1] = level
            values[0, 5] = 2.*level   # A stronger response outside the base must still win.
            readings[seq] = dict(all=values, body=values, optical=0.*values, ear=0.*values)
        result = lagged(rows, readings)
        self.assertEqual(result["max_sum_error"], 0.)
        self.assertEqual(set(result["lags"]), {"0", "1"})
        start = result["lags"]["0"]["from_start"]["body"]
        self.assertEqual(start["before"]["groups"]["base"], dict(tested=2, exact=0, direction=2))
        self.assertEqual(start["wake"]["exact"], 2)
        next_frame = result["lags"]["1"]
        self.assertEqual(next_frame["from_start"]["body"]["wake"]["exact"], 1)
        self.assertEqual(next_frame["per_frame"]["body"]["wake"]["tested"], 1)
        self.assertEqual(next_frame["per_frame"]["body"]["wake"]["exact"], 0)

    def test_load_projection_matches_measured_grains_with_both_polarities(self):
        bc = BeliefCore(512, k_bonds=16)
        rt = SimpleNamespace(substrate=SimpleNamespace(belief_core=bc), body=Body(),
                             vestibular=Vestibular(bc.seed, bc.n), _clock=0.)
        body = RoomBody(rt, dual=True, effort=True)
        rng = np.random.default_rng(5)
        basis = bc.H.new_tensor(np.exp(1j*rng.uniform(0., 2*np.pi, (len(SNAPSHOTS)*len(DUAL_PORTS), bc.n))))
        for _ in range(3):  # Every camera-to-grain alignment.
            loads = np.zeros((SUBSTEPS, len(LOAD_SENSES)))
            loads[:, -1] = [.2, -.3, .4, -.5, .6, -.7]
            history = DriveHistory(np.zeros((SUBSTEPS, len(DUAL_PORTS))),
                                   np.zeros((SUBSTEPS, len(DUAL_SENSES))), 0, loads)
            body._sense(history.body, DT/SUBSTEPS, loads)
            bc.retina(np.ones(13)/13., rt._clock, rt._clock + DT)
            rt._clock += DT
            bc.live_to(rt._clock)
            front = bc.sensory_front().clone()
            light = sum(bc.optical_modes(), bc.H.new_zeros(bc.n))
            with patch.object(bc, "feel", side_effect=AssertionError("observer wrote a sensation")):
                projected = probe_currents(bc, basis, light, history, rt._clock, body.strength)
            self.assertTrue(front.equal(bc.sensory_front()))
            self.assertIsNone(bc.MM)
            self.assertGreater(np.linalg.norm(projected["loads"]), 0.)
            np.testing.assert_allclose(projected["loads"], projected["body"], atol=1.e-6)
            np.testing.assert_allclose(projected["body_without_loads"], 0., atol=1.e-6)
            original = (basis @ front).real.cpu().numpy()/bc.n
            np.testing.assert_allclose(projected["all"].ravel(), original, atol=1.e-6)
            np.testing.assert_allclose(projected["all"], projected["optical"] + projected["body"], atol=1.e-6)

    def test_later_response_is_not_anticipation(self):
        rows = [dict(frame=i, phase="probe", port="drive" if i else None,
                     sign=int(i > 0), applied=[value], own=[value])
                for i, value in enumerate((0., .3, .6))]
        self.assertEqual(before_motion(rows)["tested"], 1)
        self.assertEqual(before_motion(rows)["exact"], 0)
        rows[0]["own"][0] = .1
        self.assertEqual(before_motion(rows)["exact"], 1)

    def test_snapshot_is_read_only_and_isolated_from_subsequent_learning(self):
        bc = BeliefCore(512, k_bonds=16)
        ports = ["room." + p for p in DUAL_PORTS]
        couple_drive(bc, ports)
        quiet = freeze(bc, ports)
        self.assertIsNone(bc.MM)
        z, _ = bc._motor_port("sensory")
        bc._motor_deposit(bc._bond_write(None, z, bc._poles(ports)[0]))
        before = bc.MM.clone()
        trained = freeze(bc, ports)
        self.assertTrue(bc.MM.equal(before))
        self.assertFalse(quiet.any())
        self.assertTrue(trained.any())

    def test_only_confirmed_samples_are_free_and_the_operator_cannot_write_the_organism(self):
        run = GuidedRun.__new__(GuidedRun)
        run.wheel = False
        run.frames = 0
        run.rt = SimpleNamespace(_clock=.1, substrate=SimpleNamespace(belief_core=None))
        run.learner = SimpleNamespace(motion_sample=None)
        run.steps = [("guided-2", "turn", 1), ("baseline", None, 0),
                     ("sleep", None, 0), ("wake", None, 0)]
        run.rows, run.previous, run.level = [], None, .65
        run.sent = {0: ("rest", None, 0)}
        history = DriveHistory(np.zeros((SUBSTEPS, len(DUAL_PORTS))),
                               np.zeros((SUBSTEPS, len(DUAL_SENSES))), SUBSTEPS)
        frame = SimpleNamespace(seq=1, history=history, state=dict(route=0., distance=0., in_car=False, servo=dict(command_id=0)),
                                senses=SimpleNamespace(body=dict.fromkeys(DUAL_SENSES, 0.)))
        own = dict.fromkeys(DUAL_PORTS, -.13)
        with patch.object(RoomRun, "_actuate", return_value=1) as send:
            run._actuate(frame, own, elapsed=.1)
            self.assertEqual(send.call_args.args[1]["turn"], .65)
            self.assertEqual(own["turn"], -.13)
            run.frames += 1
            run._actuate(frame, own, elapsed=.1)
            self.assertIs(send.call_args.args[1], own)
        self.assertEqual(run.sent[1], ("baseline", None, 0))
        self.assertEqual([r["phase"] for r in run.rows], ["rest", "rest"])
        run.learner.channels = DUAL_PORTS
        run.sleep_s = 7200.
        run.frozen = {}
        run.rt.sleep = lambda span: self.assertEqual(span, run.sleep_s)
        with patch.object(RoomRun, "_actuate", return_value=2) as send, \
                patch("scripts.guided_motion.freeze", side_effect=["pre", "post"]):
            run.frames = 2
            run._actuate(frame, own, elapsed=.1)
            self.assertEqual(send.call_args.args[1], dict.fromkeys(DUAL_PORTS, 0.))
            self.assertEqual(run.frozen, {"before_sleep": "pre", "wake": "post"})
            run.frames = 3
            fresh = dict.fromkeys(DUAL_PORTS, .25)
            run._actuate(frame, fresh, elapsed=.1)
            self.assertIs(send.call_args.args[1], fresh)

    def test_free_motion_excludes_mixed_intervals_and_never_bridges_a_gap(self):
        rows = [dict(frame=i, phase=phase, applied=[value], full=i != 0, route=i, distance=0., body=[0.])
                for phase in FREE for i, value in ((0, 1.), (1, .8), (3, .5), (4, .1))]
        for result in free_motion(rows, 2, ("drive",)).values():
            self.assertEqual(result["positive"], [.3])
            self.assertEqual(result["travelled"], 4.)
