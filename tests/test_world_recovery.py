"""Physics-only interventions and blinded measurements. No renderer or runtime."""
from copy import deepcopy
import math
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from scripts.world_recovery import (CASES, SIGNS, compare, coordinate, error, excitation,
                                    mm_state, perturb, practice, repeated_event, trial)
from world.room_link import DUAL_PORTS, SUBSTEPS


def snapshot():
    return dict(spawn="park", pose=[25., 0., 16.], yaw=math.pi, held=-1, left_held=-1,
                in_car=False, hand=[24.78, .68, 16.42], target=[.22, .68, -.42],
                left_hand=[25.22, .68, 16.42], left_target=[-.22, .68, -.42],
                props=[[[0., 1., 0.], [0., 0., .15], [0.]*3, [0.]*3, True]],
                ticks=120, servo={"intent": [0.]*12})


def row(tick, value, touch=False):
    return dict(tick=tick, error=value, touch=touch)


class InterventionTests(TestCase):
    def test_yaw_wrap_keeps_both_palms_in_their_body_pose(self):
        state = snapshot()
        old = deepcopy(state)
        for sign in SIGNS.values():
            changed = perturb(state, "yaw", sign)
            self.assertAlmostEqual(error(changed["yaw"], state["yaw"], "yaw"),
                                   sign * CASES["yaw"][1])
            self.assertAlmostEqual(coordinate(changed, "hand"), .22)
            np.testing.assert_allclose(np.subtract(changed["left_hand"], changed["pose"]),
                                       [-.22*math.cos(changed["yaw"]) - .42*math.sin(changed["yaw"]), .68,
                                        .22*math.sin(changed["yaw"]) - .42*math.cos(changed["yaw"])])
            self.assertEqual(changed["target"], state["target"])
            self.assertEqual(changed["servo"], state["servo"])
        self.assertEqual(state, old)

    def test_hand_displacement_is_local_and_a_sham_changes_nothing(self):
        state = snapshot()
        self.assertEqual(perturb(state, "hand", 0), state)
        for sign in (-1, 1):
            changed = perturb(state, "hand", sign)
            delta = sign * CASES["hand"][1]
            self.assertAlmostEqual(changed["hand"][0] - state["hand"][0], -delta)
            self.assertAlmostEqual(coordinate(changed, "hand"), state["target"][0] + delta)
            self.assertEqual({k for k in state if state[k] != changed[k]}, {"target", "hand"})
        with self.assertRaises(ValueError):
            perturb(dict(state, held=1), "hand", -1)

    def test_book_angle_changes_real_hinge_only(self):
        state = dict(snapshot(), spawn="tilt", tilt={"book": 0, "angle_rad": .15})
        for sign in SIGNS.values():
            changed = perturb(state, "tilt", sign)
            self.assertAlmostEqual(coordinate(changed, "tilt"), .15 + sign*CASES["tilt"][1])
            self.assertEqual(changed["props"][0][2:], state["props"][0][2:])
            self.assertEqual(changed["hand"], state["hand"])
            self.assertEqual(coordinate(state, "tilt"), .15)


class RecoveryMeasurements(TestCase):
    @staticmethod
    def branches(fraction):
        branches = {}
        for name, sign in SIGNS.items():
            step = CASES["hand"][1]*sign
            passive = [row(6, .8*step), row(12, .5*step)]
            active = [row(6, .8*step), row(12, (.5-fraction)*step + .01)]
            branches[name] = dict(active=active, passive=passive)
        return branches

    def test_passive_spring_return_and_common_drift_do_not_count(self):
        measured = compare("hand", self.branches(0.))
        for label in ("minus", "plus"):
            self.assertAlmostEqual(measured["branches"][label]["mean_opposition"], 0.)
        self.assertFalse(measured["closer_both"])

    def test_both_directions_and_clock_mismatch(self):
        branches = self.branches(.4)
        measured = compare("hand", branches)
        self.assertTrue(measured["opposes_both"] and measured["closer_both"])
        for label in ("minus", "plus"):
            self.assertAlmostEqual(measured["branches"][label]["mean_opposition"], .2)
        branches["minus"]["passive"][1]["tick"] += 1
        with self.assertRaises(ValueError):
            compare("hand", branches)

    def test_same_contact_and_release_or_passive_motion_are_excluded(self):
        # First book excursion happens at release. Count only fresh contacts.
        trace = [(5, True)] + [(5, False)]*3 + [(9, True), (15, True)]
        trace += [(15, False)]*3 + [(19, True)]
        active = [row(6*(i+1), math.radians(v), t) for i, (v, t) in enumerate(trace)]
        passive = [row(r["tick"], 0.) for r in active]
        result = repeated_event(active, passive)
        self.assertTrue(result["repeated_sign"])
        self.assertEqual(len(result["events"]), 2)
        active[-1]["error"] = math.radians(11)
        self.assertFalse(repeated_event(active, passive)["repeated_sign"])
        self.assertEqual(repeated_event(active, active)["events"], [])


class RecoveryBoundary(TestCase):
    def test_observer_metadata_cannot_steer_the_body_and_passive_has_no_writes(self):
        start = snapshot()
        senses = SimpleNamespace(left=np.zeros((2, 2, 3), np.uint8), right=np.zeros((2, 2, 3), np.uint8),
                                 body={"touch": 0., "left_touch": 0.}, pcm=np.zeros(2205))
        history = SimpleNamespace(ticks=SUBSTEPS, previous_ticks=0, body=np.zeros((6, 15)),
                                  loads=np.zeros((6, 30)), drive=np.zeros((6, 12)),
                                  force=np.zeros((6, 12)), power=np.zeros(6))
        reference = SimpleNamespace(senses=senses, state=start)
        body = Mock()
        intent = dict.fromkeys(DUAL_PORTS, .012)
        body.respond.return_value = intent, False
        for learner in (body, None):
            with patch("scripts.world_recovery.Room") as mock:
                room = mock.return_value.__enter__.return_value
                room.exposure.side_effect = [SimpleNamespace(history=history, senses=senses,
                                            state=dict(start, ticks=start["ticks"]+k*6)) for k in (1, 2)]
                _, frames = trial(start, reference, "yaw", 2, learner, 24, True)
                self.assertEqual([r["tick"] for r in frames], [6, 12])
                if learner is None:
                    room.actuate.assert_not_called()
                else:
                    self.assertEqual(body.respond.call_count, 2)
                    body.respond.assert_called_with(senses, history)
                    room.actuate.assert_called_once_with(intent, elapsed=None)
        history.drive[-1, 0] = .012  # Even the imminent command cannot be present before emission.
        with patch("scripts.world_recovery.Room") as mock:
            mock.return_value.__enter__.return_value.exposure.return_value = SimpleNamespace(
                history=history, senses=senses, state=dict(start, ticks=start["ticks"]+SUBSTEPS))
            with self.assertRaisesRegex(RuntimeError, "external command"):
                trial(start, reference, "yaw", 2, body, 24, True)


class PracticeTests(TestCase):
    def test_exact_balance_and_independent_simultaneous_excitation(self):
        for count in (2, 48, 61, 72, 100):
            rows = excitation(count, 12345)
            self.assertEqual(rows.shape, (count, len(DUAL_PORTS)))
            np.testing.assert_array_equal(rows, excitation(count, 12345))
            np.testing.assert_allclose(rows.sum(0), 0., atol=1.e-12)
            self.assertTrue(np.all((rows > 0).any(0) & (rows < 0).any(0)))
            self.assertLessEqual(np.abs(rows).max(), .65)
            if count >= 48:
                self.assertEqual(np.linalg.matrix_rank(rows), len(DUAL_PORTS))
        with self.assertRaises(ValueError):
            excitation(1, 12345)

    def test_recording_begins_and_ends_unpowered_and_cannot_skip_a_tick(self):
        def echo(command=None):
            row = np.array([command[p] if command else 0. for p in DUAL_PORTS], dtype=np.float32)
            return SimpleNamespace(history=SimpleNamespace(
                ticks=SUBSTEPS, previous_ticks=0, drive=np.tile(row, (SUBSTEPS, 1))))

        with patch("scripts.world_recovery.Room") as mock:
            room = mock.return_value.__enter__.return_value
            room.drive.side_effect = echo
            frames = practice(72, 12345)
            self.assertEqual(len(frames), 74)
            np.testing.assert_array_equal(frames[0].history.drive, 0.)
            np.testing.assert_array_equal(frames[-1].history.drive, 0.)
            np.testing.assert_allclose([f.history.drive[0] for f in frames[1:-1]], excitation(72, 12345))
            room.drive.side_effect = lambda *_: echo()
            with self.assertRaisesRegex(RuntimeError, "Practice was not delivered"):
                practice(72, 12345)

    def test_mm_flag_tracks_the_norm_of_the_effective_memory(self):
        self.assertEqual(mm_state(SimpleNamespace(MM=None)), dict(mm_nonempty=False, mm_norm=0.))
        bc = SimpleNamespace(MM=object(), _MM_tot=Mock())
        for norm in (0., .012):
            bc._MM_tot.norm.return_value.item.return_value = norm
            self.assertEqual(mm_state(bc), dict(mm_nonempty=norm > 0, mm_norm=norm))
