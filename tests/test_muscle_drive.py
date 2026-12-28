"""Active muscle state, efferent copy and physical effort at the room boundary."""
import json
import os
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from house.runtime import Runtime
from house.substrate import Substrate
from memory.field import BeliefCore
from memory.hippocampus import Hippocampus
from world.room import RoomBody, RoomRun
from world.room_link import (DT, DUAL_PORTS, DUAL_SENSES, LOAD_SENSES, SUBSTEPS,
                             DriveHistory, Observation, Room)


class MuscleDriveTests(TestCase):
    @patch("world.room_link.installation", return_value=(None, None))
    def test_new_lives_opt_in_but_probes_and_old_saves_keep_their_mechanics(self, _):
        old = dict(arms=2, servo=dict(effort=True))
        state = dict(version=1, reserve=[1.]*len(DUAL_PORTS))
        active = dict(arms=2, servo=dict(effort=True, muscles=state))
        with patch("world.room.Terminal"), patch("world.room.RoomBody"):
            for saved, options, expected in (
                (None, {}, True), (None, dict(effort=True), True),
                (None, dict(dual=False), False), (None, dict(velocity=True), False),
                (None, dict(muscles=False), False), (old, {}, False), (active, {}, True),
                (active, dict(muscles=False), False), (active, dict(velocity=True), False),
            ):
                rt = SimpleNamespace(world_state={"physics": saved} if saved else None)
                with self.subTest(saved=saved, options=options):
                    self.assertIs(RoomRun(rt, **options).room.muscles, expected)
        self.assertFalse(Room(dual=True, effort=True).muscles)
        for options in (dict(effort=True), dict(dual=True), dict(dual=True, velocity=True)):
            with self.assertRaises(ValueError):
                Room(muscles=True, **options)
        for invalid in (dict(version=True), dict(version=2), dict(reserve=[0.]),
                        dict(reserve=[-.1]*12), dict(reserve=[float("nan")]*12)):
            with self.assertRaises(ValueError):
                Room(dual=True, resume=dict(arms=2, servo=dict(effort=True, muscles=state | invalid)))

    def test_force_and_power_require_complete_aligned_load_histories(self):
        drive = np.zeros((SUBSTEPS, len(DUAL_PORTS)))
        body = np.zeros((SUBSTEPS, len(DUAL_SENSES)))
        loads = np.zeros((SUBSTEPS, len(LOAD_SENSES)))
        power = np.linspace(0., 1., SUBSTEPS)
        force = np.linspace(-1., 1., drive.size).reshape(drive.shape)
        DriveHistory(drive, body, 0, loads, power=power, force=force)
        for reactions, p, f in (
            (None, power, force), (loads, None, force), (loads, power, None),
            (loads, power[:, None], force), (loads, power, force[:, :-1]),
            (loads, -power, force), (loads, power*2, force), (loads, power, force*2),
            (loads, power*np.nan, force), (loads, power, force*np.nan),
        ):
            with self.assertRaises(ValueError):
                DriveHistory(drive, body, 0, reactions, power=p, force=f)

    def test_heart_integrates_power_while_the_copy_keeps_the_command(self):
        bc = BeliefCore(n_units=512, k_bonds=16)
        with patch.object(Substrate, "fresh", return_value=Substrate(Hippocampus(), bc)):
            rt = Runtime(auto_load=False)
        body = RoomBody(rt, dual=True, effort=True)
        drive = np.full((SUBSTEPS, len(DUAL_PORTS)), .02)
        power = np.zeros(SUBSTEPS)
        power[:SUBSTEPS//2] = .2
        force = np.zeros_like(drive)
        force[:SUBSTEPS//2] = .14
        history = DriveHistory(drive, np.zeros((SUBSTEPS, len(DUAL_SENSES))), 0,
                               np.zeros((SUBSTEPS, len(LOAD_SENSES))),
                               power=power, force=force)
        samples = []
        # Runtime callbacks use the crystal clock. Probe either side of the cut.
        for t in (.01, .09):
            rt.at(t, lambda: samples.append(rt.acts.tone))
        with patch.object(rt, "see", return_value={"paired": False}):
            body.respond(Observation(None, None, {}, np.zeros(2205, np.float32)), history)
        np.testing.assert_allclose(samples, [.2, 0.])
        self.assertAlmostEqual(body.load_s, DT*power.mean())
        np.testing.assert_array_equal(body.last_drive, drive[-1])


@skipUnless(os.environ.get("BADDLE_TEST_ROOM") == "1", "needs Godot and a graphical session")
class MuscleWorldTests(TestCase):
    def test_weak_excitation_holds_a_load_and_disconnect_preserves_the_copy(self):
        pan = DUAL_PORTS.index("pan")
        command = dict.fromkeys(DUAL_PORTS, 0.)
        command["pan"] = .02
        with Room("park", dual=True, effort=True, muscles=True) as room:
            first = room.drive(command)
            snapshot = json.loads(json.dumps(first.state))
            following = room.drive()
            for _ in range(round(4/DT) - 2):
                held = room.drive()
            self.assertAlmostEqual(held.senses.body["pan"], .14, delta=.04)
            self.assertGreater(held.history.force[-1, pan], command["pan"])
            self.assertGreater(held.history.power.min(), 0.)
            np.testing.assert_allclose(held.history.drive[:, pan], command["pan"])
            cut = room.drive(transmission={"pan": 0.})
            np.testing.assert_array_equal(cut.history.drive, held.history.drive)
            np.testing.assert_array_equal(cut.history.force, 0.)
            np.testing.assert_array_equal(cut.history.power, 0.)
            self.assertLess(cut.senses.body["pan"], held.senses.body["pan"])
        with Room(dual=True, resume=snapshot) as room:
            self.assertTrue(room.muscles)
            replay = room.drive()
            for key in ("drive", "force", "power", "body"):
                np.testing.assert_allclose(getattr(replay.history, key),
                                           getattr(following.history, key), atol=2e-4)
