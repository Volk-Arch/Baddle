"""Wall and airborne controls on the production dual-effort bridge."""
from copy import deepcopy
import os
from unittest import TestCase, skipUnless

import numpy as np

from scripts.load_probe import CASES, FRONT, RADIUS, excitation, fixture, run
from world.room_link import DUAL_PORTS, DUAL_SENSES, LOAD_SENSES, SUBSTEPS


class FixtureTests(TestCase):
    def test_one_palm_is_near_the_wall_and_the_other_is_retracted(self):
        seed = {"spawn": "tables"}
        a, b = (fixture(seed, case) for case in ("single", "mirror"))
        self.assertEqual(seed, {"spawn": "tables"})
        self.assertEqual(a["yaw"], 0.)
        for s, hand, free in ((a, "hand", "left_hand"), (b, "left_hand", "hand")):
            self.assertAlmostEqual(s[hand][2] - FRONT - RADIUS, .002)
            self.assertAlmostEqual(s[free][2] - FRONT - RADIUS, .202)
        self.assertEqual(list(excitation("single")), list(excitation("free")))
        self.assertEqual(list(excitation("side-wall")), list(excitation("side-free")))

    def test_weight_control_moves_only_a_free_ball(self):
        seed = dict(spawn="tables", pose=[0., 0., 90.], tables=dict(ball=0, a=[-.2, 1.16, 89.22],
                    b=[.2, 1.16, 89.22]), props=[[[0., 0., 0.]]])
        saved = deepcopy(seed)
        full, empty = [fixture(seed, case) for case in ("hold", "empty")]
        self.assertEqual(seed, saved)
        self.assertNotEqual(full.pop("props"), empty.pop("props"))
        self.assertEqual(full, empty)
        self.assertEqual(list(excitation("hold")), list(excitation("empty")))


@skipUnless(os.environ.get("BADDLE_TEST_ROOM") == "1", "needs Godot and a graphical session")
class LoadWorldTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.probes = run()

    def test_loads_preserve_all_encoders_and_pre_load_current_at_every_tick(self):
        for case in CASES:
            with self.subTest(case=case):
                data = self.probes[case]
                self.assertEqual(tuple(data["body"]), DUAL_SENSES)
                self.assertEqual(tuple(data["loads"]), LOAD_SENSES)
                current = np.array([[u[k] for k in DUAL_PORTS] for u in data["commands"]], dtype=np.float32)
                np.testing.assert_array_equal(np.array(list(data["copy"].values())).T,
                                              current.repeat(SUBSTEPS, axis=0))
                for prefix in ("", "left_"):
                    xyz = np.array([data["body"][prefix + key] for key in ("slide", "lift", "reach")])
                    xyz = xyz.T[SUBSTEPS-1::SUBSTEPS] * [.72, 1.48, -1.19]
                    world = np.array([f[prefix+"hand"] for f in data["frames"]])
                    x, y, z = (world - np.array([f["pose"] for f in data["frames"]])).T
                    yaw = np.array([f["yaw"] for f in data["frames"]])
                    s, c = np.sin(yaw), np.cos(yaw)
                    np.testing.assert_allclose(xyz, np.array([c*x-s*z, y, s*x+c*z]).T, atol=2e-5)

    def test_pressure_reaches_the_support_before_the_arm_bottoms_out(self):
        air = self.probes["free"]
        for case in ("single", "symmetric"):
            wall = self.probes[case]
            b, forces = wall["body"], wall["loads"]
            # Compare while the loaded arm can still retract, under forward drive.
            window = ((np.array(wall["copy"]["drive"]) > 0) & (np.array(b["touch"]) > 0)
                      & (np.array(b["reach"])*1.19 > .33))
            self.assertGreater(np.count_nonzero(window), SUBSTEPS)
            loss = np.subtract(air["body"]["speed"], b["speed"])
            self.assertGreater(float(loss[window].mean()), 1e-3)
            self.assertGreater(np.max(np.array(forces["wrist_z"])[window]), 0.)
            for joint in ("elbow", "shoulder"):
                diff = [np.subtract(forces[joint+"_"+k], air["loads"][joint+"_"+k]) for k in "xyz"]
                self.assertGreater(np.max(np.linalg.norm(diff, axis=0)[window]), 1e-4)
            traction = np.subtract(forces["wheel_pull"], air["loads"]["wheel_pull"])
            self.assertGreater(np.max(np.abs(traction[window])), 1e-4)
        self.assertEqual(self.probes["single"]["copy"], air["copy"])

    def test_airborne_convergence_does_not_create_touch_before_contact(self):
        for case in ("free", "side-free", "empty"):
            with self.subTest(case=case):
                b = self.probes[case]["body"]
                self.assertFalse(any(b["touch"]))
                self.assertFalse(any(b["left_touch"]))
        # The lateral pulse actually returns towards the other hand, above the floor.
        air = self.probes["side-free"]["frames"]
        self.assertGreater(air[19]["hand"][0]-air[-1]["hand"][0], .02)

    def test_one_sided_reactions_and_yaw_reverse_under_reflection(self):
        right, left, both = [self.probes[k] for k in ("single", "mirror", "symmetric")]
        first = slice(0, 10*SUBSTEPS)
        self.assertFalse(any(right["body"]["left_touch"][first]))
        self.assertFalse(any(left["body"]["touch"][first]))
        self.assertGreater(max(both["body"]["left_touch"][first]), 0.)
        self.assertGreater(max(both["body"]["touch"][first]), 0.)
        yaw = [np.array([f["yaw"] for f in t["frames"]]) for t in (right, left, both)]
        self.assertGreater(np.max(abs(yaw[0])), 1e-4)
        np.testing.assert_allclose(yaw[0], -yaw[1], atol=2e-3)
        np.testing.assert_allclose(yaw[2], 0., atol=2e-3)
        for key in ("wrist_z", "wheel_pull"):
            delta = [np.subtract(t["loads"][key], t["loads"]["left_"+key]) for t in (right, left, both)]
            self.assertGreater(np.max(abs(delta[0])), 1e-4, key)
            self.assertLess(np.dot(delta[0], delta[1]), 0., key)
            np.testing.assert_allclose(delta[2], 0., atol=2e-3, err_msg=key)

    def test_loaded_palm_slides_tangentially_and_releases(self):
        wall, air = self.probes["side-wall"], self.probes["side-free"]
        self.assertEqual(wall["copy"], air["copy"])
        segment = slice(10*SUBSTEPS, 20*SUBSTEPS)
        contact = np.array(wall["body"]["touch"][segment]) > 0
        heights = np.array(wall["body"]["lift"][segment])*1.48
        self.assertGreater(contact.sum(), SUBSTEPS)
        self.assertGreater(np.ptp(heights[contact]), .02)
        self.assertLess(min(wall["loads"]["wrist_x"][segment]), 0.)
        # Side force above the axle transfers load across the track.
        support = [np.subtract(t["loads"]["wheel_load"], t["loads"]["left_wheel_load"])
                   for t in (wall, air)]
        self.assertGreater(np.max(abs((support[0]-support[1])[segment])), 1e-4)
        self.assertFalse(any(wall["body"]["touch"][-SUBSTEPS:]))
        self.assertLess(wall["frames"][-1]["hand"][0], wall["frames"][19]["hand"][0]-.02)

    def test_suspended_weight_changes_the_loaded_arm_until_release(self):
        loaded, empty = self.probes["hold"], self.probes["empty"]
        self.assertEqual(loaded["copy"], empty["copy"])
        self.assertFalse(any(f["held"] for f in empty["frames"]))
        self.assertTrue(loaded["frames"][19]["held"])
        self.assertGreater(loaded["frames"][19]["ball"][1], loaded["frames"][0]["ball"][1]+.01)
        self.assertFalse(loaded["frames"][-1]["held"])
        self.assertTrue(all(f["held"] for f in loaded["frames"][15:20]))

        def extra_force(key, scale):
            # Invert the transducer separately before subtracting the empty trial.
            def newtons(trial):
                u = np.array(trial["loads"][key][15*SUBSTEPS:20*SUBSTEPS])
                return scale * u / np.sqrt(1. - u*u)
            return (newtons(loaded)-newtons(empty)).mean()

        # Each wheel carries half of a 12 kg chassis at rest. The actuator's
        # reflected mass is 2 kg and it can accelerate at .82 m/s per .2 s.
        left = extra_force("left_wheel_load", 6*9.81)
        right = extra_force("wheel_load", 6*9.81)
        wrist = extra_force("left_wrist_y", 2*.82/.2)
        self.assertGreater(left, right)
        self.assertAlmostEqual(left + right, -wrist, delta=.02)
        # Residual acceleration of the ball can shift its apparent weight.
        self.assertAlmostEqual((left + right)/9.81, .18, delta=.015)
