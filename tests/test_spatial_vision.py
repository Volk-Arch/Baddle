"""Side belongs to the apparatus alone. No scene data are passed to the field."""
from unittest import TestCase

import numpy as np
import torch

from memory.field import BeliefCore, GRAIN_S
from scripts.spatial_probe import trial
from vision.look import Vision
from world.room_link import DT, DUAL_SENSES, SHAPE, SUBSTEPS


def picture(offset=None):
    frame = np.full(SHAPE, 100, dtype=np.uint8)
    if offset is not None:
        y, x = np.indices(SHAPE[:2])
        mask = (x - SHAPE[1]/2 - offset)**2 + (y - SHAPE[0]/2)**2 < 24**2
        # Equal mean luminance. Only the opponent-colour channel carries location.
        frame[mask] = [220, 40, 40]
    return frame


def see(vision, frame, gaze=0.):
    return vision.see(frame, None, (gaze, 0.), (0., 0.), True,
                      dict(turn=(0., 0.), step_s=DT), dict(fov_deg=90.), lambda *_: (None, None))


class SpatialVisionTests(TestCase):
    def test_colour_survives_fixation_changes_without_inventing_retinal_motion(self):
        v = Vision()
        self.assertFalse(see(v, picture())["contrast"].any())
        changes = []
        for gaze in (0., .25, -.25):
            a, b = [see(v, picture(x), gaze) for x in (-48, 48)]
            self.assertIsNone(b["current_change"])
            self.assertIsNone(b["current"])
            self.assertIsNotNone(b["contrast_change"])
            changes.append((a["contrast"] - b["contrast"]).ravel())
        for other in changes[1:]:
            cosine = np.vdot(changes[0], other).real / np.linalg.norm(changes[0]) / np.linalg.norm(other)
            self.assertGreater(cosine, .8)
        v.interrupt()
        self.assertIsNone(see(v, picture(48))["contrast_change"])
        self.assertFalse(see(v, picture(48))["contrast_change"].any())

    def test_reciprocal_address_keeps_the_motion_and_colour_wires_distinct(self):
        bc = BeliefCore(512, k_bonds=16)
        image = np.zeros((4, 7, 2), dtype=np.complex64)
        image[2, 5, 1] = 1j
        bc.retina(image, 0., GRAIN_S, spatial=True)
        bc.live_to(GRAIN_S)
        expected = bc.sensory_front().clone()
        self.assertEqual(bc._m, 0)
        self.assertFalse(torch.equal(torch.as_tensor(bc.prepare(image.size)),
                                     torch.as_tensor(bc.prepare(image.size, spatial=True))))
        bc.wake_at(0.)
        bc.expect_motion(expected)
        bc.retina(image, 0., GRAIN_S, spatial=True)
        bc.live_to(GRAIN_S)
        bc.settle_motion(None, DT)
        motion, seen = bc.optical_return(image, image)
        self.assertGreater(seen[2, 5, 1], motion.sum())
        self.assertLessEqual(seen.sum() + motion.sum(), 1.)
        self.assertFalse(bc.optical_return(None, -image)[1].any())
        torch.testing.assert_close(bc.sensory_front(), expected)
        self.assertIsNone(bc.MM)

    def test_unmet_angular_mode_only_redistributes_incident_current(self):
        bc = BeliefCore(512, k_bonds=16)
        field = np.zeros((4, 7, 2), dtype=np.complex64)
        field[1, 3, 0] = -1.
        bc.retina(field, 0., GRAIN_S, spatial=True)
        bc.live_to(GRAIN_S)
        # Isolate reciprocity with a measured receptor wave as a test voltage.
        bc._pending = bc._front[1].clone()
        bc._absorbed = None
        saved = bc.expectation().clone()
        power = bc.spatial_response(field.shape)[1, [3, 4]]
        cues = np.zeros((2, bc.n))
        drive = bc.orient(cues, [.4, .6], spatial_power=power)
        self.assertGreater(drive[0], drive[1])
        self.assertAlmostEqual(drive.sum(), 1.)
        np.testing.assert_array_equal(bc.orient(cues, [0., 0.], spatial_power=power), [0., 0.])
        torch.testing.assert_close(saved, bc.expectation())
        bc._absorbed = saved
        self.assertFalse(bc.spatial_response(field.shape).any())

    def test_opposite_histories_same_empty_view_then_sham_or_return(self):
        lights = {key: see(Vision(), picture(x))["contrast"]
                  for key, x in (("a", -48), ("b", 48), ("empty", None))}
        pose = np.zeros((SUBSTEPS, len(DUAL_SENSES)))
        pose[:, DUAL_SENSES.index("tilt")] = -.3
        for familiar, sign in (("a", 1), ("b", -1)):
            other = "b" if familiar == "a" else "a"
            def branch(side):
                return trial(BeliefCore(512, k_bonds=16), lights, pose, familiar, side, seconds=1.5)
            match, wrong = branch(familiar), branch(other)
            self.assertEqual(match["prior"], wrong["prior"])
            prior = sign * match["prior"]["contrast"]
            self.assertGreater(prior, 0.)
            self.assertLess(sign * match["first"]["contrast"], prior)
            self.assertGreater(sign * wrong["first"]["contrast"], sign * match["first"]["contrast"])
