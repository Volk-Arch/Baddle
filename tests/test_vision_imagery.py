"""V1 reads the angular extent and the phase of the same exposure."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from house.moment import memory
from house.runtime import Runtime
from house.substrate import Substrate
from memory.field import BeliefCore, THING
from memory.hippocampus import Hippocampus
from vision.eye import default_eye, parvo_eye
from vision.imagery import VisualCortex, _crop_fovea_rgb
from vision.optics import focal


class VisualImageryTests(TestCase):
    def test_opposite_phases_off_the_old_stride_are_visible(self):
        cortex = VisualCortex(2048)
        a = np.ones(2048, np.complex64)
        b = a.copy()
        b[1::2] = -1.
        for value, cue in ((60, a), (180, b)):
            cortex.imprint(str(value), cue, np.full((32, 32, 3), value, np.uint8), full_frame=True)
        for value, cue in ((60, a), (180, b)):
            np.testing.assert_allclose(cortex.imagine(cue), value, atol=1.)

    def test_old_strided_weights_keep_their_original_terminals(self):
        cortex = VisualCortex(2048)
        matrix = np.full((cortex.D, 1024), .5 / 1024, dtype=np.complex64)
        cortex.load({"n": 2048, "M_vis": matrix})
        z = np.ones(2048, np.complex64)
        z[1::2] = -1.
        np.testing.assert_allclose(cortex.imagine(z), 127., atol=1.)
        self.assertFalse(cortex.imagine(-z).any())

    def test_view_aperture_tracks_group_size_and_camera_focal_length(self):
        # Pixel ramps measure the two axes of the crop independently.
        h, w = 144, 240
        y, x = np.indices((h, w), dtype=np.uint8)
        frame = np.stack((x, y, x), axis=-1)
        eye = parvo_eye()
        for degrees in (7, 15):
            rings = eye.ecc_of() < np.radians(degrees)
            mask = torch.as_tensor(rings[:, None]).expand(-1, eye.spokes).float()
            radius = np.sqrt(eye.area()[rings].sum() * eye.spokes / np.pi)
            for fov in (60, 90):
                image = _crop_fovea_rgb(frame, view_mask=mask, fov_deg=fov) * 255
                a, b = len(image) // 4, 3 * len(image) // 4
                delta = (image[b, b] - image[a, a])[:2]
                np.testing.assert_allclose(delta, focal(fov, w) * np.tan(radius), atol=1.)

    def test_peripheral_ray_keeps_its_centre_and_local_angular_scale(self):
        w, fov = 240, 90.
        frame = np.broadcast_to(np.arange(w, dtype=np.uint8), (128, w))
        f = focal(fov, w)
        angle = np.radians(35)
        x = w / 2 + f * np.tan(angle)
        image = _crop_fovea_rgb(frame, cx_norm=x / w, fov_deg=fov) * 255
        self.assertAlmostEqual(image.mean() + .5, x, delta=.5)
        r = default_eye().thf
        expected = f * (np.tan(angle + r) - np.tan(angle - r)) / 2
        a, b = len(image) // 4, 3 * len(image) // 4
        self.assertAlmostEqual(image[0, b, 0] - image[0, a, 0], expected, delta=1.)

    def test_current_phase_reaches_v1_during_one_fixation(self):
        bc = BeliefCore(512, k_bonds=16)
        with patch.object(Substrate, "fresh", return_value=Substrate(Hippocampus(), bc)):
            rt = Runtime(auto_load=False)
        m = dict(view=np.arange(3.), view_mask=None, layout=np.zeros(3), surprise=0.,
                 field=SimpleNamespace(shift_at=np.zeros_like), at=(0., 0.), saccade=False,
                 sight=SimpleNamespace(verge=0.))
        first = np.zeros(bc.n)
        second = np.tile([np.pi / 4, -np.pi / 4], bc.n // 2)
        frame = np.full((64, 96, 3), 200, dtype=np.uint8)
        with patch.object(bc, "project", side_effect=[first, second]):
            memory(rt, m, np.zeros_like(frame))
            key = bc.now().driven(THING)
            memory(rt, m, frame)
        self.assertIsNotNone(key)
        self.assertEqual(bc.now().driven(THING), key)
        np.testing.assert_allclose(rt.imagery.imagine(second), 200, atol=1.)
