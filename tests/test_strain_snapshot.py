"""A checkpoint must preserve the Hermitian generator of the physical lattice."""
import io
import json
from unittest import TestCase

import numpy as np
import torch

from house.bundle import _pack_binary, _unpack_binary, dumps_bundle
from memory.field import BeliefCore


class StrainSnapshotTests(TestCase):
    def setUp(self):
        self.bc = BeliefCore(512, k_bonds=16)
        lat = self.bc._lat
        slot = int(lat.weights[0].argmax())
        j = int(lat.neighbors[0, slot])
        reverse, = torch.where((lat.neighbors[j] == 0) & (lat.weights[j] != 0))
        self.edge = (0, slot)
        self.reverse = (j, int(reverse.item()))

    def test_live_strain_survives_sleep_binary_and_json_roundtrips(self):
        bc = self.bc
        rng = np.random.default_rng(41)
        for _ in range(16):
            t = bc.lived_to
            bc.retina(rng.normal(size=17), t, t + .3)
            bc.live_to(t + .3)
        trace = bc.medium.area.clone()
        self.assertTrue(trace.any())
        bc.wake_at(bc.lived_to, slept=7200.)
        self.assertTrue(torch.equal(bc.medium.area, trace))
        file = io.BytesIO()
        _pack_binary({"soul": {"belief_core": bc.to_dict()}, "hearing": {"codes": {}}}, file)
        state = _unpack_binary(file)["soul"]["belief_core"]
        restored = BeliefCore.from_dict(state)
        self.assertTrue(torch.equal(restored.medium.area, trace))
        self.assertFalse(restored.H.any())
        rounded = BeliefCore.from_dict(json.loads(dumps_bundle(bc.to_dict())))
        torch.testing.assert_close(rounded.medium.area, trace, atol=1e-6, rtol=1e-5)
        state.pop("crystal_area")
        self.assertFalse(BeliefCore.from_dict(state).medium.area.any())

    def test_one_sided_strain_and_nonzero_padding_are_rejected(self):
        state = self.bc.to_dict()
        area = state["crystal_area"]
        area[self.edge] = .25
        with self.assertRaises(ValueError):
            BeliefCore.from_dict(state)
        area[self.reverse] = -.25
        area[self.bc._lat.weights.cpu().numpy() == 0] = .25
        with self.assertRaises(ValueError):
            BeliefCore.from_dict(state)

    def test_roundoff_cannot_leave_a_one_sided_residue(self):
        state = self.bc.to_dict()
        state["crystal_area"][self.edge] = .125
        state["crystal_area"][self.reverse] = -.125001
        area = BeliefCore.from_dict(state).medium.area
        self.assertAlmostEqual(float(area[self.edge]), .125, delta=1e-6)
        self.assertEqual(float(area[self.edge]), -float(area[self.reverse]))

    def test_rejects_complex_nonfinite_and_overflow_after_conversion(self):
        state = self.bc.to_dict()
        for value in (1j, np.nan, np.inf, 1e100):
            with self.subTest(value=value):
                area = np.zeros(self.bc.medium.area.shape, dtype=type(value))
                area[self.edge], area[self.reverse] = value, -value
                with self.assertRaises(ValueError):
                    BeliefCore.from_dict(dict(state, crystal_area=area))
