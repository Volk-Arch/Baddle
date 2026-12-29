"""Physical invariants of the learned signal. No scene coordinates or declared goals."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from house.moment import memory
from house.runtime import Runtime
from house.substrate import Substrate
from memory.field import BeliefCore, GRAIN_S, TAU_S, THING
from memory.hippocampus import Hippocampus
from memory.crystal import SKIN
from scripts.causal_probe import capture
from scripts.vision_probe import expose, image
from vision.colliculus import saccade_field
from vision.eye import default_eye
from world.room_link import DT, PORTS, SENSES, SUBSTEPS


class SignalTests(TestCase):
    def setUp(self):
        self.bc = BeliefCore(512, seed=0, k_bonds=16)
        self.phases = np.random.default_rng(40).uniform(-np.pi, np.pi, (3, self.bc.n))

    def test_rejected_context_current_cannot_reappear_as_a_unit_answer(self):
        bc = self.bc
        for i, phase in enumerate(np.random.default_rng(45).uniform(0., 2*np.pi, (14, bc.n))):
            bc._alloc(f"слово:{i}", phase)
        source, target = "слово:1", "слово:3"
        bc.bind_rule([source], target, weight=1e-6)
        self.assertGreater(float(bc.MR.norm()), 0.)
        self.assertTrue(bc.infer_rule_confident(source)["abstain"])
        bc.bind_rule([source], target)
        self.assertEqual(bc.infer_rule_confident(source)["answer"], target)

    def test_context_amplitude_and_phase_survive_writing_and_reading(self):
        bc = self.bc
        for i, phase in enumerate(self.phases):
            bc._alloc(f"слово:{i}", phase)
        z = bc._z(self.phases[0])
        def written(cue):
            bc.MR = None
            with patch.object(bc, "_context_wave", return_value=cue):
                bc.bind_rule(["слово:0"], "слово:1")
            return bc.MR
        full = written(z)
        torch.testing.assert_close(written(.125j*z), -.125j*full)
        normal = bc._rule_response(z)
        self.assertGreater(float(normal.norm()), 0.)
        torch.testing.assert_close(bc._rule_response(.125j*z), .125j*normal)
        self.assertFalse(bc._rule_response(0*z).any())

    def test_turn_is_bilinear_and_independent_of_the_number_of_terminals(self):
        def run(weights, reverse=False):
            bc = BeliefCore(512, seed=0, k_bonds=16)
            for phase in self.phases[:2][::-1 if reverse else 1]:
                bc._turn([(bc._z(phase), w) for w in weights], sum(weights))
            return bc._ME_tot

        whole = run([1.])
        self.assertGreater(float(whole.norm()), 0.)
        torch.testing.assert_close(run([.5]), whole * .25)
        torch.testing.assert_close(run([.5, .5]), whole)
        torch.testing.assert_close(run([.25, .75], reverse=True), -whole)

    def test_two_weak_body_contacts_share_the_same_law_even_in_darkness(self):
        bc = self.bc
        expected = 0.
        for j, level in enumerate((.125, .25)):
            ph = self.phases[j]
            bc.feel(str(j), ph, 0., GRAIN_S, level)
            expected += bc._lat.hop(bc.medium.wire(bc._z(ph), SKIN)) * (level/np.sqrt(bc.n))
        bc.live_to(GRAIN_S)
        torch.testing.assert_close(bc.sensory_front(), expected, atol=1.e-7, rtol=1.e-5)
        self.assertGreater(float(bc.MA.norm()), 0.)
        bc.live_to(2*GRAIN_S)
        self.assertFalse(bc.sensory_front().any())

    def test_context_of_one_short_contact_is_independent_of_clock_phase(self):
        traces = []
        for k in range(3):
            bc = BeliefCore(512, seed=0, k_bonds=16)
            bc.input(THING, self.phases[0], k*GRAIN_S, (k+1)*GRAIN_S)
            bc.live_to((k+1)*GRAIN_S)
            traces.append(bc._MK_tot)
        self.assertGreater(float(traces[0].norm()), 0.)
        for shifted in traces[1:]:
            torch.testing.assert_close(shifted, traces[0])

    def test_processed_view_is_not_another_camera(self):
        for scale in (.01, 1.):
            bc = BeliefCore(512, k_bonds=16)
            with patch.object(Substrate, "fresh", return_value=Substrate(Hippocampus(), bc)):
                rt = Runtime(auto_load=False)
            rt._clock, rt._frame_dt = 0., DT
            pixels = np.rint((image((0, 0)).astype(float)-110)*scale+110).astype(np.uint8)
            for _ in range(5):
                frame = expose(rt.vision, pixels, right=pixels)
            memory(rt, frame)
            self.assertTrue(any(e.derived and int(bc.area[e.row]) == THING for e in bc._src))
            reference = BeliefCore(512, k_bonds=16)
            for band, spatial in (("current", False), ("contrast", True)):
                if frame[band] is not None:
                    reference.retina(frame[band], 0., DT, spatial=spatial)
            bc.live_to(DT)
            reference.live_to(DT)
            self.assertGreater(float(reference.sensory_front().norm()), 0.)
            torch.testing.assert_close(bc.sensory_front(), reference.sensory_front())
            self.assertEqual(len(bc.optical_modes()), len(reference.optical_modes()))

    def test_faint_colour_does_not_overpower_a_fixed_texture(self):
        eye = default_eye()
        shape = (eye.rings, eye.spokes)
        sight = SimpleNamespace(z=np.ones((*shape, 1)), seen=np.ones(shape, bool), ecc=eye.ecc_of())
        tone = np.zeros(shape)
        field = SimpleNamespace(color_rest=None, coarse_col=lambda: tone,
                                moving_trace=lambda: np.zeros(shape), residual=lambda: np.zeros(shape))
        base = saccade_field(sight, field)[0]
        tone[0, 0] = .001
        faint = saccade_field(sight, field)[0]
        tone[0, 0] = .1
        strong = saccade_field(sight, field)[0]
        self.assertGreater(faint[0, 0], base[0, 0])
        self.assertGreater(strong[0, 0]-base[0, 0], 90*(faint[0, 0]-base[0, 0]))

    def test_observer_separates_input_modes_without_thresholding_them_again(self):
        from hearing.cochlea import SR
        eyes = np.stack([image((x, 0)) for x in (-2, 0, 2)])
        with TemporaryDirectory() as tmp, patch.object(Substrate, "fresh", return_value=Substrate(Hippocampus(), self.bc)):
            src, dest = Path(tmp)/"input.npz", Path(tmp)/"capture.npz"
            np.savez(src, left=eyes, right=eyes, drive=np.zeros((3, SUBSTEPS, len(PORTS))),
                     body=np.full((3, SUBSTEPS, len(SENSES)), .001), pcm=np.zeros((3, round(SR*DT))))
            capture(src, dest)
            with np.load(dest) as data:
                skin, light, sound = data["waves"].transpose(1, 0, 2)
                self.assertTrue(skin.any() and light.any())
                self.assertFalse(sound.any())
                self.assertNotIn("retinal", data)

    def test_a_loop_cannot_pay_for_a_disconnected_unfinished_signal(self):
        # With symmetric loading each partner returns 16/17. A pair is
        # subcritical. Four aligned sites cover their own losses even
        # with the isolated site's power included in the initial budget.
        for count, amplitude in ((2, np.exp(-1.)), (4, 1.)):
            with self.subTest(count=count):
                bc = BeliefCore(512, seed=0, k_bonds=16)
                nbr = bc._lat.nbr
                source = torch.bincount(nbr.flatten()).argmax()
                rows, slots = (nbr == source).nonzero()[:count].T
                c = next(x for x in range(bc.n) if x not in (*rows.tolist(), int(source)))
                bc._MA_tot[rows, slots] = 4*bc._lat.k
                bc._pending = torch.zeros_like(bc.H)
                bc._pending[rows] = bc._pending[c] = 1.
                for _ in range(round(TAU_S/GRAIN_S)):
                    bc._dissipate()
                expected = torch.zeros_like(bc.H)
                expected[rows] = float(amplitude)
                expected[c] = float(np.exp(-1.))
                r = bc.expectation()
                torch.testing.assert_close(r, expected, atol=5e-6, rtol=0.)
                self.assertAlmostEqual(float(r.norm().square()), count*amplitude**2 + np.exp(-2.), places=4)
                self.assertEqual(bc.confirmed_energy, 0.)
