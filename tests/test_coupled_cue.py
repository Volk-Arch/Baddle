"""Local work balance and the live sensory return share the same bond state."""
import io
import json
from unittest import TestCase

import numpy as np
import torch

from house.bundle import _pack_binary, _unpack_binary, dumps_bundle
from memory import timewaves
from memory.core import GRAIN_S, TAU_S, _KEEP
from memory.field import BeliefCore
from scripts.coupled_cue import confirmation
from scripts.partial_cue import optical_frames


class MaterialTests(TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(17)
        self.nbr = torch.randint(23, (23, 7), generator=g)
        self.state = torch.randn(3, 23, 7, generator=g, dtype=torch.complex128)
        self.z, self.u = torch.randn(2, 23, generator=g, dtype=torch.complex128)

    def test_midpoint_energy_loss_with_no_motion_of_source(self):
        u = 37 * self.u
        k = self.nbr.shape[-1]

        def energy(state):
            rest, x, p = state
            reply = ((rest + x - p) * u[self.nbr]).mean(1)
            energy = (self.z - reply).norm().square() + state[1:].norm().square() / k
            return reply, .5 * energy

        for ds in (.002, .02, .2):
            old = self.state.clone()
            y, before = energy(old)
            actual = timewaves.step_imprint(self.state, self.z, u, self.nbr, ds)
            _, after = energy(self.state)
            torch.testing.assert_close(actual, y)
            loss = ds * ((old[1] + self.state[1]) / 2).norm().square() / k
            torch.testing.assert_close(before - after, loss, rtol=1.e-10, atol=1.e-10)

    def test_turn_drives_elastic_strain_without_a_second_permanent_copy(self):
        start = self.state.clone()
        turn = timewaves.bond_turn(self.z, self.u, self.nbr)
        timewaves.step_imprint(self.state, self.z*0, self.u*0, self.nbr, .02, turn)
        control = start.clone()
        timewaves.step_imprint(control, self.z*0, self.u*0, self.nbr, .02)
        self.assertFalse(torch.equal(control[1], self.state[1]))
        self.assertTrue(torch.equal(self.state[0], start[0]))
        timewaves.relax_imprint(self.state, 7200./TAU_S)
        self.assertFalse(self.state[1:].any())
        self.assertTrue(torch.equal(self.state[0], start[0]))

    def test_dark_interval_is_independent_of_packet_boundaries(self):
        other = self.state.clone()
        for dt in (.21, .63, .16):
            timewaves.relax_imprint(other, dt)
        timewaves.relax_imprint(self.state, 1.)
        torch.testing.assert_close(self.state, other, rtol=1.e-12, atol=1.e-12)


class CoupledCueTests(TestCase):
    def setUp(self):
        self.b = BeliefCore(512, k_bonds=16, seed=40)
        histories, cues, _ = optical_frames(40, (2, 4))
        self.frame, self.cue = histories[0, 0], cues[0]

    def show(self, raw, grains):
        b = self.b
        start, end = b.lived_to, b.lived_to + grains*GRAIN_S
        b.retina(raw, start, end)
        b.live_to(end)

    def test_one_eye_forms_a_trace_and_recruits_expectation_after_sleep(self):
        b = self.b
        self.show(self.frame, 1)
        self.assertFalse(b._front.diffracted.any())
        self.show(self.frame, 240)
        self.assertFalse(b.MA.any())
        self.assertFalse(b.ME.any())
        self.assertFalse(b.expectation().any())
        saved_tot = b._imprint_tot.clone()
        b.wake_at(b.lived_to + 7200., slept=7200.)
        # Лестница Бенна–Фузи переносит равновесие в глубокие слои, сохраняя >99% суммарного следа.
        self.assertGreater(float(b._imprint_ladder[1:].norm()), float(b._imprint_ladder[0].norm()))
        torch.testing.assert_close(b._imprint_tot, saved_tot, rtol=2.e-3, atol=1.e-4)
        self.assertFalse(b._imprint[1:].any())
        z = b._eye_contact(self.cue, False)
        a = np.linalg.norm(self.cue)
        before = b.spatial_return(a*z, a*b._eye_mode(z))
        self.assertTrue(torch.equal(b._imprint_tot, b._water(b._imprint_ladder)))
        self.show(self.cue, 1)
        f = b._front
        torch.testing.assert_close(f.observed, a*z)
        torch.testing.assert_close(f.diffracted, before)
        self.assertLess(float(abs(f.observed.conj() @ before))/b.n, 1.e-6)
        self.assertTrue(b.orienting())
        # MA and ME are empty. Only the incident pulse reaches the port.
        transmitted = np.sqrt(1. - _KEEP**2)
        expected = transmitted * before / (1. + before.abs().square()).sqrt()
        torch.testing.assert_close(b.expectation(), expected)
        self.assertLessEqual(float(expected.abs().max()), transmitted)
        self.show(self.cue, 1)
        torch.testing.assert_close(b.expectation(), expected * _KEEP)

    def test_spatial_coupling_preserves_scale_and_rejects_incoherent_return(self):
        b = self.b
        z = b._eye_contact(self.frame, False)
        other = b._eye_contact(self.cue, False)
        side = other - z * ((z.conj() @ other) / z.norm().square())
        y = z + side
        returned = b._diffracted(z, y)
        self.assertGreater(float(returned.norm()), 0.)
        for a in (0., .01, .1, 1., 10.):
            torch.testing.assert_close(b._diffracted(a*z, a*y), a*returned)
        self.assertFalse(b._diffracted(z, side).any())
        self.assertFalse(b._diffracted(z, -y).any())

    def test_silence_binary_json_and_legacy(self):
        b = self.b
        self.show(self.frame, 16)
        saved = b.to_dict()
        old = b._imprint.clone()
        b.live_to(b.lived_to + 19*GRAIN_S)
        timewaves.relax_imprint(old, 19*GRAIN_S/TAU_S)
        torch.testing.assert_close(b._imprint, old)
        frozen = saved["crystal_imprint"].copy()
        self.assertFalse(np.array_equal(frozen, b._imprint.cpu().numpy()))
        stream = io.BytesIO()
        _pack_binary({"soul": {"belief_core": saved}, "hearing": {"codes": {}}}, stream)
        binary = _unpack_binary(stream)["soul"]["belief_core"]
        for obj in (binary, json.loads(dumps_bundle(b.to_dict()))):
            actual = BeliefCore.from_dict(obj)
            expected = frozen if obj is binary else old.cpu().numpy()
            np.testing.assert_allclose(actual._imprint.cpu().numpy(), expected, atol=1.e-7, rtol=6.e-4)
        binary.pop("crystal_imprint")
        self.assertIsNone(BeliefCore.from_dict(binary)._imprint)
        for bad in (frozen[:2], frozen.real, frozen*np.nan):
            with self.assertRaisesRegex(ValueError, "crystal_imprint"):
                BeliefCore.from_dict(dict(binary, crystal_imprint=bad))

    def test_next_contact_confirms_the_missing_part_after_reload(self):
        cue = np.zeros((2, 4))
        cue[:, 0] = .5
        right = np.zeros_like(cue)
        right[:, 3] = .5
        self.show(cue + right, 240)
        t = self.b.lived_to + 7200.
        self.b.wake_at(t, slept=7200.)
        state = self.b.to_dict()
        power, hit = confirmation(state, t, cue, right)
        other_power, miss = confirmation(state, t, cue, np.roll(right, -1, axis=1))
        self.assertAlmostEqual(power, other_power, places=9)
        self.assertGreater(hit, miss)
        self.assertGreater(hit, 0.)
        state.pop("crystal_imprint")
        self.assertEqual(confirmation(state, t, cue, right), (0., 0.))
