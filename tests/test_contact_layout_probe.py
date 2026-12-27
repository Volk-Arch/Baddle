"""Open-loop contact geometry study. Only the unchanged control must match."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import torch

from memory.crystal import EAR, EYE, SKIN, contact_sites
from memory.field import BeliefCore, GRAIN_S
from scripts.contact_layout_probe import compare
from scripts.contact_replay import history_effect


class ReplayTests(TestCase):
    def test_same_retinal_change_cancels_on_both_sides_and_uses_its_own_prior(self):
        rows = [dict(seed=2, familiar="a", prior=10, same=4, different=13),
                dict(seed=2, familiar="b", prior=12, same=6, different=14),
                dict(seed=2, familiar="empty", prior=1, same=-1, different=4)]
        measured = history_effect(rows)
        self.assertEqual([r["empty"] for r in measured], [-2, 3, -3, 2])
        self.assertEqual([r["excess"] for r in measured], [-4, 0, -3, 0])


class LayoutProbeTests(TestCase):
    @classmethod
    def setUpClass(cls):
        # Run the CPU entry point even if the test host has a CUDA device.
        script = Path(__file__).resolve().parents[1] / "scripts" / "contact_layout_probe.py"
        with TemporaryDirectory() as folder:
            path = Path(folder) / "measurements.json"
            subprocess.run([sys.executable, "-B", str(script), "--output", str(path)], check=True)
            cls.report = json.loads(path.read_bytes())

    def test_same_placement_reproduces_nonempty_field_and_memory(self):
        self.assertFalse(self.report["feedback"])
        control = self.report["repeat"]
        self.assertEqual(control["changed_sites"], 0)
        for key in ("H", "area", "MA", "ME", "MM", "front", "pending", "absorbed", "expectation", "outlet"):
            with self.subTest(key=key):
                values = control["norms"][key]
                self.assertGreater(values["baseline"], 0.)
                self.assertEqual(values["delta"], 0.)

    def test_placement_changes_field_and_measured_output_trace(self):
        spread = self.report["spread"]
        self.assertGreater(spread["changed_sites"], 0)
        self.assertGreater(spread["norms"]["H"]["delta"], 0.)
        actual = np.array(spread["outlet"])
        self.assertEqual(len(actual), self.report["grains"])
        delta = np.linalg.norm(actual-self.report["outlet"])
        self.assertGreater(delta, 0.)
        self.assertAlmostEqual(delta, spread["norms"]["outlet"]["delta"])
        for key in ("MA", "ME", "MM", "front", "expectation"):
            self.assertGreater(spread["norms"][key]["delta"], 0., key)

    def test_different_memory_at_equal_norm_is_detected(self):
        sites = np.arange(3)
        def example(value):
            return sites, dict(ME=np.array([value]), outlet=np.zeros(1))
        result = compare(example(1j), example(-1j))
        self.assertEqual(result["norms"]["ME"]["relative"], 2.)
        self.assertIsNone(result["norms"]["outlet"]["relative"])


class ContactBasisTests(TestCase):
    def test_common_mode_reproduces_terminal_even_for_unequal_group_sizes(self):
        # Deliberately include collisions between the first row and destinations.
        sites = np.random.default_rng(4).permutation(512)[:3*17].reshape(3, 17)
        bc = BeliefCore(512, k_bonds=16, sites=sites)
        medium = bc.medium
        sites.fill(0)
        self.assertEqual(int(medium.sites.unique().numel()), 3*17)
        generator = torch.Generator(device=bc.H.device).manual_seed(14)
        x, y = torch.randn(2, 3, bc.n, device=bc.H.device, dtype=bc.H.dtype, generator=generator)
        for port in (EYE, EAR, SKIN):
            measured = medium.wire(x, port)
            back = medium.wire(y, port, adjoint=True)
            for j in range(17):
                group = x[:, j::17]
                torch.testing.assert_close(measured[:, medium.sites[port,j]],
                                           group.sum(-1)/np.sqrt(group.shape[1]))
            self.assertTrue((medium.terminal(measured, port).norm(dim=1) <= x.norm(dim=1)).all())
            torch.testing.assert_close(medium.terminal(measured, port), medium.project(x))
            torch.testing.assert_close(medium.wire(measured, port, adjoint=True), x)
            torch.testing.assert_close(measured @ measured.mH, x @ x.mH, atol=3e-5, rtol=1e-5)
            torch.testing.assert_close(measured @ y.mH, x @ back.mH, atol=3e-5, rtol=1e-5)

    def test_opposing_wires_do_not_light_the_patch_but_remain_distinct(self):
        bc = BeliefCore(512, k_bonds=16)
        z = torch.zeros_like(bc.H)
        z[3], z[3+16] = 1j, -1j
        bc.incident(z, 1., fresh=z)
        bc.live_to(GRAIN_S)
        self.assertFalse(bc.H.any())
        self.assertGreater(float(bc.sensory_front().norm()), 0.)
        torch.testing.assert_close(bc.medium.wire(bc._front[1], EAR, adjoint=True), z)

    def test_isolated_patch_remains_distinguishable_as_power_falls(self):
        bc = BeliefCore(512, k_bonds=16)
        for i, phase in enumerate(np.random.default_rng(13).uniform(0, 2*np.pi, (8, bc.n))):
            bc._alloc(str(i), phase)
        bc._flow()
        patch = torch.zeros_like(bc.H)
        patch[bc.medium.sites[EYE]] = bc.medium.project(bc.Z[0])
        bc._bond_write_both(bc.MK[0], bc._MK_tot, bc.Z[0], bc.Z[0])
        bc._mk_active = True
        self.assertFalse(bc._presence(0*patch).any())
        initial = bc._presence(patch)
        full = bc._presence(patch)  # response with the same phase now in MK
        self.assertGreater(float(full[0]), float(initial[0]))
        self.assertGreater(float(full[0]), float(full[1:].max()))
        bc.u.zero_()
        bc._presence(.001*patch)
        faint = bc._presence(.001*patch)
        torch.testing.assert_close(faint, .001*full, rtol=1e-4, atol=1e-9)

    def test_only_the_moved_organ_changes_its_measurement(self):
        sites = contact_sites(512, 16)
        changed = sites.copy()
        changed[SKIN] = changed[SKIN, ::-1]
        def expose(layout):
            bc = BeliefCore(512, k_bonds=16, sites=layout)
            bc.incident(bc._z(np.arange(512)), 1.)
            bc.retina(np.array([.01, 1j]), 0., GRAIN_S)
            bc.feel("x", np.arange(512), 0., GRAIN_S, 1.)
            bc.live_to(GRAIN_S)
            return bc._front[4]
        a, b = expose(sites), expose(changed)
        self.assertEqual(len(a), 3)
        for i in (0, 1):
            torch.testing.assert_close(a[i], b[i], rtol=0., atol=0.)
        self.assertGreater(float((a[2]-b[2]).norm()), 0.)

    def test_memory_keeps_its_own_layout_and_old_files_keep_the_original_basis(self):
        bc = BeliefCore(512, k_bonds=16, sites=contact_sites(512, 16, spread=True))
        phase = np.arange(512)
        x = bc._z(phase)
        bc.feel("x", phase, 0., GRAIN_S, 1.)
        bc.incident(x, 1.)
        bc.live_to(GRAIN_S)
        loaded = BeliefCore.from_dict(bc.to_dict())
        torch.testing.assert_close(loaded._MA_tot, bc._MA_tot)
        torch.testing.assert_close(loaded.Z[loaded._r("x")], bc.medium.wire(x, SKIN))
        self.assertTrue(loaded._skin_rows)
        loaded._release([loaded._r("x")])
        self.assertFalse(loaded._skin_rows)
        new = loaded._alloc("new", phase)
        torch.testing.assert_close(loaded.Z[new], x)
        for port in (EYE, EAR, SKIN):
            torch.testing.assert_close(loaded.medium.wire(x, port), bc.medium.wire(x, port))
        old = BeliefCore(512, k_bonds=16, coupled=False).to_dict()
        del old["contact_basis"], old["contact_sites"]
        legacy = BeliefCore.from_dict(old)
        legacy.incident(x, 1.)
        legacy.live_to(GRAIN_S)
        torch.testing.assert_close(legacy.sensory_front(), legacy._lat.hop(x))
        self.assertEqual(legacy.to_dict()["contact_basis"], 0)
        with self.assertRaises(ValueError):
            BeliefCore.from_dict(dict(old, contact_basis=1))
