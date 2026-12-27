"""Learned feedback is a current in the residual, never a sensory witness."""
from unittest import TestCase

import numpy as np
import torch

from memory.field import BeliefCore, GRAIN_S, TAU_S
from scripts.resonance_motor import calibrate, measure
from scripts.resonance_probe import OpenCircuit, branch, finish, inputs, learn, recovery, tick


class ResonanceTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trained = []
        for crossed in (False, True):
            bc = BeliefCore(512, seed=0, k_bonds=16)
            cls.z = inputs(bc)
            learn(bc, cls.z, 64, crossed)
            cls.trained.append(bc.ME.clone())

    def circuit(self, crossed=False, *, closed=True):
        cls = BeliefCore if closed else OpenCircuit
        bc = cls(512, seed=0, k_bonds=16)
        bc.ME.copy_(self.trained[int(crossed)])
        bc._refresh()
        return bc

    def test_continuation_follows_exchanged_endings_and_requires_physical_confirmation(self):
        for crossed, name, foil in ((False, "C", "Z"), (True, "Z", "C")):
            bc = self.circuit(crossed)
            rows = branch(bc, self.z, distraction=6)
            self.assertGreater(rows[0]["B"], 0)
            self.assertGreater(rows[-1][name], max(0., rows[0][name], rows[-1][foil]))
            self.assertEqual(bc._m, 0)
            self.assertIsNone(bc.MM)
            before = bc.expectation().clone()
            matched = finish(bc, self.z, 5 if crossed else 2, 2 if crossed else 5)
            torch.testing.assert_close(bc.expectation(), before)
            self.assertGreater(matched["expected"]["confirmed"],
                               max(matched[k]["confirmed"] for k in ("novel", "other", "opposite")))
            self.assertAlmostEqual(matched["expected"]["target"], 0., places=6)
            self.assertGreater(matched["other"]["target"], 0.)
            self.assertEqual(matched["silence"]["confirmed"], 0.)

    def test_closed_and_open_circuits_start_equal_and_pay_for_every_silent_grain(self):
        off, on = [branch(self.circuit(closed=c), self.z) for c in (False, True)]
        self.assertEqual(off[0], on[0])
        self.assertEqual(off[-1]["supply"], 0.)
        self.assertAlmostEqual(off[-1]["energy"]/off[0]["energy"], np.exp(-8.), places=7)
        self.assertGreater(on[-1]["energy"], .9 * on[0]["energy"])
        self.assertGreater(on[-1]["supply"], on[0]["energy"])
        for row in on:
            self.assertAlmostEqual(row["energy"] + row["loss"] - row["supply"], on[0]["energy"], delta=2e-9)
            self.assertEqual(row["released"], on[0]["released"])

    def test_pending_zero_and_waking_do_not_restart_a_learned_wave(self):
        bc = self.circuit()
        bc.live_to(TAU_S)
        self.assertIsNone(bc.expectation())
        tick(bc, self.z[0])
        tick(bc)
        self.assertGreater(float(bc.return_energy), 0.)
        self.assertGreater(float(bc._polarization.norm()), 0.)
        bc._absorbed = bc._pending.clone()
        budget = float(bc.return_energy)
        bc.live_to(bc.lived_to + TAU_S)
        self.assertEqual(float(bc.return_energy), budget)
        self.assertFalse(bc.expectation().any())
        bc.wake_at(0.)
        self.assertIsNone(bc._polarization)
        self.assertEqual(bc.return_energy, 0.)
        self.assertFalse(bc.orienting())
        self.assertTrue(bc.ME.any())

    def test_phase_survives_a_minute_instead_of_just_the_energy(self):
        bc = self.circuit()
        rows = branch(bc, self.z, end=round(60./GRAIN_S), sample=10)
        self.assertEqual(rows[-1]["t"], 60.)
        tail = [r for r in rows if r["t"] >= 4*TAU_S]
        for row in tail:
            self.assertGreater(row["C"], max(0., row["Z"], rows[0]["C"]))
            self.assertEqual(row["released"], rows[0]["released"])
        self.assertGreater(tail[-1]["C"], .9 * tail[0]["C"])

    def test_order_current_cannot_import_an_unrelated_previous_polarization(self):
        bc = self.circuit()
        tick(bc, self.z[0])
        tick(bc)
        r = bc.expectation()
        first = bc._read_hop(bc._ME_tot, bc._lat.gather(r))
        bc._polarization = first
        settled = bc._recurrent_current(r, 0.)
        # A settled order current can only replace in-phase losses where
        # there is actual local return. It cannot rotate or revive a node.
        _, echo = bc._round_trip(bc._MA_tot + bc._ME_tot, r)
        overlap = (r.conj()*echo).real
        self.assertTrue((overlap <= 0).any())
        self.assertFalse(settled[overlap <= 0].any())
        self.assertGreater(float(settled.norm()), 0.)
        self.assertLessEqual(float(settled.norm()), float(r.norm())*(1-np.exp(-GRAIN_S/TAU_S)))
        self.assertLess(float((settled*r.conj()).imag.abs().max()), 1.e-9)
        self.assertGreaterEqual(float((settled*r.conj()).real.min()), 0.)
        bc._polarization = 10j*first
        quadrature = bc._recurrent_current(r, 0.)
        bc._polarization = None
        torch.testing.assert_close(quadrature, bc._recurrent_current(r, 0.))

    def test_full_sequence_releases_more_than_either_partial_match(self):
        results = recovery(self.circuit(), self.z, 2, 5)
        finished = results["both"]
        for control in (results["wrong_end"], results["ending_only"]):
            self.assertEqual(control["before"], finished["before"])
            self.assertLess(finished["later"]["energy"], control["later"]["energy"])
            self.assertLess(finished["later"]["energy"]/finished["measured"]["energy"],
                            control["later"]["energy"]/control["measured"]["energy"])

    def test_two_independent_reversals_reach_the_motor_port(self):
        for crossed in (False, True):
            for wiring in (1, -1):
                bc = self.circuit(crossed)
                calibrate(bc, self.z, wiring, 32)
                # All five layers continue to exchange energy during silence.
                idle = self.circuit(crossed)
                calibrate(idle, self.z, wiring, 32)
                trace = measure(bc, self.z)
                idle.live_to(bc.lived_to)
                sign = -wiring if crossed else wiring
                self.assertGreater(sign*trace[-1]["effect"], 0.)
                self.assertGreater(sign*trace[-1]["output"], 0.)
                torch.testing.assert_close(bc.MM, idle.MM, atol=0., rtol=0.)

    def test_no_self_excitation_on_blank_single_edge_or_one_presentation(self):
        bc = BeliefCore(512, seed=0, k_bonds=16)
        learn(bc, self.z, 1, False)
        tick(bc, self.z[0])
        start = bc.expectation().clone()
        bc.live_to(GRAIN_S + TAU_S)
        self.assertEqual(float(bc.return_energy), 0.)
        torch.testing.assert_close(bc.expectation(), start / np.e)
        bc._ME_tot.zero_()
        bc._ME_tot[0, 0] = 1000.
        self.assertFalse(bc._recurrent_current(self.z[0], 0.).any())
        bc._ME_tot.zero_()
        self.assertFalse(bc._recurrent_current(self.z[0], 0.).any())

    def test_silent_batch_matches_single_steps_without_new_bond_writes(self):
        a, b = self.circuit(), self.circuit()
        for bc in (a, b):
            tick(bc, self.z[0])
        a.live_to(30*GRAIN_S)
        for _ in range(29):
            tick(b)
        for bc in (a, b):
            torch.testing.assert_close(bc.ME, self.trained[0], rtol=0., atol=0.)
            self.assertFalse(bc.MA.any())
            self.assertIsNone(bc._front)
            self.assertFalse(bc.sensory_front().any())
        torch.testing.assert_close(a.expectation(), b.expectation())
        torch.testing.assert_close(a.return_energy, b.return_energy)
        torch.testing.assert_close(a.holding_loss, b.holding_loss)

    def test_pressure_and_high_energy_cannot_amplify_the_residual(self):
        bc = self.circuit()
        tick(bc, self.z[0])
        tick(bc)
        r = bc.expectation()
        self.assertLess(bc._recurrent_current(r, 100.).norm(), bc._recurrent_current(r, 0.).norm())
        for scale in (0., 1.e-6, 1., 1.e4):
            x = scale*r
            free = x*np.exp(-GRAIN_S/TAU_S)
            response = free + bc._recurrent_current(x, 0.)
            self.assertTrue(torch.isfinite(response).all())
            self.assertLessEqual(float(response.norm()), 1.000001 * float(x.norm()))
            self.assertGreaterEqual(float(response.norm()), .999999 * float(free.norm()))
