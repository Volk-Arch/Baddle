"""Invariants of the grating apparatus. These tests do not require Godot."""
import os
from unittest import TestCase, mock

import numpy as np
import torch

from scripts.grating_return import (
    CUTS, RAD_PER_PAN, SIDES, SLEEP_S, SUBSTEPS, branch, calibrate,
    familiar, grating, probe, summarize,
)


class StationaryHead:
    """Test double for a disconnected transmission at a known position."""
    def reset(self):
        self.commands = []
        self.force = np.zeros(SUBSTEPS)

    def step(self, command):
        self.commands.append(command)
        return np.zeros(SUBSTEPS)


class GratingReturnTests(TestCase):
    def test_pose_is_carried_by_phase_at_constant_optical_power(self):
        for q in (-1., -.41, 0., .17, 1.):
            picture = grating(q)
            self.assertEqual(picture.shape, (4, 8))
            self.assertAlmostEqual(float(picture.mean()), 0.)
            self.assertAlmostEqual(float(np.linalg.norm(picture)), 1.)
            self.assertAlmostEqual(float(np.vdot(grating(0.), picture)), np.cos(q * RAD_PER_PAN))

    def test_cuts_share_the_same_history_and_first_exposure(self):
        # The open branch subtracts two identical projections. Parallel
        # arrivals must reduce in the same order for the exact zero control.
        self.enterContext(mock.patch.dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8"))
        self.addCleanup(torch.use_deterministic_algorithms,
                        torch.are_deterministic_algorithms_enabled(),
                        warn_only=torch.is_deterministic_algorithms_warn_only_enabled())
        torch.use_deterministic_algorithms(True)
        practice = {s: [(0., np.zeros(SUBSTEPS)), (s*.4, s*np.linspace(.01, .1, SUBSTEPS))]
                    for s in SIDES}
        base = calibrate(4, practice, repeats=1, polarity=-1)
        b = familiar(base, grating(-.45))
        base.wake_at(0., slept=SLEEP_S)
        self.assertGreater(float(base._MM_tot.norm()), 0.)
        torch.testing.assert_close(b._MM_tot, base._MM_tot)
        self.assertTrue(b._imprint.any())
        self.assertIsNone(b._front)
        self.assertIsNone(b.expectation())
        self.assertFalse(b._motor_wave.any())
        stripped = branch(b, "no_imprint")
        self.assertIsNone(stripped._imprint)
        torch.testing.assert_close(stripped._MM_tot, b._MM_tot)
        torch.testing.assert_close(stripped._ME_tot, b._ME_tot)

        head = StationaryHead()
        first = {}
        for cut in CUTS:
            a, c = probe(b, head, -1, cut, 2)
            first[cut] = a
            self.assertEqual(head.commands, [0., -a["next"]])
            self.assertEqual(c["command"], a["next"])
        for key in ("pan", "command", "R", "diffracted", "mm_projection"):
            self.assertAlmostEqual(first["intact"][key], first["open"][key], places=6)
        self.assertEqual(first["open"]["current_projection"], 0.)
        self.assertGreater(first["intact"]["diffracted"], 0.)
        self.assertEqual(first["no_imprint"]["diffracted"], 0.)
        self.assertIsNone(b.expectation())

    def test_physical_gain_penalizes_overshoot_and_accounts_for_reversed_wiring(self):
        trials = []
        for ref, pan in [(.2, .6), (-.2, -.1)]:
            rows = [dict(pan=pan, next=-ref, current_projection=-ref)]
            trials.append(dict(reference=ref, polarity=-1, measurements={k: rows for k in CUTS}))
        result = summarize(trials)["intact"]
        self.assertEqual(result["closer"], 1)
        self.assertEqual(result["first_toward"], 2)
        self.assertEqual(result["projection_toward"], 2)
        self.assertAlmostEqual(result["gain_degrees"], np.degrees(-.05 * RAD_PER_PAN))

    def test_consolidated_imprint_sustains_aligned_tension_and_stops_on_confirmation(self):
        """После сна равновесие `_imprint` переходит в глубокие слои лестницы Бенна–Фузи,
        а в `_motor_incident` живой геометрический склон `_front.diffracted` усиливает
        только открытое согласованное ожидание `rest` и мгновенно гаснет при подтверждении."""
        practice = {s: [(0., np.zeros(SUBSTEPS)), (s*.4, s*np.linspace(.01, .1, SUBSTEPS))]
                    for s in SIDES}
        base = calibrate(6, practice, repeats=2, polarity=1)
        b = familiar(base, grating(.5))
        # После 2 ч сна глубокие слои держат >85% консолидированной геометрии.
        self.assertGreater(float(b._imprint_ladder[1:].norm()), float(b._imprint_ladder[0].norm()))
        # Предъявляем смещённый вид 0.0 -> рождается rest и живой склон diffracted.
        b.retina(grating(0.0), 0., .03)
        b.live_to(.03)
        rest = b.expectation()
        live = b._front.diffracted
        self.assertGreater(float(rest.norm()), 0.)
        self.assertGreater(float(live.norm()), 0.)
        w = b._motor_coupling.winding[0]
        # 1) Согласованный склон строго усиливает проекцию ожидания на обмотку.
        with_live = float(torch.vdot(w, b.motor_current(rest) - b.motor_current(None)).real)
        saved_front = b._front
        b._front = b._front._replace(diffracted=live * 0)
        without_live = float(torch.vdot(w, b.motor_current(rest) - b.motor_current(None)).real)
        b._front = saved_front
        self.assertGreater(abs(with_live), abs(without_live))
        self.assertGreater(with_live * without_live, 0.)
        # 2) При встречном ожидании (-rest) склон не меняет его знак (проекция >= 0 вдоль r̂).
        rival = float(torch.vdot(w, b.motor_current(-rest) - b.motor_current(None)).real)
        self.assertLess(rival * with_live, 0.)
        # 3) При полном подтверждении (rest == 0) и при разрыве (rest is None) вклад равен нулю.
        zero_confirmed = b.motor_current(rest * 0) - b.motor_current(None)
        torch.testing.assert_close(zero_confirmed, zero_confirmed * 0)
