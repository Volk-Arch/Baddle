"""Tests for Baddle-Zero minimal emergent 10D crystal core (memory/zero.py)."""
from __future__ import annotations

from copy import deepcopy
import os
from unittest import TestCase, skipUnless

import numpy as np
import torch

from memory.zero import TAU_MOTOR_S, ZeroCore
from scripts.grating_return import RAD_PER_PAN, grating, record
from scripts.pan_fixture import Head
from scripts.partial_cue import optical_frames


class ZeroCoreTests(TestCase):
    def test_load_closes_on_one_residual_for_overlapping_real_windings(self):
        c = ZeroCore(n=512, k=16, seed=3)
        # The first two connections are identical. Their induced currents
        # must share their common effect even for a rank deficient load.
        ports = ("one", "one", "another")
        poles = c.motor_poles(ports)
        c.W_tot.copy_(poles[0, c.lat.nbr].conj())
        r = c.forward_read(c.W_tot, poles[0]) + .2j * poles[2]
        rest = c.loaded_residual(r, ports, .4)
        torch.testing.assert_close(rest, c.loaded_residual(r, ports[::-1], .4))
        drive = c.adjoint_read(c.W_tot, rest)
        current = .4 * (poles.conj() @ drive).real / c.winding_scale
        torch.testing.assert_close(current[0], current[1])
        self.assertGreater(float(current[0]), 0.)
        effect = c.forward_read(c.W_tot, current.to(poles.dtype) @ poles)
        torch.testing.assert_close(rest + effect, r)
        self.assertLess(float(rest.norm()), float(r.norm()))

    def test_removing_one_response_matches_disconnection_with_inertia_and_exploration(self):
        c = ZeroCore(n=512, k=16, seed=8)
        ports = ("eye.pan", "room.pan", "room.slide")
        a = c.project(np.eye(4)[0])
        b = c.project(np.eye(4)[1])
        c.step(a + b, .5, windings=ports)
        cut = deepcopy(c)
        cut.adjoint_read = lambda bonds, wave: torch.zeros_like(wave)
        out = c.step(a, .1, windings=ports)
        cut.step(a, .1, windings=ports)
        self.assertGreater(float(out["response"].norm()), 0.)
        self.assertGreater(float(cut.motor_wave.norm()), 0.)
        np.testing.assert_allclose(c.act(ports, wave=c.motor_wave - out["response"]),
                                   cut.act(ports), atol=1e-6)
        torch.testing.assert_close(c.W_tot, cut.W_tot)

    def test_new_response_loads_the_same_interval_mean_as_the_copy(self):
        base = ZeroCore(n=512, k=16, seed=8)
        ports = ("a", "b")
        a, b = (base.project(x) for x in np.eye(2))
        base.step(a + b, .5)
        poles = base.motor_poles(ports)
        for dt in (0., 1/60, .1, .5):
            c = deepcopy(base)
            w_before = c.W_tot.clone()
            out = c.step(a, dt, windings=ports)
            # Independent midpoint integration of the rise of the new current (using pre-write W).
            t = dt * (np.arange(1024) + .5) / 1024
            mean = np.mean(1 - np.exp(-t / TAU_MOTOR_S))
            # `out["response"]` equals (1 - exp(-dt/TAU_MOTOR_S)) * damp * drive_learned.
            if not dt:
                self.assertFalse(out["response"].any())
            else:
                h = dt / TAU_MOTOR_S
                damp = 1.0 / (1.0 + 2.0 * base.frustration)
                learned_drive = out["response"] / ((1.0 - float(np.exp(-h))) * damp)
                current = (poles.conj() @ learned_drive).real * (mean / c.winding_scale)
                effect = c.forward_read(w_before, current.to(poles.dtype) @ poles)
                torch.testing.assert_close(learned_drive, c.adjoint_read(w_before, out["mismatch"] - effect))
        self.assertGreater(float(effect.norm()), 1.e-5)

    def test_passive_current_is_independent_of_exposure_partition(self):
        c = ZeroCore(n=512, k=16, seed=19)
        rng = np.random.default_rng(1)
        a, b = [c.project(rng.normal(size=16)) for _ in range(2)]
        c.step(a, .5)
        d = deepcopy(c)
        c.step(b, 1.)
        for dt in (.01, .32, .04, .63):
            d.step(b, dt)
        for name in ("H", "fatigue"):
            torch.testing.assert_close(getattr(d, name), getattr(c, name))
        c.sleep(0.)
        self.assertFalse(c.fatigue.any())
        self.assertFalse(c.motor_wave.any())
        self.assertEqual(c.frustration, 0.0)

    def test_writing_never_changes_the_current_readout(self):
        c = ZeroCore(n=512, k=16, seed=5)
        rng = np.random.default_rng(5)
        a, b = [c.project(rng.normal(size=12)) for _ in range(2)]
        c.step(a, .5)
        w_before = c.W_tot.clone()
        copy = c.motor_copy_wave(["pan"], [.4])
        z_in = a + b
        u = c.lat.hop(z_in) * (z_in.norm() / np.sqrt(c.n))
        expected_reply = c.forward_read(w_before, u)
        expected_mm = c.diffract(z_in, expected_reply)
        out = c.step(z_in, .3, motor_copy=copy)
        self.assertGreater(float(c.mismatch.norm()), 0.)
        self.assertFalse(torch.equal(c.W_tot, w_before))
        torch.testing.assert_close(out["reply"], expected_reply)
        torch.testing.assert_close(out["mismatch"], expected_mm)

    def test_01_partial_cue_recall_after_sleep_from_single_tensor_W(self):
        wins, sims = 0, []
        for seed in range(88, 92):
            histories, cues, _ = optical_frames(seed, (4, 8))
            for h_idx in range(2):
                zc = ZeroCore(n=512, k=16, seed=seed)
                for _ in range(6):
                    for img in histories[h_idx]:
                        for _ in range(8):
                            zc.step(zc.project(img), 0.1)
                    zc.sleep(0.0)
                zc.sleep(7200.0)
                for c_idx in range(2):
                    probe = deepcopy(zc)
                    mm = probe.step(probe.project(cues[c_idx]), 0.03)["mismatch"]
                    t_good = zc.project(histories[h_idx, c_idx] - cues[c_idx])
                    t_bad = zc.project(histories[1 - h_idx, c_idx] - cues[c_idx])
                    sg = float(abs(torch.vdot(mm, t_good)) / (mm.norm() * t_good.norm()).clamp_min(1e-12))
                    sb = float(abs(torch.vdot(mm, t_bad)) / (mm.norm() * t_bad.norm()).clamp_min(1e-12))
                    wins += int(sg > sb)
                    sims.append(sg ** 2)
        self.assertEqual(wins, 16)
        self.assertGreater(float(np.mean(sims)), 0.35)

    def test_02_directed_causal_order_and_sleep_consolidation_on_same_W(self):
        zc = ZeroCore(n=512, k=16, seed=11)
        rng = np.random.default_rng(11)
        a, b, c, x = [zc.project(rng.standard_normal(16)) for _ in range(4)]
        for _ in range(15):
            zc.sleep(0.0)
            zc.step(a, 0.2)
            zc.step(b, 0.2)
            zc.step(c, 0.2)
        zc.sleep(7200.0)
        self.assertGreater(float(zc.W[1:].norm()), float(zc.W[0].norm()))
        mm = zc.step(a, 0.05)["mismatch"]
        cos_ab = float((mm.conj() @ b).real / (mm.norm() * b.norm()).clamp_min(1e-12))
        cos_ax = float((mm.conj() @ x).real / (mm.norm() * x.norm()).clamp_min(1e-12))
        self.assertGreater(cos_ab, 0.75)
        self.assertLess(abs(cos_ax), 0.15)

    def test_03_tilted_book_zeigarnik_equilibrium_without_rewards_or_buffers(self):
        zc = ZeroCore(n=512, k=16, seed=7)
        pole = zc.motor_poles(["hand"])[0]
        th_grid = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)

        def book(theta: float) -> torch.Tensor:
            return zc.project(np.cos(th_grid + theta))

        for _ in range(20):
            for sgn in (1.0, -1.0):
                zc.sleep(0.0)
                zc.step(book(0.0), 0.1)
                zc.step(book(0.25 * sgn), 0.1, motor_copy=pole * sgn)
        zc.sleep(0.0)
        for _ in range(40):
            zc.step(book(0.0), 0.1)
        zc.sleep(7200.0)

        out = {}
        for th0 in (0.0, 0.8, -0.8):
            cur = deepcopy(zc)
            th = th0
            for _ in range(40):
                cur.step(book(th), 0.1, windings=("hand",))
                u = cur.act(["hand"])[0]
                th = float(np.clip(th + 0.15 * u, -1.2, 1.2))
            out[th0] = (th, abs(u))
        self.assertLess(abs(out[0.0][0]), 0.02)
        self.assertLess(out[0.0][1], 0.01)
        self.assertLess(abs(out[0.8][0]), 0.15)
        self.assertLess(abs(out[-0.8][0]), 0.15)

    @skipUnless(os.environ.get("BADDLE_TEST_ROOM") == "1", "needs Godot and Baddle_World")
    def test_04_live_godot_sustained_return_both_polarities(self):
        with Head() as head:
            practice, poses = record(head, 0.5)
            ports = ["pan"]
            for pol in (1, -1):
                base = ZeroCore(n=512, k=16, seed=4)
                pole = base.motor_poles(ports)[0]
                for side in (-1, 1) * 2:
                    base.sleep(0.0)
                    for drive, positions in practice[side]:
                        cmd = pol * drive
                        z = base.project(grating(positions[-1]))
                        base.step(z, 0.1, motor_copy=pole * float(cmd) if abs(cmd) > 1e-6 else None)
                base.sleep(0.0)
                for side in (-1, 1):
                    ref = poses[side]
                    trained = deepcopy(base)
                    z_ref = trained.project(grating(ref))
                    for _ in range(60):
                        trained.step(z_ref, 0.1)
                    trained.sleep(7200.0)
                    gains = {}
                    for cut in ("intact", "open"):
                        b = deepcopy(trained)
                        head.reset()
                        cmd = 0.0
                        for _ in range(60):
                            pos = head.step(pol * cmd)
                            z = b.project(grating(pos[-1]))
                            b.step(z, 0.1, motor_copy=pole * float(cmd) if abs(cmd) > 1e-6 else None,
                                   windings=ports)
                            cmd = b.act(ports, open_loop=(cut == "open"))[0]
                        gains[cut] = float(np.degrees(RAD_PER_PAN * (abs(ref) - abs(ref - pos[-1]))))
                    self.assertGreater(gains["intact"], 12.0, (pol, side, gains))
                    self.assertAlmostEqual(gains["open"], 0.0, places=3)

    def test_05_biological_adaptation_reverses_out_of_stall_and_recovers_on_change(self):
        """При застревании (мир не отвечает, dz ≈ 0) адаптация `fatigue` сама снимает
        давление и уводит моторику в другое/обратное направление; при возврате отклика мира тает."""
        zc = ZeroCore(n=512, k=16, seed=19)
        rng = np.random.default_rng(19)
        ports = ["drive", "turn", "pan", "lift"]
        wall = zc.project(rng.standard_normal(32))
        zc.step(wall, 0.1, windings=ports)
        u0 = np.array(zc.act(ports), dtype=np.float64)
        self.assertGreater(float(np.linalg.norm(u0)), 0.05)

        # Застреваем перед неподвижной стеной на 6 секунд (dz == 0):
        cosines = []
        for _ in range(60):
            zc.step(wall, 0.1, windings=ports)
            u = np.array(zc.act(ports), dtype=np.float64)
            c = float(np.dot(u, u0) / (np.linalg.norm(u) * np.linalg.norm(u0) + 1e-9))
            cosines.append(c)
        fat_stalled = float(zc.fatigue.norm())
        self.assertGreater(fat_stalled, 0.0)
        # Адаптация обязана увести действие от застрявшего направления (откат / смена курса)
        self.assertLess(min(cosines), -0.2, f"Motor never backed off from stall: min_cos={min(cosines):.3f}")

        # Как только мир снова начинает живо откликаться (меняющийся поток z), утомление спадает
        for _ in range(50):
            zc.step(zc.project(rng.standard_normal(32)), 0.1, windings=ports)
        self.assertLess(float(zc.fatigue.norm()), 0.5 * fat_stalled)
