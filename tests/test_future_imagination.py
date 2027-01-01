"""Tests for emergent Levels 3-5 inside ZeroCore.step() + act():
no external planning/imagination functions — foresight, future cones,
puzzle-hole discovery, multi-step horizon, and cue-evoked goal action
all emerge directly from the single plastic tensor W and live forecast wave."""
from __future__ import annotations

from copy import deepcopy
from unittest import TestCase

import numpy as np
import torch

from memory.zero import ZeroCore


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.conj() @ b).real / (a.norm() * b.norm()).clamp_min(1e-12))


class FutureImaginationTests(TestCase):
    def test_level3_unseen_line_combination_and_shuffled_control(self):
        """Level 3 (Foresight): unseen (height x slope) combination vs shuffled control."""
        xs = np.linspace(-1.0, 1.0, 24)
        ys = np.linspace(-1.0, 1.0, 24)
        xx, yy = np.meshgrid(xs, ys)

        def render(h: float, m: float, half: str) -> np.ndarray:
            dist = np.abs(yy - (h + m * xx)) / np.sqrt(1.0 + m * m)
            img = np.exp(-0.5 * (dist / 0.22) ** 2).astype(np.float32)
            if half == "left":
                img[:, 12:] = 0.0
            elif half == "right":
                img[:, :12] = 0.0
            return img.reshape(-1)

        heights = np.linspace(-0.55, 0.55, 7)
        slopes = np.linspace(-0.75, 0.75, 7)
        held_out = (float(heights[4]), float(slopes[4]))
        pairs = [
            (float(h), float(m))
            for h in heights
            for m in slopes
            if not (abs(h - held_out[0]) < 1e-6 and abs(m - held_out[1]) < 1e-6)
        ]
        lefts = [render(h, m, "left") for h, m in pairs]
        rights = [render(h, m, "right") for h, m in pairs]
        mean_l = np.mean(lefts, axis=0)
        mean_r = np.mean(rights, axis=0)

        def probe(shuffle: bool, seed: int) -> tuple[float, float, float]:
            zc = ZeroCore(n=1024, k=32, seed=seed)
            rng = np.random.default_rng(seed)
            order = np.arange(len(rights))
            if shuffle:
                rng.shuffle(order)
            for _ in range(4):
                for i in range(len(pairs)):
                    zc.sleep(0.0)
                    z = zc.project((lefts[i] - mean_l) + (rights[order[i]] - mean_r))
                    for _ in range(3):
                        zc.step(z, 0.1)
            zc.sleep(7200.0)
            lt = zc.project(render(*held_out, "left") - mean_l)
            rt = zc.project(render(*held_out, "right") - mean_r)
            ro = zc.project(render(held_out[0], -0.75, "right") - mean_r)
            ri = zc.project(render(-0.55, -0.75, "right") - mean_r)
            pred = zc.step(lt, 0.05)["mismatch"]
            return _cos(pred, rt), _cos(pred, ro), _cos(pred, ri)

        t_true, t_other, t_incompat = probe(shuffle=False, seed=42)
        s_true, _, _ = probe(shuffle=True, seed=42)
        self.assertGreater(t_true, t_other + 0.05)
        self.assertGreater(t_true, t_incompat + 0.08)
        self.assertGreater(t_true, s_true + 0.10)

    def test_level3b_future_cone_holds_multiple_branches_and_narrows_on_cue(self):
        """Open context keeps compatible futures open inside step()['mismatch'] and narrows on cue."""
        zc = ZeroCore(n=1024, k=32, seed=7)
        rng = np.random.default_rng(7)
        ctx = zc.project(rng.standard_normal(32))
        c1, c2 = [zc.project(rng.standard_normal(32)) for _ in range(2)]
        b1, b2, b3, b4 = [zc.project(rng.standard_normal(32)) for _ in range(4)]

        for _ in range(15):
            zc.sleep(0.0); zc.step(ctx + c1, 0.2); zc.step(b1, 0.2)
            zc.sleep(0.0); zc.step(ctx + c2, 0.2); zc.step(b2, 0.2)
        zc.sleep(7200.0)

        open_cone = deepcopy(zc).step(ctx, 0.05)["mismatch"]
        self.assertGreater(_cos(open_cone, b1), 0.40)
        self.assertGreater(_cos(open_cone, b2), 0.40)
        self.assertLess(abs(_cos(open_cone, b3)), 0.20)
        self.assertLess(abs(_cos(open_cone, b4)), 0.20)

        cone_1 = deepcopy(zc).step(ctx + c1, 0.05)["mismatch"]
        cone_2 = deepcopy(zc).step(ctx + c2, 0.05)["mismatch"]
        self.assertGreater(_cos(cone_1, b1), _cos(cone_1, b2) + 0.40)
        self.assertGreater(_cos(cone_2, b2), _cos(cone_2, b1) + 0.40)


    def test_level4_puzzle_hole_recognizes_never_seen_whole_at_first_meeting(self):
        """Level 4 (Discovery): surrounding relations C_i <-> F_i define the shape of a
        never-seen composite element X_true = F0 + F1 + F2 + F3."""
        zc = ZeroCore(n=1024, k=32, seed=13)
        rng = np.random.default_rng(13)
        ctx = [zc.project(rng.standard_normal(32)) for _ in range(4)]
        feat = [zc.project(rng.standard_normal(32)) for _ in range(4)]
        wrong = [zc.project(rng.standard_normal(32)) for _ in range(4)]

        for _ in range(12):
            for i in range(4):
                zc.sleep(0.0)
                for _ in range(5):
                    zc.step(ctx[i] + feat[i], 0.1)
        zc.sleep(7200.0)

        hole = zc.step(ctx[0] + ctx[1] + ctx[2] + ctx[3], 0.05)["mismatch"]
        x_true = feat[0] + feat[1] + feat[2] + feat[3]
        x_half = feat[0] + feat[1] + wrong[2] + wrong[3]
        x_wrong = wrong[0] + wrong[1] + wrong[2] + wrong[3]

        s_true = _cos(hole, x_true)
        self.assertGreater(s_true, 0.50)
        self.assertGreater(s_true, _cos(hole, x_half) + 0.15)
        self.assertGreater(s_true, _cos(hole, feat[0]) + 0.15)
        self.assertLess(_cos(hole, x_wrong), 0.15)

    def test_level4b_live_two_step_horizon_inside_single_step(self):
        """A single ordinary step(S0) automatically populates both 1-step mismatch (S1)
        and 2-step future horizon (S2) inside the organism's live forecast wave."""
        zc = ZeroCore(n=1024, k=32, seed=21)
        rng = np.random.default_rng(21)
        s = [zc.project(rng.standard_normal(32)) for _ in range(5)]
        for _ in range(20):
            zc.sleep(0.0)
            for i in range(4):
                zc.step(s[i], 0.2)
        zc.sleep(7200.0)

        out = zc.step(s[0], 0.1)
        self.assertGreater(_cos(out["mismatch"], s[1]), 0.80)
        self.assertGreater(_cos(out["horizon"], s[2]), 0.75)
        self.assertLess(abs(_cos(out["horizon"], s[4])), 0.35)
        self.assertGreater(_cos(out["forecast"], s[1]), 0.70)
        self.assertGreater(_cos(out["forecast"], s[2]), 0.12)

    def test_level5_cue_evoked_future_drives_world_after_cue_ends_purely_via_step_and_act(self):
        """Level 5: without any external planner or resting norm, a brief cue evokes
        an imagined future in self.forecast; after the cue disappears, ordinary step() + act()
        drive reality in opposite directions for cue_R vs cue_L while silence stays near 0."""
        zc = ZeroCore(n=1024, k=32, seed=99)
        rng = np.random.default_rng(99)
        pole = zc.motor_poles(["step"])[0]
        grid = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)

        def state(x: float) -> torch.Tensor:
            return zc.project(np.cos(grid + 0.55 * x))

        cue_r = zc.project(rng.standard_normal(24))
        cue_l = zc.project(rng.standard_normal(24))

        for ep in range(12):
            for x in (-1.5, -0.9, -0.3, 0.3, 0.9, 1.5):
                for sgn in ((1.0, -1.0) if ep % 2 == 0 else (-1.0, 1.0)):
                    zc.sleep(0.0)
                    zc.step(state(x), 0.1)
                    zc.step(state(x + 0.35 * sgn), 0.1, motor_copy=pole * sgn)
        for _ in range(15):
            zc.sleep(0.0)
            for _ in range(4):
                zc.step(cue_r + state(1.2), 0.1)
            zc.sleep(0.0)
            for _ in range(4):
                zc.step(cue_l + state(-1.2), 0.1)
            zc.sleep(0.0)
            for _ in range(4):
                zc.step(cue_l + state(-1.2), 0.1)
            zc.sleep(0.0)
            for _ in range(4):
                zc.step(cue_r + state(1.2), 0.1)
        zc.sleep(7200.0)

        finals = {}
        for tag, cue in (("R", cue_r), ("L", cue_l), ("none", None)):
            cur = deepcopy(zc)
            x = 0.0
            for step_i in range(25):
                z = state(x) + cue if (cue is not None and step_i < 5) else state(x)
                cur.step(z, 0.1, windings=("step",))
                u = cur.act(["step"])[0]
                x = float(np.clip(x + 0.15 * u, -2.0, 2.0))
            finals[tag] = x

        self.assertGreater(finals["R"], 0.15, f"Expected rightward motion on cue_R, got {finals}")
        self.assertLess(finals["L"], -0.15, f"Expected leftward motion on cue_L, got {finals}")
        self.assertGreater(finals["R"] - finals["L"], 0.60, f"Expected strong R-L separation, got {finals}")
        self.assertLess(abs(finals["none"]), 0.15, f"Expected quiet stay near 0 without cue, got {finals}")
