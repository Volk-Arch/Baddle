"""Affordance field — «чувство степеней свободы» (Igor, 2026-07-03): the drivable world as a
continuous medium the substrate's wave relaxes through, instead of corridor/severity/evade FORMULAS.

One physical object answers four questions the old primitive answered with four algorithms:
  steer  = down-gradient of time-to-far-road at the car;
  brake  = the field's own race — solve for candidate speeds, target the fastest that still FLOWS
           («посчитать собственной волной, успеваем или нет» — the mover's bump sits where the mover
           WILL BE when MY front arrives there);
  stop   = no candidate flows (a wall kills the metric: ground that stops advancing between rows is
           a vertical surface — this also sees the full-width wall the row-median excess is blind to);
  side   = which lateral neighbour of the car lies on the cheaper route (evade falls out of the path).

Substrate-relative throughout: the ground plane is the scene's own row-median; the mass gate is the
excess field's own mean+2σ; the field domain is wherever depth actually sees floor (no horizon
constant — a real camera's horizon lands elsewhere); the wall floor is the median row-advance.
Composable impedance layers by design: geometry (standing mass) + dynamics (movers raced in time)
now; a LEARNED layer (сплошная, turn-only lanes — painted by tolls/learned vision) plugs in later.

Solver: fast-sweeping eikonal (4 directional Gauss-Seidel sweeps, upwind quadratic update) — pure
numpy, no dependency; exact enough at this grid and ~ms-fast (rows vectorised, sequential only along
the sweep axis).
"""
from __future__ import annotations

import numpy as np

BIG = 1e9
_GATE_K = 2.0          # own-distribution outlier gate (same shape the vision episodes use)


def ground_domain(depth):
    """The drivable field of view. Rows where the depth map actually sees FLOOR: row-median nearness
    above the map's own noise floor (sky rows sit at ~0 for GT and for far disparity alike).

    TWO-PASS ground plane: pass 1 (plain row median) finds the standing masses; pass 2 re-takes the
    median over GROUND cells only. A building filling half the view otherwise DRAGS the row median to
    its own constant depth, Δrow_med collapses, and the wall-metric reads «vertical surface across
    the whole road» — the debug caught the car SEALED off (tau_car=∞, reachable 0.89) nose-to-a-house
    forever. A true full-width wall leaves no ground cells — the fallback keeps it impassable.
    Returns (y0, lower, excess, gate, row_med_ground)."""
    d = np.asarray(depth, dtype=float)
    row_med = np.median(d, axis=1)
    floor_rows = np.where(row_med > 0.02 * float(d.max() + 1e-9))[0]
    y0 = int(floor_rows[0]) if floor_rows.size else int(0.5 * d.shape[0])
    lower = d[y0:, :]
    med1 = row_med[y0:]
    exc1 = np.clip(lower - med1[:, None], 0.0, None)
    gate1 = max(float(exc1.mean()) + _GATE_K * float(exc1.std()), 1e-6)
    ground = exc1 <= gate1
    n_g = ground.sum(axis=1)
    med = np.where(n_g >= lower.shape[1] // 4,
                   np.nanmedian(np.where(ground, lower, np.nan), axis=1),
                   med1)                                   # too little ground in the row → pass-1 (wall)
    excess = np.clip(lower - med[:, None], 0.0, None)
    gate = float(excess.mean()) + _GATE_K * float(excess.std())
    return y0, lower, excess, max(gate, 1e-6), med


def _sweep(phi, cv, ch):
    """One full fast-sweeping cycle: 4 orderings of the upwind Godunov update. Vectorised along the
    row; sequential along the sweep axis (a few cycles converge where Jacobi needs hundreds).

    Per cell solve ((t−a)⁺/cv)² + ((t−b)⁺/ch)² = 1 with a = best VERTICAL neighbour (axis cost cv),
    b = best HORIZONTAL neighbour (axis cost ch):
      one-sided t₁ = min(a+cv, b+ch); two-sided valid when disc = cv²+ch²−(a−b)² > 0 and t₂ ≥ max(a,b)."""
    fh, fw = phi.shape
    for down in (False, True):
        rows = range(fh) if down else range(fh - 1, -1, -1)
        for _lr in (False, True):
            for y in rows:
                a = np.minimum(phi[y - 1, :] if y > 0 else BIG,
                               phi[y + 1, :] if y < fh - 1 else BIG)
                row = phi[y, :]
                b = np.minimum(np.concatenate(([BIG], row[:-1])),
                               np.concatenate((row[1:], [BIG])))
                cvr, chn = cv[y, :], ch[y, :]
                t1 = np.minimum(a + cvr, b + chn)
                s = cvr ** 2 + chn ** 2
                disc = s - (a - b) ** 2
                ok = disc > 0
                t2 = np.where(ok,
                              (a * chn ** 2 + b * cvr ** 2 + cvr * chn * np.sqrt(np.where(ok, disc, 0.0))) / s,
                              BIG)
                t2 = np.where(t2 >= np.maximum(a, b), t2, BIG)
                phi[y, :] = np.minimum(row, np.minimum(t1, t2))
    return phi


def solve_field(cost_v, cost_h, goal_mask, cycles=2):
    """Arrival-time field from the goal band through an anisotropic cost medium."""
    phi = np.full(cost_v.shape, BIG)
    phi[goal_mask] = 0.0
    for _ in range(cycles):
        prev = np.minimum(phi, 1e6)
        phi = _sweep(phi, cost_v, cost_h)
        phi[goal_mask] = 0.0
        if np.allclose(np.minimum(phi, 1e6), prev, atol=1e-3):
            break
    return phi


class AffordanceField:
    """The held field + its car-side readouts. Build on the thick tick (the race already carries
    time, so the held field stays honest between ticks); read on every thin tick."""

    def __init__(self):
        self.phi = None            # arrival time to the far road (s), field coords
        self.y0 = 0                # field's first row in retina coords
        self.tau_car = None        # time-to-far at the car, chosen candidate
        self.tau_free = None       # same on an EMPTY medium (the scene's own pace baseline)
        self.flow = 1.0            # tau_free/tau_car ∈ (0..1] — 1 = flows freely, →0 = blocked
        self.v_open = 1.0          # fastest candidate fraction that still flows (the brake law)
        self.shed = 0.0            # 1 − chosen candidate: how much of MY pace the medium says to shed
        self.side = 0.0            # lateral gradient at the car ∈ [-1..1] (+ = cheaper to the right)
        self.pressure = 0.0        # how much the medium resists vs its own free pace (0 = масло)
        self.movers = []           # [(cy,cx,rad,vy,vx)] field coords — the viewer draws their futures

    # ── build ────────────────────────────────────────────────────────────────
    def build(self, depth, movers=(), speed_frac=1.0, candidates=(1.0, 0.55, 0.2)):
        """depth: retina-size nearness map. movers: [(cy_field, cx, radius, vy, vx)] px/s in field
        coords. speed_frac: my current speed sense ∈ (0..1] of design pace — candidates are FRACTIONS
        OF IT (keep / ease / brake), and it prices lateral steps (перегрузка: на скорости вбок не
        прыгнешь). v_open = the fastest candidate (absolute fraction) whose field still FLOWS."""
        y0, lower, excess, gate, med = ground_domain(depth)
        self.y0 = y0
        self.movers = list(movers)
        fh, fw = lower.shape
        if fh < 6:
            self.phi = None
            return self
        # metric of the medium: lateral world-length ∝ 1/nearness; vertical = the ground's own
        # advance between rows (Δrow_med → 0 = vertical surface = the wall the excess can't see)
        lat = 1.0 / (med + 0.5)
        dmed = np.diff(med, append=med[-1] + 1e-3)
        dfloor = np.clip(dmed / (np.median(np.abs(dmed)) + 1e-9), 0.05, None)
        ver = lat / dfloor
        Zg = (excess / gate) ** 2                            # standing mass (geometry layer)
        goal = np.zeros((fh, fw), bool)
        goal[0:3, :] = excess[0:3, :] < gate
        if not goal.any():
            goal[0:3, :] = True
        cy, cx = fh - 2, fw // 2
        V0 = 60.0                                            # field-lengths/s at design pace
        # flow reference — the IDEAL flat floor of this scene's lateral geometry, straight up from
        # the car (an analytic sum, no solve): what «по маслу» would cost. The walled metric must
        # NOT define its own baseline (v1 probe lesson — the wall was in the reference too).
        self.tau_free = float(lat[:cy].sum() / V0)

        def medium(zdyn, v_frac):
            v = max(v_frac, 1e-2) * V0
            cv = (ver / v)[:, None] * (1.0 + Zg + zdyn)
            chh = (lat / v)[:, None] * (1.0 + Zg + zdyn) * (1.0 + 2.2 * speed_frac * v_frac)
            return cv, chh

        # pass 1 once at full pace: an empty-medium tau scales EXACTLY as 1/v (cost ∝ 1/v), so every
        # candidate reuses it as tau1/vf — one solve instead of one per candidate
        cv1, ch1 = medium(0.0, 1.0)
        tau1_full = solve_field(cv1, ch1, goal)
        tau1_capped = np.where(tau1_full >= BIG / 2, 30.0, tau1_full)
        yy, xx = (np.mgrid[0:fh, 0:fw] if movers else (None, None))

        def race(v_frac):
            if not movers:
                return tau1_full / max(v_frac, 1e-2)
            t = tau1_capped / max(v_frac, 1e-2)
            zdyn = np.zeros((fh, fw))
            for (cy_m, cx_m, rad, vy, vx) in movers:         # the mover at MY arrival time; its
                dy = yy - (cy_m + vy * t)                    # future spreads with time — a cone of
                dx = xx - (cx_m + vx * t)                    # uncertainty scaled by ITS OWN speed,
                spd_m = min(float(np.hypot(vy, vx)), 24.0)   # MASS-CONSERVING: the probability of the
                rad0 = max(rad, 2.0)                         # mover spreads over the cone, so its
                r_eff = rad0 + 0.5 * spd_m * t               # density FALLS — far fog is fog, not a
                amp = 12.0 * (rad0 / r_eff) ** 2             # wall (the blanket deadlocked the car at
                zdyn += amp * np.exp(-(dy ** 2 + dx ** 2) / (2 * r_eff ** 2))   # near-zero own speed)
            cv, chh = medium(zdyn, v_frac)
            return solve_field(cv, chh, goal)

        # candidates: keep / ease / brake at fractions of MY CURRENT pace, fastest first
        self.v_open = 0.0
        self.shed = 1.0                                      # nothing flows → shed everything (stop)
        best = None
        for cf in sorted(candidates, reverse=True):
            vf = max(1e-2, cf * speed_frac)
            phi = race(vf)
            tau = float(phi[cy, cx])
            flow = self.tau_free / max(tau * vf, 1e-9)       # vf scales pace: compare like-for-like
            if best is None:
                best = (phi, tau, flow, vf)                  # keep the fastest for readouts
            if flow > 0.55 and tau < BIG / 2:                # flows ≈ freely at this speed
                self.v_open = vf
                self.shed = float(np.clip(1.0 - cf, 0.0, 1.0))
                best = (phi, tau, flow, vf)
                break
        phi, tau, flow, vf = best
        self.phi = phi
        self.tau_car = tau
        self.flow = float(np.clip(flow, 0.0, 1.0))
        self.pressure = float(np.clip(1.0 - self.flow, 0.0, 1.0))
        l = float(phi[cy, max(0, cx - 3)]); r = float(phi[cy, min(fw - 1, cx + 3)])
        t0 = float(phi[cy, cx])
        self.side = float(np.clip(((l - t0) - (r - t0)) / (abs(l - t0) + abs(r - t0) + 1e-9), -1, 1))
        return self

    # ── readouts ─────────────────────────────────────────────────────────────
    def trajectory(self, max_steps=220):
        """Down-gradient polyline from the car — «траектория сейчас» for the viewer overlay.
        Returns [(y_retina, x)] or []."""
        if self.phi is None:
            return []
        fh, fw = self.phi.shape
        y, x = fh - 2, fw // 2
        path = [(y + self.y0, x)]
        for _ in range(max_steps):
            best, by, bx = self.phi[y, x], y, x
            for dy, dx in ((-1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < fh and 0 <= nx < fw and self.phi[ny, nx] < best:
                    best, by, bx = self.phi[ny, nx], ny, nx
            if (by, bx) == (y, x) or best <= 0.0:
                break
            y, x = by, bx
            path.append((y + self.y0, x))
        return path
