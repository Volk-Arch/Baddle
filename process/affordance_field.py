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
    ok = row_med > 0.02 * float(d.max() + 1e-9)
    # the GROUND is the contiguous floor band that touches the BUMPER (bottom row) — an overhead
    # structure wide enough to own a row's median (a signal arm across half the frame) must not
    # drag the domain up into the sky (it did: y0=15, 47 sky rows of metric-wall, tau x100)
    not_ok = np.where(~ok)[0]
    y0 = int(not_ok[-1] + 1) if not_ok.size else 0
    if y0 >= d.shape[0] - 5:
        y0 = int(0.5 * d.shape[0])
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
    """One full fast-sweeping cycle: down and up passes, sequential along the sweep axis (Gauss-
    Seidel vertically), with EXACT in-row lateral propagation as one vector op — the prefix-min
    trick: candidate(x) = min over x' of v(x') + pathcost(x'..x) computes L→R as
    minimum.accumulate(v − p) + p and R→L as reversed-accumulate(v + p) − p, where p = cumsum of
    horizontal step costs. (The earlier shifted-neighbour update was Jacobi laterally — ~1px per
    cycle: a 12px jog around an overhead mass needed 6+ cycles and read as a WALL at cycles=2.)
    The metric is Manhattan-anisotropic (no diagonal quadratic) — a uniform mild overestimate that
    cancels in the flow ratio."""
    fh, fw = phi.shape
    for down in (False, True):
        rows = range(fh) if down else range(fh - 1, -1, -1)
        for y in rows:
            a = np.minimum(phi[y - 1, :] if y > 0 else BIG,
                           phi[y + 1, :] if y < fh - 1 else BIG)
            v = np.minimum(phi[y, :], a + cv[y, :])
            c = ch[y, :]
            p = np.concatenate(([0.0], np.cumsum(0.5 * (c[:-1] + c[1:]))))
            l2r = np.minimum.accumulate(v - p) + p
            r2l = np.minimum.accumulate((v + p)[::-1])[::-1] - p
            phi[y, :] = np.minimum(v, np.minimum(l2r, r2l))
    return phi


def solve_field(cost_v, cost_h, goal_mask, cycles=2, goal_phi=None):
    """Arrival-time field from the goal band through an anisotropic cost medium. goal_phi (fh,fw)
    seeds the goal cells with a NON-uniform start — how the known-but-unseen road continuation
    (навигатор/знаки) leans the far goal toward the turn side."""
    phi = np.full(cost_v.shape, BIG)
    seed = 0.0 if goal_phi is None else goal_phi[goal_mask]
    phi[goal_mask] = seed
    for _ in range(cycles):
        prev = np.minimum(phi, 1e6)
        phi = _sweep(phi, cost_v, cost_h)
        phi[goal_mask] = np.minimum(phi[goal_mask], BIG)
        phi[goal_mask] = seed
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
        self.squeeze = 0.0         # peripersonal margin: near mass BESIDE the car (0 = просторно)
        self.shy = 0.0             # the direction AWAY from the heavier side ∈ [-1..1] (+ = right)
        self.movers = []           # [(cy,cx,rad,vy,vx)] field coords — the viewer draws their futures

    # ── build ────────────────────────────────────────────────────────────────
    def build(self, depth, movers=(), speed_frac=1.0, candidates=(1.0, 0.55, 0.2), semantic=None,
              nav=0.0):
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
        # LATERAL CLEARANCE — «стена, рядом с которой иду, буквально давит» (Igor): the near-field
        # standing MASS beside the car, weighted by lateral closeness — «интеграл давления слева
        # минус справа». A side wall never deforms the route (side/shed stay 0 — probe E's
        # no-phantom is the same coin), but a body keeps a margin: `shy` = the direction away,
        # `squeeze` = bounded magnitude (m/(1+m); the gate already scales excess — no constants).
        # Consumers: a small innate steer bias (люди отжимаются от стены на ладонь) and the
        # pressure→NE felt (вход в тесноту колет, длящаяся привыкает). Geometry only — semantic
        # verges are painted BELOW and must not press (газон не давит).
        # Weight = the mass's OWN nearness (an image-column gaussian was the fixed-corridor trap
        # again: a wall alongside lives at the FRAME EDGE in perspective, not near the car column).
        nh = max(2, fh // 2)
        _dmx = float(lower.max()) + 1e-9
        press = Zg[fh - nh:, :] * (lower[fh - nh:, :] / _dmx)
        pl = float(press[:, : fw // 2].mean())
        pr_ = float(press[:, fw // 2:].mean())
        m_sq = 0.5 * (pl + pr_)
        self.squeeze = float(m_sq / (1.0 + m_sq))
        self.shy = float(-(pr_ - pl) / (pl + pr_ + 1e-9)) * min(1.0, m_sq)
        # SEMANTIC layer (composable, Igor 2026-07-03): in the sandbox the WORLD paints it (teacher,
        # the GT-depth pattern — learned-vision earns the same layer on real input later). The gains
        # are the teacher's, not the substrate's: 0=прочее → the verge is passable but PRICIER (road
        # preference — the pace lever); 2=стоп-линия под КРАСНЫМ → a wall while red («красный —
        # сильное поле»); 3=человек → a strong field regardless of size (пешехода не объезжают
        # впритирку, потому что человек).
        if semantic is not None:
            sm = np.asarray(semantic)[y0:, :]
            if sm.shape == Zg.shape:
                Zg = Zg + np.where(sm == 0, 1.2, 0.0) \
                        + np.where(sm == 2, 300.0, 0.0)      # красный = стена, не лежачий полицейский
                ped = (sm == 3)
                if ped.any():
                    # a PERSON is strong AND WIDE — personal space: the narrow figure itself is
                    # trivially cheap to skim past; the bubble makes the berth generous and, in-lane,
                    # spans enough road that waiting beats squeezing (Igor: «сильное поле, тк человек»)
                    from scipy.ndimage import gaussian_filter as _gf
                    bubble = _gf(ped.astype(float), 6.0)
                    Zg = Zg + 20.0 * ped + 60.0 * bubble
        goal = np.zeros((fh, fw), bool)
        goal[0:3, :] = excess[0:3, :] < gate
        if not goal.any():
            goal[0:3, :] = True
        cy, cx = fh - 2, fw // 2
        V0 = 60.0                                            # field-lengths/s at design pace
        # НАВИГАТОР/знаки: the road continues where the eye can't see («поворот направо, которого ещё
        # не видно») — the goal band leans toward the known continuation, so the trajectory
        # PRE-POSITIONS (перестроиться заранее). Teacher-grade input a real car has. The lean is a
        # non-uniform goal seed, scaled by the scene's own free pace — a bias, never a wall.
        self._goal_phi = None
        if abs(float(nav)) > 1e-3:
            xs = np.arange(fw, dtype=float) / max(fw - 1, 1)
            lean = xs if float(nav) > 0 else (1.0 - xs)      # turn side starts cheaper
            colv = (1.0 - lean) * min(1.0, abs(float(nav))) * 0.35 * (lat[:cy].sum() / V0)
            self._goal_phi = np.tile(colv, (fh, 1))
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
        tau1_full = solve_field(cv1, ch1, goal, goal_phi=self._goal_phi)
        tau1_capped = np.where(tau1_full >= BIG / 2, 30.0, tau1_full)
        yy, xx = (np.mgrid[0:fh, 0:fw] if movers else (None, None))
        sem_ped = None
        if semantic is not None:
            _sm2 = np.asarray(semantic)[y0:, :]
            if _sm2.shape == (fh, fw):
                sem_ped = (_sm2 == 3)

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
                amp0 = 12.0                                  # density FALLS — far fog is fog, not a
                if sem_ped is not None and sem_ped[int(np.clip(cy_m, 0, fh - 1)),
                                                   int(np.clip(cx_m, 0, fw - 1))]:
                    rad0 += 6.0; amp0 = 40.0                 # a WALKING person: the personal-space
                #                                              bubble RIDES the race into the future
                r_eff = rad0 + 0.5 * spd_m * t               # wall (the blanket deadlocked the car at
                amp = amp0 * (rad0 / r_eff) ** 2             # near-zero own speed)
                zdyn += amp * np.exp(-(dy ** 2 + dx ** 2) / (2 * r_eff ** 2))
            cv, chh = medium(zdyn, v_frac)
            return solve_field(cv, chh, goal, goal_phi=self._goal_phi)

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
    def bev_escape(self, depth, semantic=None, nav=0.0):
        """BEV clinch-breaker (3D item (а), first slice): a top-down grid where the shadow BEHIND a
        mass is UNKNOWN — fog at a cost, not a wall (the image-space field can't represent «за
        зданием», so a nose-to-a-house clinch looks sealed and the escape goes myopic). Built ON
        DEMAND at clinches only. Returns (esc_dir ∈ [−1..1], flow ∈ [0..1]) — the way around per
        the BEV field's own trajectory, and how freely it flows there."""
        NZ, NX = 28, 48
        y0, lower, excess, gate, med = ground_domain(depth)
        fh, fw = lower.shape
        if fh < 6:
            return 0.0, 1.0
        t_px = np.clip(lower / (float(depth.max()) + 1e-9), 1e-3, 1.0)
        t_row = np.clip((med / (float(depth.max()) + 1e-9)), 1e-3, 1.0)[:, None] * np.ones((fh, fw))
        hw_px = np.maximum(6.0, fw * (0.012 + 0.448 * t_row))
        xs = (np.arange(fw)[None, :] - fw / 2.0) / hw_px                     # road half-widths
        mass = excess > gate
        t_use = np.where(mass, t_px, t_row)                                  # mass at ITS nearness
        z = np.minimum(8.999, 1.0 / t_use - 1.0)
        iz = np.clip((z / 9.0 * NZ).astype(int), 0, NZ - 1)
        ix = np.clip(((xs + 3.2) / 6.4 * NX).astype(int), 0, NX - 1)
        state = np.zeros((NZ, NX), dtype=np.uint8)                           # 0 unknown · 1 free · 2 occ
        verge = np.zeros((NZ, NX), dtype=bool)
        state[iz[~mass], ix[~mass]] = 1
        # single-bin z-gaps between free cells close (projection striping, not real unknown)
        gapped = (state[1:-1, :] == 0) & (state[:-2, :] == 1) & (state[2:, :] == 1)
        state[1:-1, :][gapped] = 1
        state[iz[mass], ix[mass]] = 2                                        # occupied overrides
        for cx_ in range(NX):                                                # shadow: fog behind mass
            occ = np.where(state[:, cx_] == 2)[0]
            if occ.size:
                col = state[occ.min() + 1:, cx_]
                col[col == 1] = 0
        if semantic is not None:
            sm = np.asarray(semantic)[y0:, :]
            if sm.shape == (fh, fw):
                red = (sm == 2) & ~mass
                if red.any():                                                # красная стена и в BEV
                    state[iz[red], ix[red]] = 2
                grass = (sm == 0) & ~mass                                    # дорожный слой и в BEV —
                verge[iz[grass], ix[grass]] = True                           # иначе побег ведёт по газону
                road = (sm == 1) & ~mass                                     # (смоук: offroad 18→54)
                verge[iz[road], ix[road]] = False
        cost = np.where(state == 1, np.where(verge, 2.2, 1.0),
                        np.where(state == 2, 300.0, 2.5))                    # fog passable, not wall
        goal = np.zeros((NZ, NX), dtype=bool)
        goal[-3:, :] = state[-3:, :] != 2
        gp = None
        if abs(float(nav)) > 1e-3:                                           # nav lean, BEV's own scale
            xg = np.arange(NX, dtype=float) / (NX - 1)
            lean = xg if float(nav) > 0 else 1.0 - xg
            gp = np.tile((1.0 - lean) * min(1.0, abs(float(nav))) * 0.35 * NZ, (NZ, 1))
        phi = solve_field(cost, cost, goal, cycles=3, goal_phi=gp)
        cz, cx0 = 1, NX // 2
        tau = float(phi[cz, cx0])
        if tau >= BIG / 2:
            return 0.0, 0.0
        y, x = cz, cx0
        for _ in range(30):                                                  # follow the flow out
            best, by, bx = phi[y, x], y, x
            for dy, dx in ((1, 0), (0, -1), (0, 1), (1, -1), (1, 1)):
                ny, nx2 = y + dy, x + dx
                if 0 <= ny < NZ and 0 <= nx2 < NX and phi[ny, nx2] < best:
                    best, by, bx = phi[ny, nx2], ny, nx2
            if (by, bx) == (y, x):
                break
            y, x = by, bx
        esc = float(np.clip((x - cx0) / 6.0, -1.0, 1.0))
        flow = float(np.clip(NZ / max(tau, 1e-9), 0.0, 1.0))
        return esc, flow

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
