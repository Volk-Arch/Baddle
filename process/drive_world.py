"""Server-side drive WORLD — a faithful Python port of the browser simulator (api/static/sim_drive.js):
the same force-steering physics, the same closed Sochi-inspired circuit, the same POV render — so the
substrate's drive loop can run IN-PROCESS: world.step → render → feed_video_frame → motor command →
world. No browser, no HTTP, no JSON in the loop: the audit (2026-07-02) measured that the transport /
queueing wrapper stole ~390ms of every 503ms live frame while the perception math itself costs ~110ms —
in-process the loop runs at its honest rate. Two uses: the «серверный прогон» the UI watches (poll
/api/sim/drive/state), and HEADLESS fast-forward runs that accumulate LIVED experience (action_log
entries, crash tolls, laps) faster than real time — the forward-brake needs exactly that прожитый опыт.

KEEP IN SYNC with sim_drive.js (stepPhysics / render): the browser sim stays the human-driven twin
(arrow keys, drawn tracks) of this world. Same constants, same curvature sign (+ right, − left), same
crash-latch semantics (events live one physics substep — latch until the frame consumer reads them).
"""
from __future__ import annotations

import math

import numpy as np

TRACK_LEN = 52.0
# control points [lap-fraction, curvature] — the Sochi-inspired circuit (sim_drive.js NODES)
NODES = [
    (0.00, 0.00), (0.09, 0.00),          # start / finish straight
    (0.13, 0.85), (0.17, 0.30),          # T1 — right, lift off
    (0.22, -1.20), (0.31, -0.55),        # T2 — long left hairpin (heavy brake)
    (0.38, 0.00), (0.50, 0.00),          # back straight
    (0.54, 0.72), (0.60, -0.66),         # T3-T4 — right → left esses
    (0.66, 0.46), (0.72, 0.00),          # T5 kink → short straight
    (0.80, -0.95), (0.86, 0.58),         # T6 left, T7 right
    (0.93, 0.00), (1.00, 0.00),          # onto the start straight — closes the loop
]

# CITY block — sharp ~90° corners with straights between (Igor «повороты на 90 как в городе»). A
# sustained high curvature over a short segment reads as a right-angle turn; the substrate must brake
# HARD for these (a fast entry washes straight off). curv sign: + right, − left.
CITY_NODES = [
    (0.00, 0.0), (0.12, 0.0),
    (0.14, 1.5), (0.20, 1.5), (0.22, 0.0),      # sharp RIGHT
    (0.35, 0.0),
    (0.37, -1.5), (0.43, -1.5), (0.45, 0.0),    # sharp LEFT
    (0.58, 0.0),
    (0.60, 1.5), (0.66, 1.5), (0.68, 0.0),      # sharp RIGHT
    (0.82, 0.0),
    (0.84, -1.5), (0.90, -1.5), (0.92, 0.0),    # sharp LEFT
    (1.00, 0.0),
]

# palette (sim_drive.js hex → RGB)
_SKY_TOP = (36, 48, 80); _SKY_BOT = (115, 130, 160)
_GROUND = (49, 64, 44); _ASPHALT = (59, 62, 69)
_RUM_A = (205, 210, 216); _RUM_B = (178, 59, 59)
_YELLOW = (242, 207, 40)
_RED_LAMP = (238, 47, 47); _GREEN_LAMP = (51, 224, 71)
_STOP_LINE = (238, 240, 242)
_CAR_BODY = (32, 34, 44); _CAR_CABIN = (125, 31, 34)
_CAR_GLASS = (14, 16, 22); _CAR_LIGHTS = (255, 233, 166)
_CROSS_CAR = (46, 150, 168); _CROSS_ROOF = (28, 92, 104)     # crossing car — teal (distinct from oncoming red)
_PED_BODY = (232, 196, 120); _PED_HEAD = (208, 168, 132)     # pedestrian — warm sand (stands out on asphalt/grass)
_CRASH = (210, 40, 40)
_DEPTH_SCALE = 16.0    # nearness at the bumper row — the disparity-px family the real camera's
#                        block-matching also lands in, so depth consumers stay source-agnostic


class DriveWorld:
    """The world state + physics + POV render. Pure (numpy only) — no runtime imports, so it is
    equally a training harness and a probe fixture. All rates are dt-scaled exactly like the JS."""

    def __init__(self, w: int = 256, h: int = 144, track_curv: "list[float] | None" = None,
                 lights: "list[dict] | None" = None, seed: "int | None" = None, city: bool = False):
        self.w, self.h = int(w), int(h)
        self.rng = np.random.default_rng(seed)
        self.track_curv = [float(c) for c in track_curv] if track_curv else None   # user-drawn track (N samples)
        self.city = bool(city)                          # city = sharp 90° block corners (CITY_NODES)
        self._nodes = CITY_NODES if city else NODES
        self.user_lights = [{"frac": float(L["frac"]), "color": str(L.get("color", "red"))}
                            for L in (lights or [])] or None
        # — car state (sim_drive.js `st`) —
        self.s = 0.0            # distance travelled — drives optical flow + the curvature schedule
        self.speed = 0.55
        self.car_x = 0.0        # lateral offset [-1.4..1.4]; |x|>0.92 = off the road
        self.heading = 0.0
        self.wheel = 0.0        # force-driven wheel angle
        self.yaw_rate = 0.0     # carries mass/inertia
        self.crash = 0.0        # crash-flash timer (s)
        self.offroad = False
        self.lap = 0
        self.light_dist = 2.0; self.light_color = "green"; self.ran_red = False
        self.oncoming_dist = 3.0; self.hit_oncoming = False
        # — CITY hazards (perpendicular traffic + pedestrians): an approaching intersection where a car
        #   crosses / a person steps out; each takes a fixed TIME to clear, so arriving FAST = a hit and
        #   BRAKING lets it pass (learnable). Distances close with MY speed; *_age = time since it started.
        self.cross_dist = 2.6; self.cross_age = 0.0; self.cross_side = 1; self.hit_cross = False
        self.cross_present = bool(self.rng.random() < 0.6)
        self.ped_dist = 4.0; self.ped_age = 0.0; self.ped_side = -1; self.hit_ped = False
        self.ped_present = bool(self.rng.random() < 0.5)
        self._prev_light_f: "float | None" = None
        # — event latches (same semantics as sim_drive.js _latchHit: physics events live one ~16ms
        #   substep; latch kind-bits + impact speed until the frame consumer reads & clears) —
        self.hit_latch = 0          # bit 0 off-road · bit 1 ran-red · bit 2 oncoming
        self.hit_latch_speed = 0.0
        # — lap telemetry (mirrors the UI's) —
        self.lap_clock = 0.0; self.last_lap_time = 0.0; self.best_lap_time = 0.0
        self.lap_crashes = 0; self.lap_reds = 0
        self.last_lap_crashes = 0; self.last_lap_reds = 0
        self._prev_lap = 0
        self.depth: "np.ndarray | None" = None   # ground-truth nearness map — painted by every render()

    # ── track ────────────────────────────────────────────────────────────────
    def curvature_at(self, s: float) -> float:
        f = (s / TRACK_LEN) % 1.0
        if self.track_curv:
            n = len(self.track_curv)
            return self.track_curv[min(n - 1, max(0, int(f * n)))]
        nodes = self._nodes
        i = 0
        while i < len(nodes) - 1 and nodes[i + 1][0] <= f:
            i += 1
        a = nodes[i]; b = nodes[min(i + 1, len(nodes) - 1)]
        u = max(0.0, min(1.0, (f - a[0]) / ((b[0] - a[0]) or 1.0)))
        return a[1] + (b[1] - a[1]) * u

    # ── physics ──────────────────────────────────────────────────────────────
    def _latch_hit(self, kind: int) -> None:
        self.hit_latch |= (1 << kind)
        self.hit_latch_speed = max(self.hit_latch_speed, self.speed)

    def take_hits(self) -> "tuple[bool, float, int]":
        """Read & clear the crash latch — call once per CONSUMED frame (the runner's twin of the
        browser stream loop's latch read). offroad is a live continuous flag, latched hits one-shot.
        Returns (crashed, impact_speed, kinds) — kinds = bitmask 1 off-road · 2 ran-red · 4 oncoming:
        the WORLD's own physics semantics (what happened), not an appearance label."""
        kinds = int(self.hit_latch) | (1 if self.offroad else 0)
        crashed = bool(kinds)
        speed = max(self.hit_latch_speed, self.speed if crashed else 0.0)
        self.hit_latch = 0; self.hit_latch_speed = 0.0
        return crashed, (speed if crashed else 0.0), kinds

    def step(self, dt: float, steer: float = 0.0, throttle: float = 0.0, driven: bool = True) -> float:
        """Advance the world by `dt` seconds of SIM time in fixed ~16ms substeps (frame-rate honest,
        same as the JS step). steer = FORCE on the wheel [-1..1]; throttle [-1..1]. Returns curvature."""
        sub = max(1, math.ceil(dt / 0.018))
        curv = 0.0
        for _ in range(sub):
            curv = self._step_physics(dt / sub, float(steer), float(throttle), driven)
        # lap timing — accumulate sim dt; on rollover bank last/best + incident tallies
        self.lap_clock += dt
        if self.lap > self._prev_lap:
            self.last_lap_time = self.lap_clock
            self.best_lap_time = min(self.best_lap_time, self.lap_clock) if self.best_lap_time else self.lap_clock
            self.last_lap_crashes = self.lap_crashes; self.last_lap_reds = self.lap_reds
            self.lap_clock = 0.0; self.lap_crashes = 0; self.lap_reds = 0
        self._prev_lap = self.lap
        return curv

    def _step_physics(self, dt: float, force: float, throttle: float, driven: bool) -> float:
        curv = self.curvature_at(self.s)
        # FULL brake → FULL STOP (Igor: «ни разу не видел тормоза в 0»). The old +throttle*0.45 floored
        # target speed at 0.1 (0.55−0.45), so a full brake never stopped the car; *0.55 lets throttle=−1
        # reach 0 — «либо уходишь в бок, либо тормозишь в 0 если препятствие».
        target = max(0.0, 0.55 + throttle * 0.55) if driven else 0.30
        self.speed += (target - self.speed) * min(1.0, dt * 1.8)
        self.s += self.speed * dt * 2.6
        self.lap = int(self.s // TRACK_LEN)

        # steering by FORCE: force turns the wheel, a caster self-centres it; the wheel yaws the car
        # through its MASS (yaw-rate lags), self-aligning torque straightens the course at speed.
        self.wheel += force * 3.0 * dt - self.wheel * 3.3 * dt
        self.wheel = max(-1.0, min(1.0, self.wheel))
        grip = 0.55 + 0.45 * min(1.4, self.speed)
        self.yaw_rate += (self.wheel * 2.0 * grip - self.yaw_rate) * min(1.0, dt * 4.5)
        self.heading += self.yaw_rate * dt
        self.heading -= self.heading * 1.15 * self.speed * dt
        self.heading = max(-1.1, min(1.1, self.heading))
        self.car_x += (self.heading * 1.4 - curv * 0.6) * self.speed * dt
        self.car_x = max(-1.4, min(1.4, self.car_x))

        # off-road → crash flash + scrub back toward the tarmac
        self.offroad = abs(self.car_x) > 0.92
        if self.offroad and self.crash <= 0:
            self.crash = 0.45; self.lap_crashes += 1; self._latch_hit(0)
        if self.crash > 0:
            self.crash -= dt
            if self.offroad:
                self.car_x *= 0.9 ** (dt / 0.016)

        # traffic light — approaching object; crossing on RED = the learned-hazard toll
        self.ran_red = False
        if self.user_lights:
            f = (self.s / TRACK_LEN) % 1.0
            pf = f if self._prev_light_f is None else self._prev_light_f
            self._prev_light_f = f
            for L in self.user_lights:
                crossed = (pf < L["frac"] <= f) if pf <= f else (L["frac"] > pf or L["frac"] <= f)
                if crossed and L["color"] == "red":
                    self.ran_red = True; self.crash = max(self.crash, 0.45)
                    self.lap_reds += 1; self._latch_hit(1)
            nd, nc = 9.0, "green"
            for L in self.user_lights:
                d = (L["frac"] - f) % 1.0
                if d < nd:
                    nd, nc = d, L["color"]
            self.light_dist = nd * 8.0; self.light_color = nc
        else:
            self.light_dist -= self.speed * dt * 0.32
            if self.light_dist <= 0:
                if self.light_color == "red":
                    self.ran_red = True; self.crash = max(self.crash, 0.45)
                    self.lap_reds += 1; self._latch_hit(1)
                self.light_dist = 1.7 + float(self.rng.random()) * 1.4
                self.light_color = "red" if float(self.rng.random()) < 0.45 else "green"

        # oncoming car on the LEFT lane — crossing the centre into it as it arrives = collision
        self.hit_oncoming = False
        self.oncoming_dist -= (self.speed + 0.4) * dt * 0.3
        if self.oncoming_dist <= 0:
            if self.car_x < -0.35:
                self.hit_oncoming = True; self.crash = max(self.crash, 0.5)
                self.lap_crashes += 1; self._latch_hit(2)
            self.oncoming_dist = 2.5 + float(self.rng.random()) * 2.2

        # CROSSING car — at some intersections a car is pulling across my path; arriving FAST hits it,
        # BRAKING (speed below the cruise base) lets it clear. Present-or-not per intersection (visible in
        # the render when present), so the substrate learns «see a car crossing → brake». crash_kind 8.
        self.hit_cross = False
        self.cross_age += dt
        self.cross_dist -= self.speed * dt * 0.5
        if self.cross_dist <= 0:
            if self.cross_present and self.speed > 0.55:     # didn't slow → T-bone
                self.hit_cross = True; self.crash = max(self.crash, 0.5)
                self.lap_crashes += 1; self._latch_hit(3)
            self.cross_dist = 2.0 + float(self.rng.random()) * 2.5
            self.cross_present = float(self.rng.random()) < 0.6
            self.cross_side = 1 if float(self.rng.random()) < 0.5 else -1
            self.cross_age = 0.0

        # PEDESTRIAN stepping onto the road — same learnable shape (present-or-not, brake to avoid). Slightly
        # more forgiving speed gate (people are slower / you can squeeze past a bit later). crash_kind 16.
        self.hit_ped = False
        self.ped_age += dt
        self.ped_dist -= self.speed * dt * 0.45
        if self.ped_dist <= 0:
            if self.ped_present and self.speed > 0.5:
                self.hit_ped = True; self.crash = max(self.crash, 0.45)
                self.lap_crashes += 1; self._latch_hit(4)
            self.ped_dist = 3.0 + float(self.rng.random()) * 3.5
            self.ped_present = float(self.rng.random()) < 0.5
            self.ped_side = -1 if float(self.rng.random()) < 0.5 else 1
            self.ped_age = 0.0
        return curv

    # ── render ───────────────────────────────────────────────────────────────
    def render(self) -> np.ndarray:
        """POV frame (H,W,3 uint8) — the same geometry as the JS render: the road runs straight at the
        base and bends away ∝(1−t)²; markings stream with s (optical flow); the light and the oncoming
        car approach with perspective. Drawn per-ROW (the JS draws 24 depth bands — visually the same
        curve, and rows vectorise).

        Alongside the colour the world paints its own DEPTH (`self.depth`, H×W nearness: 0 = sky,
        _DEPTH_SCALE at the bumper). The probe (2026-07-02) showed block-matching a rendered stereo
        pair returns edge artefacts, not objects — flat synthetic fills give it nothing to match. But
        the world KNOWS its geometry, so it hands true depth over directly (a training sandbox may —
        CARLA ships a depth camera for the same reason); `_disparity` stays the REAL-camera path.
        The ground recedes row by row while an upright object (car, pedestrian) holds ONE closeness
        over its whole height — exactly the «mass standing above the ground plane» signature the
        path-block primitive reads."""
        W, H = self.w, self.h
        hor = int(round(H * 0.42))
        img = np.empty((H, W, 3), dtype=np.float64)
        # sky gradient + ground
        g = np.linspace(0.0, 1.0, hor)[:, None]
        img[:hor] = (1 - g[..., None]) * np.array(_SKY_TOP) + g[..., None] * np.array(_SKY_BOT)
        img[hor:] = _GROUND
        # depth — the flat ground plane: nearness grows with the row (t=0 horizon → far, t=1 → bumper)
        dep = np.zeros((H, W), dtype=np.float64)
        dep[hor:] = _DEPTH_SCALE * ((np.arange(hor, H) - hor) / max(1, H - hor))[:, None]

        curv = self.curvature_at(self.s)
        car_bx = W / 2 - self.car_x * W * 0.42
        bend = curv * W * 0.5
        cx = lambda t: car_bx + bend * (1 - t) * (1 - t)
        hw = lambda t: (W * 0.012) + (W * 0.46 - W * 0.012) * t
        van_x = cx(0.0)

        def row_fill(y, x0, x1, color, d=None):
            a, b = int(max(0, math.floor(x0))), int(min(W, math.ceil(x1)))
            if b > a:
                img[y, a:b] = color
                if d is not None:               # an upright object: constant closeness over its height
                    dep[y, a:b] = d

        for y in range(hor, H):
            t = (y - hor) / max(1, H - hor)
            c, half = cx(t), hw(t)
            row_fill(y, c - half, c + half, _ASPHALT)
            # rumble strips (alternating) on both verges — phase runs with s → forward optical flow
            rum = int(t * t * 9 + self.s * 1.5) % 2
            edge = _RUM_A if rum else _RUM_B
            lo = half * 0.12 + 1.5
            row_fill(y, c - half - lo, c - half, edge)
            row_fill(y, c + half, c + half + lo, edge)
            # centre — DOUBLE SOLID yellow
            cw = max(0.8, half * 0.045); gap = half * 0.06 + 1.0
            row_fill(y, c - gap - cw, c - gap, _YELLOW)
            row_fill(y, c + gap, c + gap + cw, _YELLOW)

        def disc(cx_, cy_, r, color, d=None):
            x0, x1 = int(max(0, cx_ - r - 1)), int(min(W, cx_ + r + 2))
            y0, y1 = int(max(0, cy_ - r - 1)), int(min(H, cy_ + r + 2))
            if x1 <= x0 or y1 <= y0:
                return
            yy, xx = np.mgrid[y0:y1, x0:x1]
            m = (xx - cx_) ** 2 + (yy - cy_) ** 2 <= r * r
            img[y0:y1, x0:x1][m] = color
            if d is not None:
                dep[y0:y1, x0:x1][m] = d

        # traffic light — approaching lamp + stop line once close
        if self.light_dist < 1.3:
            t = max(0.0, 1 - self.light_dist / 1.3)
            lamp_r = max(2.0, W * 0.01 + W * 0.055 * t * t)
            lx = van_x + (W * 0.5 - van_x) * t
            ly = hor * 0.3 + hor * 0.72 * t
            disc(lx, ly, lamp_r, _RED_LAMP if self.light_color == "red" else _GREEN_LAMP,
                 d=_DEPTH_SCALE * t)    # the lamp hangs above the corridor — depth pops it, no path-block
            if t > 0.55:
                lt = (t - 0.55) / 0.45
                y2 = int(hor + (H - hor) * lt)
                th = max(2, int(4 * lt))
                for yy2 in range(max(hor, y2 - th // 2), min(H, y2 + th - th // 2)):
                    row_fill(yy2, cx(lt) - hw(lt), cx(lt) + hw(lt), _STOP_LINE)

        # oncoming car — grows on the left lane (looming); body + dark-red cabin + windscreen + lights
        if self.oncoming_dist < 1.15:
            t = max(0.0, 1 - self.oncoming_dist / 1.15)
            od = _DEPTH_SCALE * t
            ox = cx(t) - hw(t) * 0.5
            oy = hor + (H - hor) * t
            ow = max(5.0, hw(t) * 0.5 * t + 3); oh = ow * 0.72
            top_w = ow * 0.66
            y0, y1 = int(max(0, oy - oh)), int(min(H, oy))
            for yy2 in range(y0, y1):                        # trapezoid: roof narrower than the sill
                u = (yy2 - (oy - oh)) / max(1e-6, oh)        # 0 roof → 1 sill
                wd = top_w + (ow - top_w) * u
                row_fill(yy2, ox - wd / 2, ox + wd / 2, _CAR_BODY, d=od)
            yc1 = int(min(H, oy - oh + oh * 0.34))
            for yy2 in range(y0, yc1):
                row_fill(yy2, ox - top_w / 2, ox + top_w / 2, _CAR_CABIN, d=od)
            yg0, yg1 = int(max(0, oy - oh * 0.62)), int(min(H, oy - oh * 0.34))
            for yy2 in range(yg0, yg1):
                row_fill(yy2, ox - top_w * 0.4, ox + top_w * 0.4, _CAR_GLASS, d=od)
            if t > 0.5:
                hr = max(1.0, ow * 0.1)
                disc(ox - ow * 0.28, oy - oh * 0.12, hr, _CAR_LIGHTS, d=od)
                disc(ox + ow * 0.28, oy - oh * 0.12, hr, _CAR_LIGHTS, d=od)

        # CROSSING car — a teal car pulling across my path at the intersection ahead (distinct from the
        # dark-red oncoming). Shown only when present; it drifts from its side toward my lane as I approach
        # (lateral ∝ remaining distance), reading as «a car cutting across in front». Brake or T-bone it.
        if self.cross_present and self.cross_dist < 1.3:
            t = max(0.0, 1 - self.cross_dist / 1.3)
            cd = _DEPTH_SCALE * t
            lane = self.cross_side * (0.15 + 0.5 * (self.cross_dist / 1.3))   # far→offset, near→toward centre
            ccx = cx(t) + lane * hw(t) * 1.3
            oy = hor + (H - hor) * t
            cw = max(7.0, hw(t) * 0.75 * t + 5); ch = cw * 0.5
            y0, y1 = int(max(0, oy - ch)), int(min(H, oy))
            for yy2 in range(y0, y1):
                row_fill(yy2, ccx - cw / 2, ccx + cw / 2, _CROSS_CAR, d=cd)
            yr0, yr1 = int(max(0, oy - ch)), int(min(H, oy - ch * 0.45))   # roof band (darker)
            for yy2 in range(yr0, yr1):
                row_fill(yy2, ccx - cw * 0.42, ccx + cw * 0.42, _CROSS_ROOF, d=cd)

        # PEDESTRIAN — a small upright figure (head + body) on the road, present-or-not, stepping toward my
        # lane as I near. Brake and they cross; barrel in and you hit them.
        if self.ped_present and self.ped_dist < 1.1:
            t = max(0.0, 1 - self.ped_dist / 1.1)
            pd = _DEPTH_SCALE * t
            lane = self.ped_side * (0.1 + 0.45 * (self.ped_dist / 1.1))
            pcx = cx(t) + lane * hw(t) * 1.2
            oy = hor + (H - hor) * t
            ph = max(6.0, hw(t) * 0.55 * t + 6); pw = max(2.0, ph * 0.32)
            y0, y1 = int(max(0, oy - ph)), int(min(H, oy))
            for yy2 in range(y0, y1):                             # body (a slim bar)
                row_fill(yy2, pcx - pw / 2, pcx + pw / 2, _PED_BODY, d=pd)
            disc(pcx, oy - ph, max(1.5, pw * 0.6), _PED_HEAD, d=pd)   # head

        # crash flash — colour only; the geometry (depth) is untouched by the flash
        if self.crash > 0:
            a = min(0.55, self.crash)
            img = img * (1 - a) + np.array(_CRASH, dtype=float) * a

        self.depth = dep
        return np.clip(img, 0, 255).astype(np.uint8)

    # ── telemetry for the /state endpoint ────────────────────────────────────
    def telemetry(self) -> dict:
        return {
            "lap": self.lap, "lapClock": round(self.lap_clock, 2),
            "lastLapTime": round(self.last_lap_time, 2), "bestLapTime": round(self.best_lap_time, 2),
            "lapCrashes": self.lap_crashes, "lapReds": self.lap_reds,
            "lastLapCrashes": self.last_lap_crashes, "lastLapReds": self.last_lap_reds,
            "speed": round(self.speed, 3), "wheel": round(self.wheel, 3),
            "carX": round(self.car_x, 3), "offroad": self.offroad,
            "frac": round((self.s / TRACK_LEN) % 1.0, 4),
            "lightDist": round(self.light_dist, 2), "lightColor": self.light_color,
        }
