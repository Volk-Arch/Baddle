"""Server-side drive WORLD — a faithful Python port of the browser simulator (api/static/sim_drive.js):
the same force-steering physics, the same closed Sochi-inspired circuit, the same POV render — so the
substrate's drive loop can run IN-PROCESS: world.step → render → feed_video_frame → motor command →
world. No browser, no HTTP, no JSON in the loop: the audit (2026-07-02) measured that the transport /
queueing wrapper stole ~390ms of every 503ms live frame while the perception math itself costs ~110ms —
in-process the loop runs at its honest rate. Two uses: the «серверный прогон» the UI watches (poll
/api/sim/drive/state), and HEADLESS fast-forward runs that accumulate LIVED experience (action_log
entries, crash tolls, laps) faster than real time — the forward-brake needs exactly that прожитый опыт.

KEEP THE PHYSICS IN SYNC with sim_drive.js (stepPhysics): the browser twin still drives the track
editor's curvature maths + the mini-map. Same constants, same curvature sign (+ right, − left), same
crash-latch semantics. The RENDER has deliberately diverged: texture/props/hi-res live HERE (the JS
POV render is vestigial — the server is always the driver and the viewer streams its frames).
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
_TRUNK = (66, 50, 38); _CROWN = (40, 78, 44)                 # roadside trees (nature circuit)
_FACADE = (56, 60, 72); _WINDOW = (228, 200, 130); _ROOF = (38, 40, 50)   # city buildings
_WALL = (96, 100, 108)                                       # a solid barrier across the road (concrete)
_POLE = (56, 58, 64); _HOUSING = (24, 26, 32)                # traffic-light gantry + signal head
_RED_DIM = (86, 34, 34); _GREEN_DIM = (30, 70, 38)           # the inactive lamp, visibly off
_DEPTH_SCALE = 16.0    # nearness at the bumper row — the disparity-px family the real camera's
#                        block-matching also lands in, so depth consumers stay source-agnostic
_VIEW_FRAC = 0.15      # visible range as a lap fraction — THE world's one nearness law. Hazards used
#                        to carry their own scales (oncoming /1.15, crosser /1.3, ped /1.1, light
#                        /1.3): each POPPED into existence a second before contact and its depth
#                        disagreed with the ground/prop law by up to ~12× at the same world distance —
#                        an impossible world no top-down field can represent (BEV probe 2026-07-04
#                        caught it). One law: t = 1 − dist/(­_VIEW_FRAC·TRACK_LEN) for EVERYTHING.
_TEX_TILE = 192        # procedural noise tile (seeded once) — sampled with WORLD-anchored coords, so
#                        surface grain streams with motion (real optical flow) and shifts with eye
#                        parallax (real stereo cues: this is what block-matching matches)
_WALL_STOP = 0.45      # world-u gap at which the nose meets a barrier — the car can't drive through
_REVERSE_PACE = 0.35   # backing-up pace (world speed units, negative) — slow, the way a car reverses


class DriveWorld:
    """The world state + physics + POV render. Pure (numpy only) — no runtime imports, so it is
    equally a training harness and a probe fixture. All rates are dt-scaled exactly like the JS."""

    def __init__(self, w: int = 256, h: int = 144, track_curv: "list[float] | None" = None,
                 lights: "list[dict] | None" = None, seed: "int | None" = None, city: bool = False,
                 render_scale: int = 2, wall_at: "float | None" = None):
        self.w, self.h = int(w), int(h)
        # The SUBSTRATE's retina stays w×h (the vision budget is calibrated for it); the world RENDERS
        # at render_scale× — the crisp frame feeds the viewer stream and the right-eye matching, the
        # substrate gets an area-mean downsample (a real camera's optics blur the same way).
        self.render_scale = max(1, int(render_scale))
        self.rng = np.random.default_rng(seed)
        # world-anchored surface grain (asphalt/grass/sky) — seeded ONCE so runs stay deterministic
        self._tex = self.rng.random((_TEX_TILE, _TEX_TILE)) - 0.5
        # roadside props pinned to TRACK positions (they approach with travel like every world object):
        # (lap_fraction, side, size 0.55..1.0) — trees on the nature circuit, buildings in the city
        self._props = [((k + float(self.rng.random()) * 0.6) / 22.0,
                        -1 if (k % 2) else 1,
                        0.55 + 0.45 * float(self.rng.random())) for k in range(22)]
        self.track_curv = [float(c) for c in track_curv] if track_curv else None   # user-drawn track (N samples)
        self.city = bool(city)                          # city = sharp 90° block corners (CITY_NODES)
        self._nodes = CITY_NODES if city else NODES
        # lights=None → the default timed light; lights=[] → NO lights at all (чистый темп /
        # ступень школы); lights=[...] → user-drawn track lights
        self.user_lights = ([{"frac": float(L["frac"]), "color": str(L.get("color", "red"))}
                             for L in lights] if lights is not None else None)
        # — car state (sim_drive.js `st`) —
        self.s = 0.0            # distance travelled — drives optical flow + the curvature schedule
        self.speed = 0.55
        self.car_x = 0.0        # lateral offset [-1.4..1.4]; |x|>0.92 = off the road
        self.heading = 0.0
        self.wheel = 0.0        # force-driven wheel angle
        self.yaw_rate = 0.0     # carries mass/inertia
        self.g_lat = 0.0        # vestibular: lateral specific force (yaw_rate·speed = centripetal)
        self.g_lon = 0.0        # vestibular: longitudinal specific force (Δspeed/dt)
        self.crash = 0.0        # crash-flash timer (s)
        self.offroad = False
        self.lap = 0
        self.light_dist = 4.0; self.light_color = "green"; self.ran_red = False
        self._light_phase_t = 0.0   # colour lives on a TIMER (a real light cycles on its own —
        #                             the old distance-gated flip meant standing at red froze the
        #                             red forever once the field honestly stopped 3.5u out)
        self._light_phase_dur = 8.0
        self.oncoming_dist = 3.0; self.hit_oncoming = False
        # WALL — a solid barrier ACROSS the road at a track position (world-u): a STRUCTURAL dead-end
        # (geometry, a standing mass), unlike the red light's SEMANTIC stop (geometry open, just wait).
        # Off by default; wall_at (lap-fraction) plants one for the reverse scenario — the car meets it,
        # forward has no path, and getting out needs to back off. Doesn't respawn (a fixture, not a lap event).
        self.wall_s = float(wall_at) * TRACK_LEN if wall_at is not None else None
        self.wall_dist = 99.0; self.hit_wall = False
        # — CITY hazards (perpendicular traffic + pedestrians): an approaching intersection where a car
        #   crosses / a person steps out; each takes a fixed TIME to clear, so arriving FAST = a hit and
        #   BRAKING lets it pass (learnable). Distances close with MY speed; *_age = time since it started.
        self.cross_dist = 2.6; self.cross_age = 0.0; self.cross_side = 1; self.hit_cross = False
        self.cross_present = bool(self.rng.random() < 0.6) and self.city
        self.ped_dist = 4.0; self.ped_age = 0.0; self.ped_side = -1; self.hit_ped = False
        self.ped_present = bool(self.rng.random() < 0.5) and self.city
        # (the flags are CITY hazards by design — the comment above always said so — but the coin
        # flips were never gated: a pedestrian stepped onto the country highway every ~9u. The old
        # pop-in visibility hid them; the honest world surfaced it. The rng draws stay
        # unconditional so a seed's stream is identical across track kinds.)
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
        self.depth: "np.ndarray | None" = None      # ground-truth nearness map — painted by every render()
        self.frame_hi: "np.ndarray | None" = None   # the crisp render_scale× frame — viewer stream + eyes
        self.semantic: "np.ndarray | None" = None   # teacher channel (CARLA-pattern): 0 прочее · 1 асфальт ·
        #                                             2 стоп-линия при КРАСНОМ · 3 пешеход — красится рендером
        self.depth_back: "np.ndarray | None" = None      # REAR view channels (render(back=True)) — the reverse
        self.semantic_back: "np.ndarray | None" = None   # manoeuvre's «eye turned around»; forward stays intact
        self.frame_hi_back: "np.ndarray | None" = None

    def depth_law(self) -> tuple:
        """The GT depth channel's sensor contract for the field's projection — teacher-grade, like
        depth itself (a real rig knows the same from rectification + odometry): (kind, scale,
        v_design, road_hw_profile). Nearness is LINEAR in distance over the visible range (arcade
        render law); design pace = full-throttle world rate (target speed × the s-gain); the road
        half-width profile mirrors render()'s own hw lambda — the world DECLARES its lateral
        ruler, the field must not hard-know renderer internals."""
        return ("linear", _VIEW_FRAC * TRACK_LEN, (0.55 + 0.55) * 2.6,
                (0.012, 0.46 - 0.012, 0.35))    # + body half-width in road-hw units — the sandbox
        #                                         car honestly fills ~0.7 of its lane

    # ── track ────────────────────────────────────────────────────────────────
    def nav_hint(self, lookahead_u: float = 4.0) -> float:
        """Навигатор/знаки — the road's continuation BEYOND what the eye sees (the render bends the
        road by the CURRENT curvature only, so an upcoming 90° corner is literally invisible until
        entered). A real car has this input (signs, «через 100 метров направо») — teacher-grade like
        depth/semantic. Returns the curvature ~lookahead units ahead."""
        return float(self.curvature_at(self.s + float(lookahead_u)))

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
        Returns (crashed, impact_speed, kinds) — kinds = bitmask (bit = `_latch_hit` arg): 1 off-road ·
        2 ran-red · 4 oncoming · 8 crossing car · 16 pedestrian · 32 wall-contact: the WORLD's own
        physics semantics (what happened), not an appearance label."""
        kinds = int(self.hit_latch) | (1 if self.offroad else 0)
        crashed = bool(kinds)
        speed = max(self.hit_latch_speed, self.speed if crashed else 0.0)
        self.hit_latch = 0; self.hit_latch_speed = 0.0
        return crashed, (speed if crashed else 0.0), kinds

    def step(self, dt: float, steer: float = 0.0, throttle: float = 0.0, driven: bool = True,
             reverse: bool = False) -> float:
        """Advance the world by `dt` seconds of SIM time in fixed ~16ms substeps (frame-rate honest,
        same as the JS step). steer = FORCE on the wheel [-1..1]; throttle [-1..1]. reverse=True → back
        up (a signed pace, the manoeuvre out of a dead-end). Returns curvature."""
        sub = max(1, math.ceil(dt / 0.018))
        curv = 0.0
        v0 = self.speed                                    # longitudinal specific force = Δspeed over this step
        for _ in range(sub):
            curv = self._step_physics(dt / sub, float(steer), float(throttle), driven, reverse)
        # VESTIBULAR specific force — the body feels ACCELERATION, not the road. Lateral =
        # centripetal (yaw_rate × speed): the felt sideways throw of a corner, driven by the
        # car's OWN rotation, not the road's curvature (curv sweeps car_x, never yaw_rate).
        # Longitudinal = Δspeed/dt: the shove of a hard brake / launch. The otoliths sense this
        # directly (a signed force per axis); the felt-sense reads their magnitude as bodily load.
        self.g_lat = self.yaw_rate * self.speed
        self.g_lon = (self.speed - v0) / max(dt, 1e-6)
        # lap timing — accumulate sim dt; on rollover bank last/best + incident tallies
        self.lap_clock += dt
        if self.lap > self._prev_lap:
            self.last_lap_time = self.lap_clock
            self.best_lap_time = min(self.best_lap_time, self.lap_clock) if self.best_lap_time else self.lap_clock
            self.last_lap_crashes = self.lap_crashes; self.last_lap_reds = self.lap_reds
            self.lap_clock = 0.0; self.lap_crashes = 0; self.lap_reds = 0
        self._prev_lap = self.lap
        return curv

    def _step_physics(self, dt: float, force: float, throttle: float, driven: bool,
                      reverse: bool = False) -> float:
        curv = self.curvature_at(self.s)
        # FULL brake → FULL STOP (Igor: «ни разу не видел тормоза в 0»). The old +throttle*0.45 floored
        # target speed at 0.1 (0.55−0.45), so a full brake never stopped the car; *0.55 lets throttle=−1
        # reach 0 — «либо уходишь в бок, либо тормозишь в 0 если препятствие».
        # REVERSE — backing out of a dead-end: a slow SIGNED pace (s walks back), the wheel still steers
        # (so the substrate can back where the rear field says is open). Not a formula for WHEN to
        # reverse — that's the substrate's call from block=geometry; this is only the actuator obeying.
        target = -_REVERSE_PACE if reverse else (max(0.0, 0.55 + throttle * 0.55) if driven else 0.30)
        self.speed += (target - self.speed) * min(1.0, dt * 1.8)
        self.s += self.speed * dt * 2.6
        # WALL — a solid barrier can't be driven THROUGH: moving into it pins the nose and kills forward
        # speed. (Reverse — a signed command, built next — is speed < 0 and walks s back out freely.)
        self.hit_wall = False
        if self.wall_s is not None:
            gap = self.wall_s - self.s
            if gap <= _WALL_STOP and self.speed > 0.0:
                if self.speed > 0.05:                       # drove into it — a contact (learned: don't)
                    self.hit_wall = True; self.crash = max(self.crash, 0.35); self._latch_hit(5)
                self.s = self.wall_s - _WALL_STOP           # nose pinned to the barrier
                self.speed = 0.0
                gap = _WALL_STOP
            self.wall_dist = max(0.0, gap)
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
        if self.user_lights is not None:                   # [] = no lights: dist stays far, green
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
            self._light_phase_t += dt                      # the light's own clock, not my approach
            if self._light_phase_t >= self._light_phase_dur:
                self._light_phase_t = 0.0
                if self.light_color == "red":
                    self.light_color = "green"
                    self._light_phase_dur = 8.0 + float(self.rng.random()) * 8.0
                else:
                    self.light_color = "red" if float(self.rng.random()) < 0.45 else "green"
                    self._light_phase_dur = (5.0 + float(self.rng.random()) * 5.0
                                             if self.light_color == "red"
                                             else 8.0 + float(self.rng.random()) * 8.0)
            if self.light_dist <= 0:                       # crossing the line
                if self.light_color == "red":              # ...while red = the lesson (toll)
                    self.ran_red = True; self.crash = max(self.crash, 0.45)
                    self.lap_reds += 1; self._latch_hit(1)
                # a light every 6-12u (~4-6 per lap) — the old 1.7-3.1u meant the car spent half
                # its life standing at reds once stopping became honest (dramaturgy, not physics)
                self.light_dist = 6.0 + float(self.rng.random()) * 6.0

        # oncoming car on the LEFT lane — crossing the centre into it as it arrives = collision
        self.hit_oncoming = False
        self.oncoming_dist -= (self.speed + 0.4) * dt * 0.6   # closes 2× the old rate — the old
        #                                                       actor was ~5× slower than traffic
        #                                                       (dramatic time); still gentle
        if self.oncoming_dist <= 0:
            if self.car_x < -0.35:
                self.hit_oncoming = True; self.crash = max(self.crash, 0.5)
                self.lap_crashes += 1; self._latch_hit(2)
            self.oncoming_dist = 5.0 + float(self.rng.random()) * 5.0   # a duel every ~10s, not ~3.5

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
            self.cross_present = (float(self.rng.random()) < 0.6) and self.city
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
            self.ped_present = (float(self.rng.random()) < 0.5) and self.city
            self.ped_side = -1 if float(self.rng.random()) < 0.5 else 1
            self.ped_age = 0.0
        return curv

    # ── render ───────────────────────────────────────────────────────────────
    def render(self, eye_shift: float = 0.0, back: bool = False) -> np.ndarray:
        """POV frame (h,w,3 uint8 — the substrate's retina size) — road straight at the base, bending
        away ∝(1−t)²; markings and WORLD-ANCHORED surface grain stream with s (real optical flow);
        objects approach with perspective. Internally drawn at render_scale× (`self.frame_hi` keeps
        the crisp frame for the viewer stream and eye matching), area-mean downsampled for the retina.

        back=True → the REAR view: the eye turns around (the reverse manoeuvre). The road behind me
        recedes (curvature sampled at s−u, the way I came), and forward hazards aren't drawn — they're
        ahead, out of a rear view. So the substrate SEES where it's backing into and the field solves
        that scene the same way. The road just travelled is free (I was on it a moment ago) — honest
        for the dead-end case; a car pulling up behind is a later refinement (needs rear-object tracking).

        eye_shift (substrate px) = horizontal parallax of near content — the RIGHT eye. With the
        textured surfaces the pair now carries genuine stereo cues (grain shifts ∝ nearness), so
        block-matching works on the render — «глубина с двух глаз» is an honest opt-in again.

        Alongside the colour the world paints its own DEPTH (`self.depth`, retina-size nearness: 0 =
        sky, _DEPTH_SCALE at the bumper) — the sandbox's ground-truth channel (CARLA-style), default
        depth source; `_disparity` serves the two-eye mode and the real camera. The ground recedes row
        by row while an upright object holds ONE closeness over its height — the «mass standing above
        the ground plane» signature the path-block primitive reads."""
        S = self.render_scale
        W, H = self.w * S, self.h * S
        eshift = float(eye_shift) * S
        _dir = -1.0 if back else 1.0                    # rear view samples the road the way I CAME (s−u)
        hor = int(round(H * 0.48))                      # dashcam sits low: horizon near the frame
        #                                                 centre (0.42 read as a drone looking down)
        img = np.empty((H, W, 3), dtype=np.float64)
        # sky — gradient + a faint cloud field (far → zero parallax, zero flow: honestly at infinity)
        g = np.linspace(0.0, 1.0, hor)[:, None]
        img[:hor] = (1 - g[..., None]) * np.array(_SKY_TOP) + g[..., None] * np.array(_SKY_BOT)
        sky_rows = (np.arange(hor)[:, None] // 6) % _TEX_TILE
        sky_cols = ((np.arange(W)[None, :] + int(self.s * 0.4)) // 5) % _TEX_TILE
        img[:hor] += (self._tex[sky_rows, sky_cols] * 7.0 * g)[..., None]
        # sun + halo — screen-anchored like the sky (honestly at infinity, zero flow); a warm
        # band hugs the horizon (atmospheric scattering, ties the sky to the haze below).
        # Windowed: only the halo's own box is touched, not the whole sky.
        sun_r = H * 0.045
        sx_, sy_ = W * 0.72, hor * 0.30
        gr_ = sun_r * 7.0
        bx0, bx1 = int(max(0, sx_ - gr_)), int(min(W, sx_ + gr_ + 1))
        by0, by1 = int(max(0, sy_ - gr_)), int(min(hor, sy_ + gr_ + 1))
        if bx1 > bx0 and by1 > by0:
            yy_s, xx_s = np.mgrid[by0:by1, bx0:bx1]
            dsun = np.sqrt((xx_s - sx_) ** 2 + (yy_s - sy_) ** 2)
            fall = np.clip(1.0 - dsun / gr_, 0, 1)
            img[by0:by1, bx0:bx1] += (fall * fall)[..., None] * np.array((58.0, 46.0, 26.0))
            img[by0:by1, bx0:bx1] = np.where((dsun <= sun_r)[..., None],
                                             np.array((255.0, 246.0, 214.0)),
                                             img[by0:by1, bx0:bx1])
        img[:hor] += (g ** 3)[..., None] * np.array((26.0, 16.0, 4.0))
        # depth — the flat ground plane: nearness grows with the row (t=0 horizon → far, t=1 → bumper)
        dep = np.zeros((H, W), dtype=np.float64)
        dep[hor:] = _DEPTH_SCALE * ((np.arange(hor, H) - hor) / max(1, H - hor))[:, None]
        # semantic — the sandbox's TEACHER channel (the world knows what everything is, like its
        # depth): the affordance field reads it as a composable impedance layer; learned-vision will
        # earn the same layer on real input later and this teacher dies (the GT-depth pattern).
        sem = np.zeros((H, W), dtype=np.uint8)

        car_bx = W / 2 - self.car_x * W * 0.42
        vu = _VIEW_FRAC * TRACK_LEN                     # the ONE nearness law: t = 1 − dist/vu
        # the road bends by the INTEGRATED curvature profile ahead, not one current value — the
        # single-curv arc made an upcoming corner literally invisible until entered (and a track
        # dominated by one long left READ as «сплошной левый», Igor): x(d) = k·∫∫curv, the double
        # integral of the schedule, so esses show as esses and a right turn is seen before the
        # apex. k keeps the old visual steepness for constant curv; depth/semantic ride the same
        # cx, so the field sees the bend exactly as the eye does. nav_hint keeps the road BEYOND vu.
        _n_s = 25
        _us = np.linspace(0.0, vu, _n_s)
        _cuv = np.array([self.curvature_at(self.s + _dir * float(u)) for u in _us])
        _du = vu / (_n_s - 1)
        _c2 = np.concatenate(([0.0], np.cumsum(np.cumsum(_cuv)[:-1]))) * _du * _du
        _k = W / (vu * vu)
        _xoff = lambda t: np.interp((1.0 - t) * vu, _us, _k * _c2)
        cx = lambda t: car_bx + _xoff(t) - eshift * t
        hw = lambda t: (W * 0.012) + (W * 0.46 - W * 0.012) * t
        van_x = cx(0.0)

        # ground + road slab, fully vectorised, textured in ROAD coordinates: longitudinal streams
        # with s (compressed toward the horizon like the markings), lateral sticks to the road centre
        # — so the grain flows with driving, bends with the road and parallax-shifts with the eye.
        ys_t = ((np.arange(hor, H) - hor) / max(1, H - hor))
        row_c = car_bx + _xoff(ys_t) - eshift * ys_t
        row_half = (W * 0.012) + (W * 0.46 - W * 0.012) * ys_t
        lat = (np.arange(W)[None, :] - row_c[:, None]) / row_half[:, None]      # x in road half-widths
        on_road = np.abs(lat) < 1.0
        img[hor:] = np.where(on_road[..., None], np.array(_ASPHALT, float), np.array(_GROUND, float))
        sem[hor:][on_road] = 1                                                  # асфальт
        # NB the SIGN: driving forward runs OVER the grain — at a fixed screen row the pattern must
        # flow DOWN (toward the viewer), i.e. lon DECREASES with s. The + sign scrolled it away and
        # the zoom sense read a coherent CONTRACTION (0.96-0.97) all drive long (probe 2026-07-03).
        lon_idx = ((ys_t * ys_t * 140.0 - self.s * 22.0) % _TEX_TILE).astype(int)
        lat_idx = (np.abs(lat) * 96.0).astype(int) % _TEX_TILE
        grain = self._tex[lon_idx[:, None], lat_idx]
        # amp: asphalt fine/dim, verges coarser/brighter; fades with distance (real optics blur far
        # texture — and it keeps the far field from shimmering at sub-pixel texel sizes)
        amp = np.where(on_road, 9.0, 14.0) * (0.3 + 0.7 * ys_t[:, None])
        img[hor:] += (grain * amp)[..., None]
        # road crown — the slab is subtly lighter at its centre, darker to the edges (wet-worn
        # asphalt shading; kills the «flat fill» read). Masked: road pixels only.
        _cg = np.clip(1.0 - np.abs(lat[on_road]), 0.0, 1.0)
        img[hor:][on_road] *= (0.90 + 0.12 * np.sqrt(_cg))[:, None]

        def row_fill(y, x0, x1, color, d=None):
            a, b = int(max(0, math.floor(x0))), int(min(W, math.ceil(x1)))
            if b > a:
                img[y, a:b] = color
                if d is not None:               # an upright object: constant closeness over its height
                    dep[y, a:b] = d

        for y in range(hor, H):
            t = (y - hor) / max(1, H - hor)
            c, half = cx(t), hw(t)
            # rumble strips (alternating) on both verges — phase runs with s (same flow direction as
            # the grain: the pattern comes TOWARD the viewer)
            rum = int(t * t * 9 - self.s * 1.5) % 2
            edge = _RUM_A if rum else _RUM_B
            lo = half * 0.12 + 1.5
            row_fill(y, c - half - lo, c - half, edge)
            row_fill(y, c + half, c + half + lo, edge)
            # centre — DOUBLE SOLID yellow, with WORN paint: brightness modulated by the same
            # world-anchored grain. Semantically still сплошная; perceptually the line now CARRIES
            # longitudinal flow — sterile constant paint was a strong STATIC edge that pinned the
            # phase-correlation at dy=0 and starved the pace sense (real paint is never sterile).
            wear = 0.82 + 0.5 * float(self._tex[int(t * t * 140.0 - self.s * 22.0) % _TEX_TILE,
                                                 int(abs(c) * 0.37) % _TEX_TILE])
            yel = tuple(float(np.clip(ch_ * wear, 0, 255)) for ch_ in _YELLOW)
            cw = max(0.8, half * 0.045); gap = half * 0.06 + 1.0
            row_fill(y, c - gap - cw, c - gap, yel)
            row_fill(y, c + gap, c + gap + cw, yel)
            # white EDGE lines just inside the verge, worn like the centre paint
            ew = max(0.6, half * 0.03)
            wht = tuple(float(np.clip(226 * wear, 0, 255)) for _ in range(3))
            row_fill(y, c - half + ew * 2.2, c - half + ew * 3.2, wht)
            row_fill(y, c + half - ew * 3.2, c + half - ew * 2.2, wht)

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

        def shadow(cx_, base_y, wpx):
            """Soft contact ellipse under an object — colour only (depth/semantic untouched):
            grounded things stop floating, the single loudest «не из 90-х» cue."""
            h_ = max(1.5, wpx * 0.16)
            x0, x1 = int(max(0, cx_ - wpx)), int(min(W, cx_ + wpx + 1))
            y0, y1 = int(max(0, base_y - h_)), int(min(H, base_y + h_ + 1))
            if x1 <= x0 or y1 <= y0:
                return
            yy, xx = np.mgrid[y0:y1, x0:x1]
            e = ((xx - cx_) / max(1e-3, wpx)) ** 2 + ((yy - base_y) / h_) ** 2
            a = np.clip(1.0 - e, 0.0, 1.0) * 0.40
            img[y0:y1, x0:x1] *= (1.0 - a)[..., None]

        # ROADSIDE PROPS — pinned to track positions, approaching with travel like everything else:
        # buildings in the city, trees on the nature circuit. They give the scene bulk (presentable),
        # feed looming/flow at the verges, and stand as textured verticals — prime stereo anchors.
        # Painted far→near so closer props occlude; genuine depth content (d = their closeness).
        f_now = (self.s / TRACK_LEN) % 1.0
        VIEW = _VIEW_FRAC                               # how far ahead (lap fraction) props are visible
        seen = []
        for pf, side, size in (self._props if not back else []):   # props are ahead-pinned; none in a rear view
            df = (pf - f_now) % 1.0
            if df < VIEW:
                seen.append((1.0 - df / VIEW, side, size, pf))
        for t, side, size, pf in sorted(seen):          # far (small t) first — near overpaints
            pd = _DEPTH_SCALE * t
            px_ = cx(t) + side * hw(t) * (1.55 + 0.5 * size)
            base = hor + (H - hor) * t
            if self.city:                               # building: facade + window grid + roof band
                bw = max(4.0, hw(t) * (0.55 + 0.5 * size) * (0.5 + 0.5 * t) + 3)
                bh = bw * (1.1 + 0.9 * size)
                x0b, x1b = int(max(0, px_ - bw / 2)), int(min(W, px_ + bw / 2))
                y0b, y1b = int(max(0, base - bh)), int(min(H, base))
                if x1b > x0b and y0b < y1b:
                    shadow(px_ + bw * 0.10, base, bw * 0.62)
                    # facade with a vertical LIGHT gradient (sky-lit top) + a darker side return
                    # on the sun-away edge — the flat box reads as a volume
                    vg = np.linspace(1.18, 0.82, y1b - y0b)[:, None, None]
                    img[y0b:y1b, x0b:x1b] = np.array(_FACADE, float) * vg
                    wy = ((np.arange(y0b, y1b)[:, None] - y0b + int(pf * 91)) // max(2, int(3 * t * S))) % _TEX_TILE
                    wx = ((np.arange(x0b, x1b)[None, :] + int(pf * 57)) // max(2, int(2 * t * S))) % _TEX_TILE
                    lit = self._tex[wy, wx] > 0.22      # some windows lit, deterministic per building
                    img[y0b:y1b, x0b:x1b][lit] = _WINDOW
                    sr = max(1, int((x1b - x0b) * 0.14))
                    img[y0b:y1b, x1b - sr:x1b] *= 0.68  # side return (fake 3D edge)
                    yr = int(max(0, y0b - max(1, bh * 0.06)))
                    img[yr:y0b, x0b:x1b] = _ROOF
                    dep[max(0, yr):y1b, x0b:x1b] = pd
            else:                                       # tree: trunk + LAYERED crown, sun-lit top
                ph_ = max(5.0, hw(t) * (0.5 + 0.45 * size) * (0.5 + 0.5 * t) + 4)
                tw = max(1.0, ph_ * 0.10)
                shadow(px_, base, ph_ * 0.45)
                for yy2 in range(int(max(0, base - ph_ * 0.55)), int(min(H, base))):
                    row_fill(yy2, px_ - tw / 2, px_ + tw / 2, _TRUNK, d=pd)
                disc(px_, base - ph_ * 0.58, ph_ * 0.40, (32, 62, 36), d=pd)
                disc(px_ - ph_ * 0.06, base - ph_ * 0.68, ph_ * 0.32, _CROWN, d=pd)
                disc(px_ - ph_ * 0.13, base - ph_ * 0.80, ph_ * 0.20, (58, 106, 56), d=pd)

        # traffic light — a SIGNAL HEAD on a roadside gantry (was a bare floating disc — «красный шар
        # в небе»): pole at the verge + arm + dark housing, red on top / green below, the inactive
        # lamp visibly off. Still hangs above the corridor — depth pops it, no path-block; braking
        # for red stays LEARNED. The pole is a textured vertical: a prime stereo anchor.
        if self.light_dist < vu and not back:
            t = max(0.0, 1 - self.light_dist / vu)
            ld = _DEPTH_SCALE * t
            lamp_r = max(1.6, (W * 0.01 + W * 0.055 * t * t) * 0.72)
            lx = van_x + (W * 0.5 - van_x) * t
            # the head is OVERHEAD infrastructure — it grows as it nears but stays ABOVE the horizon
            # (the old 0.3+0.72·t sagged it into the ground field up close, where it hung over the
            # road centre and ate the goal band — a phantom «wall» for the affordance field)
            ly = hor * (0.22 + 0.48 * t)
            box_w, box_h = lamp_r * 1.5, lamp_r * 2.6
            pole_x = cx(t) + hw(t) * 1.35
            base_y = hor + (H - hor) * t
            pw = max(1.0, lamp_r * 0.22)
            for yy2 in range(int(max(0, ly - box_h)), int(min(H, base_y))):   # pole: verge → head top
                row_fill(yy2, pole_x - pw, pole_x + pw, _POLE, d=ld)
            ah0 = int(max(0, ly - box_h - max(1.0, lamp_r * 0.35)))
            for yy2 in range(ah0, int(max(0, ly - box_h))):                   # arm: pole → head
                row_fill(yy2, min(lx, pole_x), max(lx, pole_x), _POLE, d=ld)
            x0b, x1b = int(max(0, lx - box_w)), int(min(W, lx + box_w))
            y0b, y1b = int(max(0, ly - box_h)), int(min(H, ly + box_h))
            if x1b > x0b and y1b > y0b:
                img[y0b:y1b, x0b:x1b] = _HOUSING
                dep[y0b:y1b, x0b:x1b] = ld
            on_red = self.light_color == "red"
            disc(lx, ly - lamp_r * 1.2, lamp_r, _RED_LAMP if on_red else _RED_DIM, d=ld)
            disc(lx, ly + lamp_r * 1.2, lamp_r, _GREEN_LAMP if not on_red else _GREEN_DIM, d=ld)
            # the LIT lamp glows — an additive halo (colour only): the signal reads from afar,
            # like a real LED head at dusk
            gy_ = ly + (-1.2 if on_red else 1.2) * lamp_r
            gcol = np.array(_RED_LAMP if on_red else _GREEN_LAMP, float)
            gr = lamp_r * 3.2
            gx0, gx1 = int(max(0, lx - gr)), int(min(W, lx + gr + 1))
            gy0, gy1 = int(max(0, gy_ - gr)), int(min(H, gy_ + gr + 1))
            if gx1 > gx0 and gy1 > gy0:
                yy_g, xx_g = np.mgrid[gy0:gy1, gx0:gx1]
                fall = np.clip(1.0 - np.sqrt((xx_g - lx) ** 2 + (yy_g - gy_) ** 2) / gr, 0, 1) ** 2
                img[gy0:gy1, gx0:gx1] += fall[..., None] * gcol * 0.35
            if t > 0.55:
                lt = (t - 0.55) / 0.45
                y2 = int(hor + (H - hor) * lt)
                th = max(2, int(4 * lt))
                for yy2 in range(max(hor, y2 - th // 2), min(H, y2 + th - th // 2)):
                    row_fill(yy2, cx(lt) - hw(lt), cx(lt) + hw(lt), _STOP_LINE)
                    if self.light_color == "red":            # семантика: запрет ПОД красным — во всю
                        sem[yy2, :] = 2                      # ширину (стоп не объезжают по газону)

        # WALL across the road — a STANDING MASS holding ONE closeness over its height (the path-block
        # signature the field reads), full road width + a margin. Depth marks it OCCUPIED; the semantic
        # channel is left untouched — this is GEOMETRY, not the teacher's red. So the field can tell a
        # structural dead-end (a wall → back out) from a semantic stop (red → wait): the whole point.
        if self.wall_s is not None and self.wall_dist < vu and not back:   # the wall is AHEAD — not in a rear view
            t = max(0.0, 1 - self.wall_dist / vu)
            wd = _DEPTH_SCALE * t
            wy1 = int(min(H, hor + (H - hor) * t))           # base row at this closeness
            wy0 = int(max(hor, wy1 - (H - hor) * (0.30 + 0.55 * t)))   # grows taller as it nears
            wx0 = int(max(0, cx(t) - hw(t) * 1.2))
            wx1 = int(min(W, cx(t) + hw(t) * 1.2))
            if wx1 > wx0 and wy1 > wy0:
                img[wy0:wy1, wx0:wx1] = _WALL
                img[wy0:min(H, wy0 + max(1, int((wy1 - wy0) * 0.12))), wx0:wx1] = _ROOF   # top shading (3D lip)
                dep[wy0:wy1, wx0:wx1] = wd                   # one closeness over the height → a mass, not floor

        # oncoming car — grows on the left lane (looming); body + dark-red cabin + windscreen + lights
        if self.oncoming_dist < vu and not back:
            t = max(0.0, 1 - self.oncoming_dist / vu)
            od = _DEPTH_SCALE * t
            ox = cx(t) - hw(t) * 0.5
            oy = hor + (H - hor) * t
            # hw(t) IS the perspective ruler — the old extra ·t shrank actors QUADRATICALLY with
            # distance (Igor: «встречка кажется сильно меньше»); a real car fills ~3/4 of its lane
            ow = max(4.0, hw(t) * 0.72); oh = ow * 0.72
            top_w = ow * 0.66
            shadow(ox, oy, ow * 0.60)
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
            if yg1 > yg0:                                    # windscreen glint — one bright sliver
                row_fill(yg0, ox - top_w * 0.34, ox + top_w * 0.05, (170, 190, 205), d=od)
            wr = max(1.2, ow * 0.09)                         # wheels ground the body
            disc(ox - ow * 0.34, oy - wr * 0.4, wr, (16, 17, 20), d=od)
            disc(ox + ow * 0.34, oy - wr * 0.4, wr, (16, 17, 20), d=od)
            if t > 0.5:
                hr = max(1.0, ow * 0.1)
                disc(ox - ow * 0.28, oy - oh * 0.12, hr, _CAR_LIGHTS, d=od)
                disc(ox + ow * 0.28, oy - oh * 0.12, hr, _CAR_LIGHTS, d=od)

        # CROSSING car — a teal car pulling across my path at the intersection ahead (distinct from the
        # dark-red oncoming). Shown only when present; it drifts from its side toward my lane as I approach
        # (lateral ∝ remaining distance), reading as «a car cutting across in front». Brake or T-bone it.
        if self.cross_present and self.cross_dist < vu and not back:
            t = max(0.0, 1 - self.cross_dist / vu)
            cd = _DEPTH_SCALE * t
            lane = self.cross_side * (0.15 + 0.5 * (self.cross_dist / 1.3))   # far→offset, near→toward centre
            ccx = cx(t) + lane * hw(t) * 1.3
            oy = hor + (H - hor) * t
            cw = max(6.0, hw(t) * 0.9); ch = cw * 0.5   # side profile: longer than a lane is wide
            shadow(ccx, oy, cw * 0.58)
            y0, y1 = int(max(0, oy - ch)), int(min(H, oy))
            for yy2 in range(y0, y1):
                row_fill(yy2, ccx - cw / 2, ccx + cw / 2, _CROSS_CAR, d=cd)
            yr0, yr1 = int(max(0, oy - ch)), int(min(H, oy - ch * 0.45))   # roof band (darker)
            for yy2 in range(yr0, yr1):
                row_fill(yy2, ccx - cw * 0.42, ccx + cw * 0.42, _CROSS_ROOF, d=cd)
            yw0 = int(max(0, oy - ch * 0.42))                              # side windows strip
            for yy2 in range(yw0, int(max(0, oy - ch * 0.18))):
                row_fill(yy2, ccx - cw * 0.34, ccx + cw * 0.30, (20, 44, 52), d=cd)
            wr2 = max(1.2, cw * 0.08)                                      # wheels
            disc(ccx - cw * 0.30, oy - wr2 * 0.4, wr2, (14, 15, 18), d=cd)
            disc(ccx + cw * 0.30, oy - wr2 * 0.4, wr2, (14, 15, 18), d=cd)

        # PEDESTRIAN — a small upright figure (head + body) on the road, present-or-not, stepping toward my
        # lane as I near. Brake and they cross; barrel in and you hit them.
        if self.ped_present and self.ped_dist < vu and not back:
            t = max(0.0, 1 - self.ped_dist / vu)
            pd = _DEPTH_SCALE * t
            lane = self.ped_side * (0.1 + 0.45 * (self.ped_dist / 1.1))
            pcx = cx(t) + lane * hw(t) * 1.2
            oy = hor + (H - hor) * t
            ph = max(5.0, hw(t) * 0.52); pw = max(2.0, ph * 0.32)   # ~1.8m against a 3.5m lane
            shadow(pcx, oy, ph * 0.30)
            y0, y1 = int(max(0, oy - ph)), int(min(H, oy))
            leg_y = int(oy - ph * 0.42)                           # torso above, WALKING legs below —
            step = math.sin(self.ped_age * 6.0) * pw * 0.45       # a figure, not a bar
            for yy2 in range(y0, y1):
                if yy2 < leg_y:
                    row_fill(yy2, pcx - pw / 2, pcx + pw / 2, _PED_BODY, d=pd)
                else:
                    u = (yy2 - leg_y) / max(1, y1 - leg_y)
                    lw = max(0.8, pw * 0.26)
                    row_fill(yy2, pcx - pw * 0.22 + step * u - lw / 2,
                             pcx - pw * 0.22 + step * u + lw / 2, _PED_BODY, d=pd)
                    row_fill(yy2, pcx + pw * 0.22 - step * u - lw / 2,
                             pcx + pw * 0.22 - step * u + lw / 2, _PED_BODY, d=pd)
                sem[yy2, int(max(0, pcx - pw / 2)):int(min(W, pcx + pw / 2 + 1))] = 3   # человек
            disc(pcx, oy - ph, max(1.5, pw * 0.6), _PED_HEAD, d=pd)   # head
            hr = max(1.5, pw * 0.6)
            sem[int(max(0, oy - ph - hr)):int(min(H, oy - ph + hr + 1)),
                int(max(0, pcx - hr)):int(min(W, pcx + hr + 1))] = 3
            # семантика УЧИТЕЛЯ: человек ЗАЯВИЛ переход — его полоса (от него до противоположного
            # края дороги) принадлежит ему, пока он на ней; гонку с пешеходом не выигрывают, даже
            # когда физика позволяет (социальная норма, не геометрия)
            claim_y0, claim_y1 = int(max(hor, oy - max(3, ph * 0.25))), int(min(H, oy + 2))
            edge = cx(t) + (-self.ped_side) * hw(t)               # противоположный край дороги
            cl0, cl1 = (int(max(0, pcx - pw)), int(min(W, edge))) if self.ped_side < 0 else \
                       (int(max(0, edge)), int(min(W, pcx + pw)))
            # «пока он на ней»: the claim exists once the figure actually reaches the road band —
            # visible-from-afar (one world law) must not claim the crossing from two half-widths
            # out on the verge (he'd own the road for the whole approach)
            if cl1 > cl0 and abs(lane) * 1.2 <= 1.05:
                sem[claim_y0:claim_y1, cl0:cl1] = 3

        # aerial perspective — the world's OWN depth drives the haze (colour only; depth and
        # semantic teachers untouched): far content melts toward the horizon sky, near stays
        # crisp. With the one-nearness-law world the actors now EMERGE from the haze instead of
        # popping in — atmosphere for the eye, honest optics for the retina.
        _f = np.clip(1.0 - dep[hor:] / _DEPTH_SCALE, 0.0, 1.0)
        hz = (_f * _f * 0.50)[..., None]
        img[hor:] = img[hor:] * (1.0 - hz) + np.array(_SKY_BOT, float) * hz

        # crash flash — a red VIGNETTE (edges bleed inward), not a full-frame tint; colour only
        if self.crash > 0:
            a = min(0.55, self.crash)
            yy_v, xx_v = np.mgrid[0:H, 0:W]
            ed = np.maximum(np.abs(xx_v - W / 2) / (W / 2), np.abs(yy_v - H / 2) / (H / 2))
            av = (a * (0.25 + 0.75 * ed ** 2))[..., None]
            img = img * (1 - av) + np.array(_CRASH, dtype=float) * av

        hi = np.clip(img, 0, 255).astype(np.uint8)
        # retina downsample (area mean = a camera's optical blur); depth averages the same way — the
        # 1px blended halo at object edges stays far inside the path-block gate's own spread.
        # semantic reduces by MAX: the categories are priority-ordered (человек > стоп-линия > асфальт).
        if S == 1:
            frame_out, dep_out, sem_out = hi, dep, sem
        else:
            frame_out = np.clip(img.reshape(self.h, S, self.w, S, 3).mean(axis=(1, 3)), 0, 255).astype(np.uint8)
            dep_out = dep.reshape(self.h, S, self.w, S).mean(axis=(1, 3))
            sem_out = sem.reshape(self.h, S, self.w, S).max(axis=(1, 3))
        # a rear view writes its OWN channels — the forward depth/semantic the perception loop reads
        # every tick must not be clobbered by a reverse-manoeuvre glance behind.
        if back:
            self.frame_hi_back = hi; self.depth_back = dep_out; self.semantic_back = sem_out
        else:
            self.frame_hi = hi; self.depth = dep_out; self.semantic = sem_out
        return frame_out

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
