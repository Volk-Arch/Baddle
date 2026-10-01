"""hand_dot_probe — тяги звеньев (`process/acts.py`, моё идёт туда, куда смотрю) на точке сквозь глаз: проживает ли тело звенья, которых не знает, и приводит ли свою
вещь туда, куда смотрит (роадмап VII 72: приезд — резонанс).

Мир: красный жетон на столе розового шума двигают два безымянных звена (x, y: тяга −1…1 → ход тяга·6°/с; закон `pull`), синяя
цель; жетон у цели (ближе 1.5°) — сладкое, цель прыгает; упор в край доски (±15°) — удар 0.2. Первые `BABBLE` кадров звенья
тянет лепет зовущего (гладкий случайный), дальше — рука. `GAZE=teacher` — глаз держит учитель на цели (дрожь ±0.3°);
`GAZE=own` — свой взгляд дома. `CONTROL=1` — после лепета тяги остаются случайными.

⚠ ПРЕ-РЕГИСТРАЦИЯ (10-01, до прогона): `GAZE=teacher`, 3000 кадров при dt 0.1, лепет 400, сиды 3 · 4 · 5: приездов после лепета
≥ 10 в минуту у руки и ≥ 5× контроля в 3 из 3. Своим взглядом бара нет (открыто: глаз к цели не идёт).

usage: [GAZE=teacher|own] [CONTROL=1] [SEED=3] [N=3000] [BABBLE=400] PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe \
       scripts/hand_dot_probe.py
"""
import os
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
import numpy as np  # noqa: E402

N = int(os.environ.get("N", "3000"))
SEED = int(os.environ.get("SEED", "3"))
BABBLE = int(os.environ.get("BABBLE", "400"))
GAZE = os.environ.get("GAZE", "teacher")
CONTROL = os.environ.get("CONTROL", "0") == "1"
PX, FOV, DT = 512, 90.0, 0.1
F = (PX / 2) / np.tan(np.radians(FOV / 2))
V = 6.0           # deg/s at full pull
BOARD = 15.0      # deg half-width


def pink(px, seed=3, amp=25.0):
    r = np.random.default_rng(seed)
    f = np.fft.fftfreq(px)
    k = np.hypot(*np.meshgrid(f, f))
    k[0, 0] = 1.0
    z = np.fft.ifft2((r.normal(size=(px, px)) + 1j * r.normal(size=(px, px))) / k).real
    return np.clip(200 + amp * (z - z.mean()) / z.std(), 0, 255)


class Dot:
    def __init__(self, rng):
        self.rng = rng
        self.table = np.repeat(pink(PX)[..., None], 3, 2).astype(np.uint8)
        self.tok = np.array([0.0, 0.0])
        self.tgt = self._far()
        self.yy, self.xx = np.mgrid[0:PX, 0:PX]

    def _far(self):
        while True:
            p = self.rng.uniform(-BOARD + 2, BOARD - 2, 2)
            if np.hypot(*(p - self.tok)) >= 8.0:
                return p

    def step(self, px, py):
        """→ (blow, sweet)."""
        want = self.tok + V * DT * np.array([px, py])
        new = np.clip(want, -BOARD, BOARD)
        blow = 0.2 if np.any(np.abs(want - new) > 1e-9) else 0.0
        self.tok = new
        sweet = 0.0
        if np.hypot(*(self.tok - self.tgt)) < 1.5:
            sweet = 1.0
            self.tgt = self._far()
        return blow, sweet

    def _pix(self, p):
        return PX / 2 + F * np.tan(np.radians(p[0])), PX / 2 - F * np.tan(np.radians(p[1]))

    def render(self):
        img = self.table.copy()
        tx, ty = self._pix(self.tgt)
        r = F * np.tan(np.radians(2.0))
        d = np.hypot(self.xx - tx, self.yy - ty)
        img[(d <= r) & (d >= 0.7 * r)] = (30, 60, 190)
        cx, cy = self._pix(self.tok)
        img[(self.xx - cx) ** 2 + (self.yy - cy) ** 2 <= (F * np.tan(np.radians(1.7))) ** 2] = (180, 30, 30)
        return img


def main():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    organ = rt.acts
    rng = np.random.default_rng(SEED)
    world = Dot(rng)
    vs = rt._stream()
    if GAZE == "teacher":
        grng = np.random.default_rng(100 + SEED)

        def on_target(own, _vs=vs):
            g0 = (float(np.radians(world.tgt[0])), float(np.radians(world.tgt[1])))
            j = grng.uniform(-np.radians(0.3), np.radians(0.3), 2)
            g = (g0[0] + j[0], g0[1] + j[1])
            prev, _vs._eye = _vs._eye, g
            jump = prev is None or np.hypot(g[0] - prev[0], g[1] - prev[1]) > np.radians(2.5)
            return g, (0.0, 0.0) if prev is None else (g[0] - prev[0], g[1] - prev[1]), jump
        vs._gaze_now = on_target
    pull = np.zeros(2)
    babble = np.zeros(2)
    arrivals, last_arrival, gaps, blows = [], 0, [], 0
    t0 = time.perf_counter()
    for i in range(N):
        blow, sweet = world.step(*pull)
        blows += blow > 0
        if sweet > 0:
            arrivals.append(i)
            gaps.append(i - last_arrival)
            last_arrival = i
        law = {"fov_deg": FOV, "t": round(i * DT, 3), "act": {}, "pull": {"x": float(pull[0]), "y": float(pull[1])},
               "blow": blow, "sweet": sweet}
        rt.feed_video_frame(world.render(), depth_law=law, dt=DT, parvo=True)
        rt.live(DT)
        if i and i % 1000 == 0:
            print(f"  {i} frames · {time.perf_counter() - t0:.0f} s", flush=True)
        # next pull: babble (smooth random) — or the hand, or random for the control
        babble = 0.9 * babble + 0.45 * rng.standard_normal(2)
        if i < BABBLE or CONTROL:
            pull = np.clip(babble, -1.0, 1.0)
        else:
            p = organ.pulls(("x", "y"))
            pull = np.array([p["x"], p["y"]]) if p["x"] is not None and p["y"] is not None else np.zeros(2)
    el = time.perf_counter() - t0
    gains = {k: (organ._mus[k][0].gain(), organ._mus[k][1].gain()) for k in organ._mus}
    true = np.radians(V)
    after = [a for a in arrivals if a >= BABBLE]
    mins = (N - BABBLE) * DT / 60.0
    print(f"DOT seed {SEED} gaze {GAZE} control {int(CONTROL)} frames {N} ({el:.0f} s)")
    print("  lived gains rad/s per pull (x→x, x→y | y→x, y→y):",
          {k: tuple(None if g is None else round(g, 3) for g in v) for k, v in gains.items()}, f"truth ±{true:.3f} on own axis")
    print(f"  after babbling: arrivals {len(after)} ({len(after) / mins:.1f}/min) · median frames between "
          f"{np.median(np.diff([BABBLE] + after)) if after else float('nan'):.0f} · blows {blows}")


if __name__ == "__main__":
    main()
