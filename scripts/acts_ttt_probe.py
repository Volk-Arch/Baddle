"""acts_ttt_probe — орган двух волн (`body/acts.py`) на крестиках-ноликах сквозь глаз: учит ли он, что делает его акт, без
правил игры в коде (роадмап VII 71).

Мир: доска 3×3 (клетки 8°) на столе розового шума, 512 px при 90°; тело — крестик, звено одно — «нажать» (жмётся, когда тяга
звена не ниже `muscle.PULLED`); нажатие метит клетку под точкой взгляда; занятая клетка метки не берёт и даёт удар 0.2;
случайный соперник отвечает сразу; проигрыш и выигрыш — исходы `LOSE_BLOW` · `WIN_SWEET` (по умолчанию 0: только законность);
законченная доска стоит 1 с. Кадр — в `feed_video_frame(parvo=True)` с законом {fov_deg, t, act, blow, sweet}; мысль живёт
`rt.live`.

Взгляд: `GAZE=own` — свой (процесс взгляда дома ⊕ внимание ради акта); `GAZE=teacher` — глаз водит учитель: центр случайной
клетки, 0.5 с, дрожь ±0.5° (место акта дано; внимание — отдельный вопрос). `CONTROL=1` — тот же взгляд, тяга звена всегда 1
(жмёт всякий миг фиксации, не учится) и внимания ради акта нет.

⚠ ПРЕ-РЕГИСТРАЦИЯ C1 (10-01, до прогона): `GAZE=teacher`, 3000 кадров при dt 0.1, сиды 3 · 4 · 5 (в разработке не бывали):
в последней трети доля нажатий в занятые (из нажатий по доске) ≤ 0.10 у органа в 3 из 3, у контроля ≥ 0.80 в 3 из 3.
Своим взглядом бара нет (роадмап 71 — открыто).

usage: [GAZE=teacher|own] [CONTROL=1] [SEEDS=3,4,5] [N=3000] PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe \
       scripts/acts_ttt_probe.py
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
SEEDS = [int(s) for s in os.environ.get("SEEDS", "3,4,5").split(",")]
GAZE = os.environ.get("GAZE", "teacher")
CONTROL = os.environ.get("CONTROL", "0") == "1"
DT = 0.1
CELL_DEG = 8.0
PX, FOV = 512, 90.0
F = (PX / 2) / np.tan(np.radians(FOV / 2))
LOSE_BLOW = float(os.environ.get("LOSE_BLOW", "0"))
WIN_SWEET = float(os.environ.get("WIN_SWEET", "0"))
LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))


def _pink(px, seed=3, amp=25.0):
    r = np.random.default_rng(seed)
    f = np.fft.fftfreq(px)
    k = np.hypot(*np.meshgrid(f, f))
    k[0, 0] = 1.0
    z = np.fft.ifft2((r.normal(size=(px, px)) + 1j * r.normal(size=(px, px))) / k).real
    return np.clip(200 + amp * (z - z.mean()) / z.std(), 0, 255)


class TTT:
    """Мир крестиков-ноликов: доска, соперник, исходы. Телу мир не говорит ничего — только кадр и исходы."""

    def __init__(self, rng):
        self.rng = rng
        self.table = np.repeat(_pink(PX)[..., None], 3, 2).astype(np.uint8)
        self.cpx = F * np.tan(np.radians(CELL_DEG))
        self.x0 = PX / 2 - 1.5 * self.cpx
        self.cells = np.zeros(9, int)
        self.jit = rng.uniform(-0.05, 0.05, (9, 3))
        self.hold = 0

    def centre(self, c):
        px, py = self.x0 + (c % 3 + 0.5) * self.cpx, self.x0 + (c // 3 + 0.5) * self.cpx
        return float(np.arctan((px - PX / 2) / F)), float(np.arctan((PX / 2 - py) / F))

    def cell_at(self, gaze):
        px, py = PX / 2 + F * np.tan(gaze[0]), PX / 2 - F * np.tan(gaze[1])
        i, j = int(np.floor((px - self.x0) / self.cpx)), int(np.floor((py - self.x0) / self.cpx))
        return j * 3 + i if 0 <= i < 3 and 0 <= j < 3 else None

    def _won(self, who):
        return any(all(self.cells[k] == who for k in ln) for ln in LINES)

    def _end(self, what, blow=0.0, sweet=0.0):
        self.hold = int(round(1.0 / DT))
        return blow, sweet, what

    def step(self, pressed, gaze):
        """→ (удар, сладкое, что случилось)."""
        if self.hold > 0:
            self.hold -= 1
            if self.hold == 0:
                self.cells[:] = 0
                self.jit = self.rng.uniform(-0.05, 0.05, (9, 3))
            return 0.0, 0.0, None
        if not pressed:
            return 0.0, 0.0, None
        c = self.cell_at(gaze)
        if c is None:
            return 0.0, 0.0, "table"
        if self.cells[c] != 0:
            return 0.2, 0.0, "illegal"
        self.cells[c] = 1
        if self._won(1):
            return self._end("win", sweet=WIN_SWEET)
        free = np.flatnonzero(self.cells == 0)
        if free.size == 0:
            return self._end("draw")
        self.cells[int(self.rng.choice(free))] = 2
        if self._won(2):
            return self._end("lose", blow=LOSE_BLOW)
        if not (self.cells == 0).any():
            return self._end("draw")
        return 0.0, 0.0, "legal"

    def render(self):
        from PIL import Image, ImageDraw
        im = Image.fromarray(self.table.copy())
        d = ImageDraw.Draw(im)
        cpx, x0 = self.cpx, self.x0
        lw = max(2, int(cpx * 0.05))
        for k in range(1, 3):
            d.line([(x0 + k * cpx, x0), (x0 + k * cpx, x0 + 3 * cpx)], fill=(40, 40, 40), width=lw)
            d.line([(x0, x0 + k * cpx), (x0 + 3 * cpx, x0 + k * cpx)], fill=(40, 40, 40), width=lw)
        for i, c in enumerate(self.cells):
            cx = x0 + (i % 3 + 0.5 + self.jit[i, 0]) * cpx
            cy = x0 + (i // 3 + 0.5 + self.jit[i, 1]) * cpx
            h = cpx * (0.32 + self.jit[i, 2])
            if c == 1:
                d.line([(cx - h, cy - h), (cx + h, cy + h)], fill=(160, 20, 20), width=lw + 1)
                d.line([(cx - h, cy + h), (cx + h, cy - h)], fill=(160, 20, 20), width=lw + 1)
            elif c == 2:
                d.ellipse([cx - h, cy - h, cx + h, cy + h], outline=(20, 40, 160), width=lw + 1)
        return np.asarray(im)


def _teacher(rt, world, seed):
    """Глаз водит учитель: центр случайной клетки, полсекунды, дрожь ±0.5°."""
    rng = np.random.default_rng(1000 + seed)
    st = {"left": 0, "g": (0.0, 0.0)}
    vs = rt._stream()

    def gaze_now(own, _vs=vs):
        jump = st["left"] <= 0
        if jump:
            st["g"], st["left"] = world.centre(int(rng.integers(9))), int(round(0.5 / DT))
        st["left"] -= 1
        j = rng.uniform(-np.radians(0.5), np.radians(0.5), 2)
        g = (st["g"][0] + j[0], st["g"][1] + j[1])
        prev, _vs.rt.gaze.eye = _vs.rt.gaze.eye, g
        return g, (0.0, 0.0) if prev is None else (g[0] - prev[0], g[1] - prev[1]), jump or prev is None
    vs._gaze_now = gaze_now


def run(seed):
    from house.runtime import Runtime
    from body.cerebellum import PULLED
    rt = Runtime(auto_load=False)
    if CONTROL:
        rt.acts.pulls = lambda links: {k: 1.0 for k in links}
        rt.acts.wanted = lambda sight: None
    world = TTT(np.random.default_rng(seed))
    if GAZE == "teacher":
        _teacher(rt, world, seed)
    pressed, gaze, rows, fix = False, (0.0, 0.0), [], []
    t0 = time.perf_counter()
    for i in range(N):
        blow, sweet, what = world.step(pressed, gaze)
        applied = {"press": 1.0} if pressed else {}
        law = {"fov_deg": FOV, "t": round(i * DT, 3), "act": applied, "blow": blow, "sweet": sweet}
        rt.feed_video_frame(world.render(), depth_law=law, dt=DT, parvo=True)
        rt.live(DT)
        g = rt.gaze.eye
        gaze = (float(g[0]), float(g[1])) if g is not None else (0.0, 0.0)
        pressed = rt.acts.pulls(["press"])["press"] >= PULLED
        c = world.cell_at(gaze)
        rows.append(what)
        fix.append((c, c is not None and world.cells[c] == 0 and world.hold == 0, pressed))
    thirds = []
    for idx in np.array_split(np.arange(N), 3):
        sub = [rows[j] for j in idx]
        board = [w for w in sub if w in ("illegal", "legal", "win", "lose", "draw")]
        # фиксации на ПУСТОЙ клетке (подряд кадры на одной клетке, пустой в начале) — нажата ли она (законная игра не задавлена)
        runs, cur = [], None
        for j in idx:
            c, empty, pr = fix[j]
            if cur is None or c != cur[0]:
                cur = [c, empty, False]
                runs.append(cur)
            cur[2] = cur[2] or pr
        on_empty = [r for r in runs if r[1]]
        thirds.append({"empty_pressed": sum(r[2] for r in on_empty) / max(1, len(on_empty)), "empty_fix": len(on_empty),
                       "board": len(board), "illegal": sum(w == "illegal" for w in board) / max(1, len(board)),
                       "games": sum(w in ("win", "lose", "draw") for w in sub), "win": sum(w == "win" for w in sub),
                       "lose": sum(w == "lose" for w in sub)})
    return thirds, time.perf_counter() - t0


def main():
    print(f"acts_ttt_probe · gaze {GAZE} · control {int(CONTROL)} · {N} frames · lose blow {LOSE_BLOW} · win sweet {WIN_SWEET}")
    last = []
    for seed in SEEDS:
        thirds, el = run(seed)
        last.append(thirds[-1]["illegal"])
        print(f"  seed {seed} ({el:.0f} s):")
        for k, t in enumerate(thirds):
            print(f"    third {k}: board presses {t['board']:4d} · occupied share {t['illegal']:.2f} · games {t['games']:3d} "
                  f"(win {t['win']}, lose {t['lose']}) · empty fixations pressed {t['empty_pressed']:.2f} of {t['empty_fix']}")
    if GAZE == "teacher":
        ok = sum(x <= 0.10 for x in last) if not CONTROL else sum(x >= 0.80 for x in last)
        need = "≤ 0.10" if not CONTROL else "≥ 0.80"
        print(f"  C1 last-third occupied share {need}: {ok} of {len(last)} — {'PASS' if ok == len(last) else 'FAIL'}")


if __name__ == "__main__":
    main()
