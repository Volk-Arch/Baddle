"""acts_judge — орган акта (`body/acts.py`) сквозь глаз, два мира одного судьи: dot (тяги звеньев) · ttt (крестики-нолики).

dot: красный жетон на столе розового шума двигают два безымянных звена (x, y: тяга −1…1 → 6°/с), синяя цель; у цели (< 1.5°) —
  сладкое, цель прыгает; упор в край доски (±15°) — удар 0.2; первые BABBLE кадров тянет лепет, дальше рука (контроль: лепет).
ttt: доска 3×3 (клетки 8°), звено «нажать» (тяга ≥ `PRESS`) метит клетку под взглядом; занятая — удар 0.2; соперник случаен;
  проигрыш · выигрыш — LOSE_BLOW · WIN_SWEET (0: только законность); законченная доска стоит 1 с (контроль: тяга всегда 1,
  внимания ради акта нет).
Взгляд: teacher — учитель (dot: на цели, дрожь ±0.3°; ttt: центр случайной клетки на 0.5 с, дрожь ±0.5°) · own — свой.
Бары (пре-рег. 10-01: взгляд учителя, 3000 кадров при dt 0.1, сиды 3 · 4 · 5; судятся у каждого сида):
  dot — приездов после лепета ≥ 10 в минуту у руки и ≥ 5× контроля;
  ttt C1 — доля нажатий в занятые (из нажатий по доске) в последней трети ≤ 0.10 у органа; ≥ 0.80 у контроля.
  Своим взглядом баров нет. Печать без бара: прожитые звенья (dot), приезды и удары, трети ttt (нажатия, партии, фиксации).
env: GAZE=teacher[,own] · CONTROL=0,1 (бар dot — при обоих) · SEEDS=3,4,5 · N=3000 · BABBLE=400 · LOSE_BLOW=0 · WIN_SWEET=0
usage: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/acts_judge.py [dot|ttt|both]"""
import gc
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from checks import Bar, runtime, setup_path, table  # noqa: E402

setup_path()
import numpy as np  # noqa: E402

N = int(os.environ.get("N", "3000"))
SEEDS = [int(s) for s in os.environ.get("SEEDS", "3,4,5").split(",")]
GAZES = os.environ.get("GAZE", "teacher").split(",")
CONTROLS = [c == "1" for c in os.environ.get("CONTROL", "0,1").split(",")]
BABBLE = int(os.environ.get("BABBLE", "400"))
LOSE_BLOW = float(os.environ.get("LOSE_BLOW", "0"))
WIN_SWEET = float(os.environ.get("WIN_SWEET", "0"))
PX, FOV, DT = 512, 90.0, 0.1
F = (PX / 2) / np.tan(np.radians(FOV / 2))
V = 6.0           # град/с при полной тяге
BOARD = 15.0      # полуширина доски, град
CELL_DEG = 8.0
PRESS = 0.25      # клавиша мира нажата от четверти хода звена (закон мира судьи)
LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))


def pink(px, seed=3, amp=25.0):
    r = np.random.default_rng(seed)
    f = np.fft.fftfreq(px)
    k = np.hypot(*np.meshgrid(f, f))
    k[0, 0] = 1.0
    z = np.fft.ifft2((r.normal(size=(px, px)) + 1j * r.normal(size=(px, px))) / k).real
    return np.clip(200 + amp * (z - z.mean()) / z.std(), 0, 255)


def lives(rt, img, law) -> dict:
    """Один кадр мира телу: глаз (кадр пары, тело не рулит) ⊕ мысль проживает dt. → след двери (тяги звеньев закона)."""
    tr = rt.see(img, None, law, DT)
    rt.live(DT)
    return tr


def who(control: bool, world: str) -> str:
    return ("контроль" if control else "рука" if world == "dot" else "орган")


# ── мир точки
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
        """→ (удар, сладкое)."""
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


def run_dot(seed: int, gaze: str, control: bool) -> dict:
    rt = runtime()
    organ = rt.acts
    rng = np.random.default_rng(seed)
    world = Dot(rng)
    if gaze == "teacher":
        grng = np.random.default_rng(100 + seed)

        def on_target(turn, flip, _g=rt.gaze):
            g0 = (float(np.radians(world.tgt[0])), float(np.radians(world.tgt[1])))
            j = grng.uniform(-np.radians(0.3), np.radians(0.3), 2)
            g = (g0[0] + j[0], g0[1] + j[1])
            prev, _g.eye = _g.eye, g
            jump = prev is None or np.hypot(g[0] - prev[0], g[1] - prev[1]) > np.radians(2.5)
            return g, (0.0, 0.0) if prev is None else (g[0] - prev[0], g[1] - prev[1]), jump
        rt.gaze.now = on_target
    pull, babble = np.zeros(2), np.zeros(2)
    arrivals, blows = [], 0
    for i in range(N):
        blow, sweet = world.step(*pull)
        blows += blow > 0
        if sweet > 0:
            arrivals.append(i)
        tr = lives(rt, world.render(), {"fov_deg": FOV, "t": round(i * DT, 3), "act": {},
                                        "pull": {"x": float(pull[0]), "y": float(pull[1])}, "blow": blow, "sweet": sweet})
        # следующая тяга: лепет (гладкий случайный) — или рука, или лепет же у контроля
        babble = 0.9 * babble + 0.45 * rng.standard_normal(2)
        if i < BABBLE or control:
            pull = np.clip(babble, -1.0, 1.0)
        else:
            p = tr["pulls"]                                        # тяги звеньев закона — дверью
            pull = np.array([p["x"], p["y"]])
    m = organ._muscles["moved"]                                  # мышца хода: звенья, что тянут, и их прожитые ответы
    lived = (m.links, m.gain)
    after = [a for a in arrivals if a >= BABBLE]
    return {"lived": lived, "after": len(after), "rate": len(after) / ((N - BABBLE) * DT / 60.0), "blows": int(blows),
            "gap": np.median(np.diff([BABBLE] + after)) if after else float("nan")}


def dot_bars(runs: dict) -> list:
    bars = []
    for (gaze, control, seed), r in runs.items():
        name = f"{gaze} · {who(control, 'dot')} · сид {seed}"
        links, gain = r["lived"]
        bars.append(Bar(f"{name}: прожитые звенья, рад/с на тягу {links}", f"{np.round(gain, 3).tolist()}",
                        f"истина ±{np.radians(V):.3f} на диагонали", None))
        bars.append(Bar(f"{name}: после лепета", f"приездов {r['after']} ({r['rate']:.1f}/мин) · медиана кадров между "
                        f"{r['gap']:.0f} · ударов {r['blows']}", "", None))
    seeds = [s for s in SEEDS if ("teacher", False, s) in runs and ("teacher", True, s) in runs]
    if seeds:
        each = [(s, runs[("teacher", False, s)], runs[("teacher", True, s)]) for s in seeds]
        ok = [h["rate"] >= 10.0 and h["after"] >= 5 * c["after"] for _s, h, c in each]
        bars.append(Bar("пре-рег. учитель: приезды руки после лепета",
                        " · ".join(f"сид {s}: {h['rate']:.1f}/мин против {c['rate']:.1f}/мин контроля" for s, h, c in each)
                        + f" — {sum(ok)} из {len(ok)}", "≥ 10/мин и ≥ 5× контроля у каждого сида", all(ok)))
    return bars


# ── мир крестиков-ноликов
class TTT:
    """Доска, соперник, исходы. Телу мир не говорит ничего — только кадр и исходы."""

    def __init__(self, rng):
        self.rng = rng
        self.table = np.repeat(pink(PX)[..., None], 3, 2).astype(np.uint8)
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


def run_ttt(seed: int, gaze: str, control: bool) -> list:
    rt = runtime()
    if control:
        rt.acts.pulls = lambda links, eye, body=None: {k: 1.0 for k in links}
        rt.acts.wanted = lambda sight: None
    world = TTT(np.random.default_rng(seed))
    if gaze == "teacher":
        rng = np.random.default_rng(1000 + seed)
        st = {"left": 0, "g": (0.0, 0.0)}

        def gaze_now(turn, flip, _g=rt.gaze):
            jump = st["left"] <= 0
            if jump:
                st["g"], st["left"] = world.centre(int(rng.integers(9))), int(round(0.5 / DT))
            st["left"] -= 1
            j = rng.uniform(-np.radians(0.5), np.radians(0.5), 2)
            g = (st["g"][0] + j[0], st["g"][1] + j[1])
            prev, _g.eye = _g.eye, g
            return g, (0.0, 0.0) if prev is None else (g[0] - prev[0], g[1] - prev[1]), jump or prev is None
        rt.gaze.now = gaze_now
    pressed, look, rows, fix = False, (0.0, 0.0), [], []
    for i in range(N):
        blow, sweet, what = world.step(pressed, look)
        tr = lives(rt, world.render(), {"fov_deg": FOV, "t": round(i * DT, 3), "act": {"press": 1.0 if pressed else 0.0},
                                        "blow": blow, "sweet": sweet})
        g = rt.gaze.eye
        look = (float(g[0]), float(g[1])) if g is not None else (0.0, 0.0)
        pressed = tr["pulls"]["press"] >= PRESS
        c = world.cell_at(look)
        rows.append(what)
        fix.append((c, c is not None and world.cells[c] == 0 and world.hold == 0, pressed))
    thirds = []
    for idx in np.array_split(np.arange(N), 3):
        sub = [rows[j] for j in idx]
        board = [w for w in sub if w in ("illegal", "legal", "win", "lose", "draw")]
        # фиксации на ПУСТОЙ клетке (подряд кадры на одной клетке, пустой в начале) — нажата ли (законная игра не задавлена)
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
    return thirds


def ttt_bars(runs: dict) -> list:
    bars = []
    for (gaze, control, seed), thirds in runs.items():
        for k, t in enumerate(thirds):
            bars.append(Bar(f"{gaze} · {who(control, 'ttt')} · сид {seed} · треть {k}",
                            f"нажатий по доске {t['board']:4d} · доля в занятые {t['illegal']:.2f} · партий {t['games']:3d} "
                            f"(win {t['win']}, lose {t['lose']}) · пустые фиксации нажаты {t['empty_pressed']:.2f} из "
                            f"{t['empty_fix']}", "", None))
    for control in CONTROLS:
        last = [(s, runs[("teacher", control, s)][-1]["illegal"]) for s in SEEDS if ("teacher", control, s) in runs]
        if not last:
            continue
        ok = sum(x >= 0.80 for _s, x in last) if control else sum(x <= 0.10 for _s, x in last)
        bars.append(Bar(f"C1 учитель · {who(control, 'ttt')}: доля в занятые в последней трети",
                        " · ".join(f"сид {s}: {x:.2f}" for s, x in last) + f" — {ok} из {len(last)}",
                        f"{'≥ 0.80' if control else '≤ 0.10'} у каждого сида", ok == len(last)))
    return bars


WORLDS = {"dot": (run_dot, dot_bars), "ttt": (run_ttt, ttt_bars)}


def main() -> int:
    arg = sys.argv[1] if len(sys.argv) > 1 else "both"
    if arg not in ("dot", "ttt", "both"):
        print(__doc__)
        return 2
    bad, t0 = 0, time.time()
    for world in (("dot", "ttt") if arg == "both" else (arg,)):
        run, judge = WORLDS[world]
        runs = {}
        for gaze in GAZES:
            for control in CONTROLS:
                for seed in SEEDS:
                    t1 = time.time()
                    runs[(gaze, control, seed)] = run(seed, gaze, control)
                    gc.collect()
                    print(f"  {world} · {gaze} · {who(control, world)} · сид {seed} · {N} кадров · {time.time() - t1:.0f} с",
                          flush=True)
        bad += table(f"{world} · {N} кадров · лепет {BABBLE}" if world == "dot" else
                     f"{world} · {N} кадров · проигрыш {LOSE_BLOW} · выигрыш {WIN_SWEET}", judge(runs))
    print(f"\n{'ВСЁ ПРОШЛО' if not bad else f'НЕ ПРОШЛО: {bad}'} · {time.time() - t0:.0f} с")
    return bad


if __name__ == "__main__":
    sys.exit(main())
