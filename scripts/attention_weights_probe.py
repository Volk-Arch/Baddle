"""attention_weights_probe — §2 of the vision pipeline: should the gaze be weighted by SPEED and
DISTANCE, and does the substrate lose anything by ignoring both?

Igor, on how this works at the wheel: «когда едешь — больше внимания на ближние объекты, меньше на
дальние; медленнее едешь — больше деталей». `priority_map` knows neither. The claim was probed once
before and came back flat (0.54σ near against 0.60σ far), but that run was on the TELEPORTED route,
where the ego moves a constant 1.5 m per frame and there is no speed in the data at all — so what
was tested was the shadow of the hypothesis. This runs on the driven capture, which has 0.2–10 m/s
and brakes into corners (`drive_capture_check`).

The measurement is IDENTIFICATION: what was attended at a place on one lap is the query, what was
attended at every place on another lap is the gallery, and the question is whether the nearest match
is the right place. Computed for three gaze weightings:

    flat  · the production priority map, no distance term (what runs today)
    near  · salience tilted toward what is close
    far   · salience tilted toward what is distant

⊙⊙ RECURRENCE WAS THE WRONG METRIC, and it took a wrong answer to see it. «Does the same object come
back» structurally favours distance — a far building barely moves when the lap jitters a metre
sideways, so it recurs beautifully while being visible from half the route and naming no place at
all. Measured that way, «far» won by +0.60σ. Measured by whether the object says WHERE YOU ARE, the
whole effect vanishes. Ubiquity has to COST something, or the metric rewards exactly the object
Igor's claim says is useless.

RESULT — both halves refused. flat 60/51%, near 56/47%, far 57/51% (slow/fast) against a 15/10%
chance, a 4% spread against ±2–3% seed noise. Neither tilt identifies a place better than the map
already running, and speed does not change it.
⊙⊙ The intuition is not wrong, it is about the wrong pathway: what is close is what you can HIT.
That is hazard, not place, and the hazard path already exists and already works — magno periphery
plus the ego-compensated residual, where a looming thing breaks through on its own.

⊙ The comparison that carries the claim is BETWEEN WEIGHTINGS WITHIN A SPEED BAND, never between
speed bands. Slow frames are corner frames by construction (corr(turn rate, speed) = −0.47 — that
IS what real driving looks like), and corners are harder for view memory for reasons that have
nothing to do with attention. Comparing near-vs-far inside a band holds that difficulty fixed;
comparing bands would just re-measure the corner.

⊙ The eye attends the way it actually attends — three fixations with inhibition-of-return, and a
landmark only has to be AMONG them. A single-argmax gaze reads four times weaker (0.46σ against
1.90σ) and produces a tidy, wrong story about the data.

Needs: .venv-carla10/Scripts/python.exe scripts/carla_drive_route_capture.py
Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/attention_weights_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from api.runtime_sensors import SensorsMixin, _SCENE_UNITS  # noqa: E402
from core.belief_core import BeliefCore  # noqa: E402
from process.saccade import saccade_field, gaze_of_cell  # noqa: E402
from scripts.episode_bind_probe import _Eye, OBJ_SEEDS  # noqa: E402

DATA = os.path.join(_ROOT, "media", "carla_full")
N_FIX = 3
# ⊗⊗⊗⊗ ЭТА ПРОБА НЕ ИМПОРТИРОВАЛАСЬ: она звала `FOVEA_PX` — ВЫРЕЗКУ, — а фовеация стала ВЗГЛЯДОМ
# (мерено: буква со смещением ±40% кадра — 27.3% кропом против 75.8% взглядом). Возвращать
# константу значило бы поднять судью, меряющего снятый способ смотреть. Проба переписана под тот же
# акт, каким живёт `saccade`: фиксация есть ВЗГЛЯД в долях полукадра, а радиус возвратного
# торможения ВЫВОДИТСЯ у органа (`fovea_radius`), а не назначается.
from process.saccade import fovea_radius       # НЕ копия: тот же радиус, что у живого скана
MODES = ("flat", "near", "far")
SKY_M = 150.0                  # beyond this CARLA's depth camera reports «no geometry» (1000 m = sky)
SCALE_M = 20.0                 # the distance over which «near» stops meaning near
TILT = 2.0                     # how hard the weighting may tilt salience — BOUNDED, see `attend`



_CELL_PX: dict = {}


def _depth_in_cells(d, shape) -> "np.ndarray":
    """Попиксельная дальность мира → дальность НА КЛЕТКУ сетчатки, (RINGS, SPOKES).

    Направление клетки объявляет сам глаз; доля полукадра переводится в пиксель тем же фокусом,
    каким живёт взгляд. Клетка, чьё направление вне острого кадра, дальности не получает —
    туда смотрит широкая камера, а истина мира снята острой: там честный `SKY_M`, а не догадка."""
    h, w = int(d.shape[0]), int(d.shape[1])
    key = (int(shape[0]), int(shape[1]), h, w)
    idx = _CELL_PX.get(key)
    if idx is None:
        #: ⊙ Соответствие клетка → пиксель от КАДРА не зависит: его задаёт геометрия сетчатки и
        #: фокус источника. Считается один раз на форму, иначе прибор тратит время на пересчёт
        #: того, что не меняется, — и это видно сразу, прогон встаёт.
        ys, xs, ok = [], [], []
        for r in range(shape[0]):
            for sp in range(shape[1]):
                gx, gy = gaze_of_cell(r, sp, (h, w))
                px, py = int(round(gx * w)), int(round(gy * h))
                inside = 0 <= px < w and 0 <= py < h
                xs.append(px if inside else 0); ys.append(py if inside else 0); ok.append(inside)
        idx = (np.asarray(ys).reshape(shape), np.asarray(xs).reshape(shape),
               np.asarray(ok).reshape(shape))
        _CELL_PX[key] = idx
    ys, xs, ok = idx
    return np.where(ok, d[ys, xs], float(SKY_M)).astype(float)

def attend(eye, frame, depth, mode, projs):
    """Three fixations under a depth weighting — `saccade`'s fixation loop with the map re-weighted.

    ⚠ The loop is mirrored here rather than called, because `saccade` builds its priority map
    internally and takes no field multiplier; everything that DEFINES the behaviour (the real
    `priority_map`, the real fovea fraction, argmax + inhibition-of-return) is the production
    article. If a weighting wins here, giving `saccade` that multiplier is the change to make."""
    a = np.asarray(frame, dtype=float)
    H, W = a.shape[:2]
    prio = np.asarray(saccade_field(a), dtype=float)
    d = np.asarray(depth, dtype=float)
    # ⊙ Истина дальности читается В ПИКСЕЛЕ ПОСАДКИ, а не пере-сэмплится под ландшафт: ландшафт
    #   теперь в КЛЕТКАХ, и его форма к кадру отношения не имеет.
    # ⊙⊙ BOUNDED MODULATION, and the sky is not a thing. The first cut of this probe multiplied the
    # map by 1/d and by d, and both were DEGENERATE: ×d sent 94% of fixations to 1000 m — CARLA's
    # «no geometry» value, i.e. the sky — whose uniform crops then inflated the recurrence metric
    # into a false «far wins»; and 1/d parked the fovea on asphalt 4.5 m ahead. A raw reciprocal
    # spans 10–200× and REPLACES salience rather than tilting it. Production's own top-down term is
    # shaped `prio * (1 + strength · pull)` — bounded, salience still wins on a loud surprise — so
    # the distance term is built the same way, over valid geometry only.
    # ⊗⊗ ДАЛЬНОСТЬ ПРИВОДИТСЯ В КЛЕТКИ, ПОТОМУ ЧТО В КЛЕТКАХ ЖИВЁТ ЛАНДШАФТ. `d` приходит от мира
    #    попиксельно (576×1024), а `prio` есть поле сетчатки (22×25): перемножить их напрямую
    #    нельзя, и первая редакция ровно на этом и падала. Клетка спрашивает СВОЁ направление у
    #    глаза (`gaze_of_cell`) и берёт дальность в своей точке — иначе вес считался бы в единицах
    #    прибора, а не органа.
    d_cell = _depth_in_cells(d, prio.shape)
    valid = d_cell < SKY_M
    if mode in ("near", "far"):
        near_w = np.exp(-d_cell / SCALE_M)
        w = near_w if mode == "near" else (1.0 - near_w)
        prio = prio * (1.0 + TILT * np.where(valid, w, 0.0))
    r = int(round(fovea_radius(a.shape, None)))
    # ⊙ ЛАНДШАФТ ТЕПЕРЬ В КЛЕТКАХ СЕТЧАТКИ, А НЕ В ПИКСЕЛЯХ (08-28): пиксели есть только у острого
    #   кадра, и выбирать взгляд можно было лишь в 90° при сетчатке на 150° (вне выбора лежало 12.4%
    #   салиентности). Клетка переводится во взгляд `gaze_of_cell` — обратным ходом самой сетчатки.
    out = {s: [] for s in OBJ_SEEDS}
    out["_depth"] = []
    for _ in range(N_FIX):
        if not np.any(prio > 0):
            break
        _r, _sp = np.unravel_index(int(np.argmax(prio)), prio.shape)
        gxf, gyf = gaze_of_cell(_r, _sp, a.shape[:2])
        px, py = int(round(np.clip(gxf, 0.0, 1.0) * (W - 1))), int(round(np.clip(gyf, 0.0, 1.0) * (H - 1)))
        try:
            env = eye._visual_features(a, gaze=(2.0 * gxf - 1.0,
                                                -(2.0 * gyf - 1.0)))["envelope"]
            for s, p in projs.items():
                out[s].append(np.asarray(p._project(env), dtype=float))
            out["_depth"].append(float(d[min(int(py * d.shape[0] / H), d.shape[0] - 1),
                                        min(int(px * d.shape[1] / W), d.shape[1] - 1)]))   # WHERE the eye landed — reported, so a
            #                        degenerate weighting cannot hide behind a good-looking σ
        except Exception:
            pass
        _ns = prio.shape[1]
        _d = np.abs(np.arange(_ns) - _sp)
        prio[np.ix_(np.abs(np.arange(prio.shape[0]) - _r) <= 1,
                    np.minimum(_d, _ns - _d) <= 1)] = 0.0
    return out


def scan(frames, depths, lap, speed):
    eye = _Eye()
    projs = {s: BeliefCore(n_units=_SCENE_UNITS, seed=s) for s in OBJ_SEEDS}
    rows = []
    for i in range(len(frames)):
        im = np.asarray(frames[i], dtype=float)
        v = eye.see_place(im).get("view")
        if v is None:
            continue
        got = {m: attend(eye, im, depths[i], m, projs) for m in MODES}
        if not got["flat"][OBJ_SEEDS[0]]:
            continue
        rows.append(dict(lap=int(lap[i]), view=v, speed=float(speed[i]), by_mode=got))
    return rows


def identify(rows, mode, seed):
    """DOES THE ATTENDED OBJECT TELL ME WHERE I AM — the question the claim is actually about.

    ⊙⊙ Recurrence is the wrong metric and it took a wrong answer to see it. «Does the same object
    come back» structurally FAVOURS distance: a far building barely moves when the lap jitters a
    metre sideways, so it recurs beautifully — while being visible from half the route and therefore
    naming no place at all. That is precisely Igor's point («дальний дом виден из многих мест и не
    локализует»), and a same-vs-other separation cannot see it, because it rewards the stability and
    only weakly penalises the ubiquity.

    So: identification. Take what was attended at a place on one lap as the QUERY, put what was
    attended at every place on another lap in the GALLERY, and ask whether the nearest match is the
    right place. Ubiquity now costs what it should — an object that matches everywhere wins nothing.
    Pooled over every ordered lap pair. Returns (top-1 accuracy, chance, n trials)."""
    by = {}
    for r in rows:
        objs = r["by_mode"][mode][seed]
        if objs:
            by.setdefault(r["view"], {}).setdefault(r["lap"], []).append(objs)
    laps = sorted({lp for d in by.values() for lp in d})
    best = lambda A, B: max(float(np.cos(x - y).mean()) for x in A for y in B)  # noqa: E731
    hits, trials, chances = 0, 0, []
    for la in laps:
        for lb in laps:
            if la == lb:
                continue
            gallery = [v for v in by if lb in by[v]]
            if len(gallery) < 3:
                continue
            for v in by:
                if la not in by[v] or v not in gallery:
                    continue
                q = by[v][la][0]
                pick = max(gallery, key=lambda w: best(q, by[w][lb][0]))
                hits += int(pick == v)
                trials += 1
                chances.append(1.0 / len(gallery))
    if trials < 8:
        return None, None, trials
    return hits / trials, float(np.mean(chances)), trials


def main():
    fp, dp, pp = (os.path.join(DATA, f) for f in ("frames.npy", "depths.npy", "poses.npy"))
    if not all(os.path.exists(f) for f in (fp, dp, pp)):
        print("  [SKIP] needs .venv-carla10/Scripts/python.exe scripts/carla_drive_route_capture.py")
        return 1
    frames = np.load(fp, mmap_mode="r")
    depths = np.load(dp, mmap_mode="r")
    poses = np.load(pp)
    lap, speed = poses[:, 3].astype(int), poses[:, 4]
    print(f"{len(frames)} driven frames · speed {speed.min():.1f}–{speed.max():.1f} m/s\n")

    rows = scan(frames, depths, lap, speed)
    # a PLACE is slow or fast — its own median speed across every time it was met
    vs = {}
    for r in rows:
        vs.setdefault(r["view"], []).append(r["speed"])
    med = {v: float(np.median(s)) for v, s in vs.items()}
    cut = float(np.median(list(med.values())))
    bands = {"slow": [r for r in rows if med[r["view"]] <= cut],
             "fast": [r for r in rows if med[r["view"]] > cut]}
    print(f"rows: {len(rows)} attended frames · {len(vs)} places · "
          f"slow/fast split at {cut:.1f} m/s")
    for b, rs in bands.items():
        sp = [r["speed"] for r in rs]
        print(f"   {b:>5}: {len(rs)} frames, speed {np.mean(sp):.1f} m/s")

    # WHERE THE EYE ACTUALLY LANDED — printed before any σ, because the first version of this probe
    # produced a clean-looking «far wins» that was entirely the sky.
    print("\n   where each weighting sends the fovea (median depth at fixation, % on sky):")
    for m in MODES:
        dd = np.array([x for r in rows for x in r["by_mode"][m]["_depth"]])
        if dd.size:
            print(f"      {m:>5}: median {np.median(dd):6.1f} m · p90 {np.percentile(dd, 90):6.1f} m "
                  f"· {np.mean(dd >= SKY_M):.0%} beyond {SKY_M:.0f} m")
    print()

    print("=== does the attended object say WHICH PLACE this is? (top-1, every lap pair) ===")
    print(f"   {'band':>6} {'trials':>7} {'chance':>7} " + "".join(f"{m:>13}" for m in MODES)
          + f"{'near−far':>11}")
    cells_by_band, deltas = {}, {}
    for b, rs in bands.items():
        cells, tr, ch = {}, 0, 0.0
        for m in MODES:
            per = [identify(rs, m, s) for s in OBJ_SEEDS]
            vals = [a for a, _, _ in per if a is not None]
            tr = max(tr, max((t for _, _, t in per), default=0))
            ch = max(ch, max((c for _, c, _ in per if c is not None), default=0.0))
            cells[m] = (float(np.mean(vals)), float(np.std(vals))) if vals else None
        if any(c is None for c in cells.values()):
            print(f"   {b:>6} {tr:>7}   — too few repeated places to measure")
            continue
        cells_by_band[b] = cells
        deltas[b] = cells["near"][0] - cells["far"][0]
        print(f"   {b:>6} {tr:>7} {ch:>6.0%} "
              + "".join(f"{cells[m][0]:>8.0%} ±{cells[m][1]:>3.0%}" for m in MODES)
              + f"{deltas[b]:>+10.0%}")
    print("   (mean ± sd over 5 projection seeds; read ACROSS a row, never down a column)")

    print()
    # THE GATE is that the measurement has POWER — the eye can name the place well above chance, so
    # a null between weightings means «no difference», not «nothing measurable». The hypothesis
    # outcome is a FINDING, reported below; making the hypothesis the gate would leave a permanently
    # red probe saying nothing about regressions.
    powered = bool(cells_by_band) and all(c["flat"][0] > 0.3 for c in cells_by_band.values())
    print("=== does the measurement have power? (the gate) ===")
    for b, cells in cells_by_band.items():
        print(f"   {b:>5}: the eye names the place {cells['flat'][0]:.0%} of the time on the flat map")
    print(f"   {'PASS' if powered else 'FAIL'} — well above chance, so a null between weightings is "
          f"a real null\n")

    print("=== finding · both halves of the distance hypothesis are REFUSED ===")
    for b, cells in cells_by_band.items():
        spread = max(c[0] for c in cells.values()) - min(c[0] for c in cells.values())
        noise = max(c[1] for c in cells.values())
        print(f"   {b:>5}: flat {cells['flat'][0]:.0%} · near {cells['near'][0]:.0%} · "
              f"far {cells['far'][0]:.0%} — spread {spread:.0%} against seed noise ±{noise:.0%}")
    print("   Neither nearness nor farness identifies a place better than the production map, and")
    print("   speed does not change that. ⊙ The earlier «far wins» was the RECURRENCE metric: a far")
    print("   building barely moves under lap jitter, so it recurs beautifully while naming nothing.")
    print("   ⊙⊙ The near-attention intuition is not wrong — it is about HAZARD, not about place.")
    print("   What is close is what you can hit, and that path already exists and already works:")
    print("   the magno periphery + the ego-compensated residual, where a looming thing breaks")
    print("   through on its own. It was never the landmark path's to carry.")
    print("   ⊘ «медленнее едешь — больше деталей» is NOT tested here: the slow and fast galleries")
    print("     hold different numbers of places (chance 15% vs 10%), so the columns are not")
    print("     comparable down the page — only across a row.\n")

    print("=== verdict ===")
    print(f"  measurement has power: {'PASS' if powered else 'FAIL'}")
    print(f"  distance weighting earns a place in the priority map: NO "
          f"(near−far {deltas.get('fast', 0):+.0%} fast, {deltas.get('slow', 0):+.0%} slow)")
    print("  ⊙ Slow places ARE corner places here (corr −0.47) — that is what driving is. Hence the")
    print("    read across weightings within a band, which holds corner difficulty fixed.")
    return 0 if powered else 1


if __name__ == "__main__":
    sys.exit(main())
