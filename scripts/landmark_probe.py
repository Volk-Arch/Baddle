"""landmark_probe — a landmark is an object AT a place, and attention is what decides which object.

Igor, on how this works at the wheel: the slower you go the more detail binds; an object in the
PERIPHERY still gets a glance and a judgement of importance; and you attend to what is NEAR, not to
a house standing somewhere over there — unless you are expecting that house as a landmark, and then
top-down wins. So the binding is not «what was in the frame», it is «what got attended».

Two claims, both testable on a route driven four times with ground-truth depth:

  1 · NEAR LOCALISES, FAR DOES NOT. A far building is visible from many places and so distinguishes
    none of them; a near one is only visible from here. If that is right, weighting the gaze by
    nearness should make the attended object RECUR at the same place, and weighting it by farness
    should not.

  2 · A LANDMARK SELF-SELECTS OVER REPEATS. Expect → look → bind → predict better is a loop, so
    landmarks cannot appear in one pass. Binding consistency should climb lap over lap.

⊙ The periphery is not excluded anywhere here: `priority_map` is a cheap read of the WHOLE frame
(contrast ⊕ colour ⊕ motion ⊕ centre) and is exactly the «glance and judge» stage. Depth only
re-weights where it sends the fovea.

Needs: .venv-carla10/Scripts/python.exe scripts/carla_route_capture.py
Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/landmark_probe.py
"""
# ⊗ Заглушка старого банка (`RetinalPhaseAdapter`) снята 08-28 вместе с ним: она создавалась и не читалась.
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from api.runtime_sensors import SensorsMixin  # noqa: E402
from process.saccade import saccade_field, gaze_of_cell  # noqa: E402

DATA = os.path.join(_ROOT, "media", "carla_route")

_REC = None


def _drive(who, i):
    """Тело `who` на записи, доведённое до кадра `i` (каналы — запись, скорость читает глаз, поправки пишет
    этаж места), ⊕ второй глаз и широкий кадр — вход глаза. ⊗ Здесь стоял `_pos` — спидометр ⊕ компас
    записи, дары судьи (сняты 09-10: тело — человек, не машина)."""
    global _REC
    if _REC is None:
        from utils.recording import Recording
        _REC = Recording(os.path.basename(DATA))
    return {"body": _REC.body_of(who, i), "right": _REC.right(i), "wide": _REC.wide(i)}



class _Eye:
    see_place = SensorsMixin.see_place
    _place_moment = SensorsMixin._place_moment    # 09-11: половина `see_place` после шага мира
    # ⊙ этаж места 09-09: яма из раскладок с файлом в одометрии тела; событие кадра — у шага мира
    _places_core = SensorsMixin._places_core
    _place_proj = SensorsMixin._place_proj
    _place_index = SensorsMixin._place_index
    _place_phases = SensorsMixin._place_phases
    _place_publish = SensorsMixin._place_publish
    _world_step = SensorsMixin._world_step
    _inner_field = SensorsMixin._inner_field
    _eye_frame = SensorsMixin._eye_frame

    def __init__(self):
        from core.belief_core import BeliefCore as _BC

        class _Sub:
            pass
        self.substrate = _Sub()                  # общее ядро — сюда садятся узлы мест и рёбра «что за чем»
        self.substrate.belief_core = _BC()
    _scene_layout = SensorsMixin._scene_layout
    what_is_ahead = SensorsMixin.what_is_ahead
    _place_expects = SensorsMixin._place_expects   # no episodes on a bare eye → (None, 0.0), no store needed
    _place_concepts = SensorsMixin._place_concepts
    _place_name = SensorsMixin._place_name
    _place_address = SensorsMixin._place_address
    _ahead_gaze = SensorsMixin._ahead_gaze


def _u(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def attend(eye, frame, depth, mode, bias=None):
    """Where the gaze lands and what it finds — the production priority map, re-weighted by depth.

    `mode`: 'flat' (no depth) · 'near' (nearness wins) · 'far' (the distant thing wins)."""
    pm = np.asarray(saccade_field(np.asarray(frame, dtype=float)), dtype=float)
    H, W = pm.shape
    d = np.asarray(depth, dtype=float)
    if d.shape != pm.shape:
        yi = (np.linspace(0, d.shape[0] - 1, H)).astype(int)
        xi = (np.linspace(0, d.shape[1] - 1, W)).astype(int)
        d = d[np.ix_(yi, xi)]
    if mode == "near":
        pm = pm * (1.0 / np.maximum(d, 1.0))          # what is close is what matters when moving
    elif mode == "far":
        pm = pm * np.minimum(d, 200.0)
    if bias is not None:                              # the EXPECTATION pulls the gaze — same shape
        bx, by, bstr = bias                           # `saccade` applies, so the probe tests the loop
        yy, xx = np.mgrid[0:H, 0:W]
        pm = pm * (1.0 + max(0.0, bstr) * np.exp(
            -(((yy - by * H) / (H * 0.3)) ** 2 + ((xx - bx * W) / (W * 0.3)) ** 2)))
    y, x = divmod(int(np.argmax(pm)), W)
    r = int(0.22 * min(H, W))
    crop = np.asarray(frame, dtype=float)[max(0, y - r):y + r, max(0, x - r):x + r]
    if crop.size == 0:
        return None, None, None
    feat = _u(np.abs(np.asarray(eye._cortical_visual_adapter.encode_local(crop, grid=4))))
    return (x / W, y / H), feat, float(np.median(d[max(0, y - r):y + r, max(0, x - r):x + r]))


def main():
    fp = os.path.join(DATA, "frames.npy")
    dp = os.path.join(DATA, "depths.npy")
    pp = os.path.join(DATA, "poses.npy")
    if not all(os.path.exists(f) for f in (fp, dp, pp)):
        print("  [SKIP] needs a route capture WITH depth — rerun scripts/carla_route_capture.py")
        return 1
    frames = np.load(fp, mmap_mode="r")
    depths = np.load(dp, mmap_mode="r")
    poses = np.load(pp)
    lap = poses[:, 3].astype(int)
    laps = sorted(set(lap.tolist()))
    print(f"{len(frames)} frames · {len(laps)} laps · depth {depths.shape[1]}×{depths.shape[2]}\n")

    results = {}
    for mode in ("flat", "near", "far"):
        eye = _Eye()
        seen = []
        for i in range(len(frames)):
            im = np.asarray(frames[i], dtype=float)
            r = eye.see_place(im, **_drive(eye, i))
            v = r.get("view")
            if not v:
                continue
            pos, feat, dist = attend(eye, im, depths[i], mode)
            if feat is None:
                continue
            seen.append((i, int(lap[i]), v, feat, dist))
        by = {}
        for i, lp, v, f, dist in seen:
            by.setdefault(v, {}).setdefault(lp, []).append((f, dist))
        both = [v for v, d in by.items() if len(d) >= 2]
        same, diff, dists = [], [], []
        for v in both:
            ls = sorted(by[v])
            a = by[v][ls[0]][0][0]
            b = by[v][ls[1]][0][0]
            same.append(float(a @ b))
            dists.append(by[v][ls[0]][0][1])
        for a in both[:40]:
            for b in both[:40]:
                if a != b:
                    diff.append(float(by[a][sorted(by[a])[0]][0][0]
                                      @ by[b][sorted(by[b])[1]][0][0]))
        if not same or not diff:
            continue
        same, diff = np.array(same), np.array(diff)
        pooled = float(np.sqrt((same.var() + diff.var()) / 2)) or 1e-9
        results[mode] = ((same.mean() - diff.mean()) / pooled, float(np.median(dists)),
                         len(both), same.mean(), diff.mean())

    print("=== 1 · does the attended object RECUR at the same place? ===")
    print(f"   {'gaze weighting':>16} {'places':>7} {'same':>7} {'other':>7} {'separation':>11} "
          f"{'median dist':>12}")
    for mode, label in (("flat", "no depth"), ("near", "nearness wins"), ("far", "farness wins")):
        if mode not in results:
            continue
        sep, md, nb, sm, df = results[mode]
        print(f"   {label:>16} {nb:>7} {sm:>7.3f} {df:>7.3f} {sep:>10.2f}σ {md:>10.1f} m")
    s1 = ("near" in results and "far" in results
          and results["near"][0] > results["far"][0]
          and results["near"][0] > results["flat"][0])
    print(f"   {'PASS' if s1 else 'FAIL'} — attending what is NEAR gives an object that comes back; "
          f"attending the distant thing does not")

    print("\n=== 2 · does the binding firm up over repeats, once the loop is CLOSED? ===")
    print("   expect → look → bind: `_ahead_gaze` pulls the fovea toward what the predicted place")
    print("   should show, instead of the gaze being re-chosen bottom-up on every single pass")
    trends = {}
    for closed in (False, True):
        eye = _Eye()
        seen = []
        for i in range(len(frames)):
            im = np.asarray(frames[i], dtype=float)
            r = eye.see_place(im, **_drive(eye, i))
            if not r.get("view"):
                continue
            g = eye._ahead_gaze(im) if closed else None
            pos, feat, dist = attend(eye, im, depths[i], "near", bias=g)
            if feat is not None:
                seen.append((int(lap[i]), r["view"], feat))
        by = {}
        for lp, v, f in seen:
            by.setdefault(v, {}).setdefault(lp, []).append(f)
        trend = []
        for a, b in zip(laps, laps[1:]):
            vs = [v for v, d in by.items() if a in d and b in d]
            if vs:
                trend.append(float(np.mean([by[v][a][0] @ by[v][b][0] for v in vs])))
        trends["closed" if closed else "open"] = trend
        label = "loop CLOSED" if closed else "open (today)"
        print(f"   {label:>14}: " + " → ".join(f"{t:.3f}" for t in trend))
    o, c = trends.get("open", []), trends.get("closed", [])
    s2 = len(c) >= 2 and c[-1] > c[0]
    print(f"   {'PASS' if s2 else 'FAIL'} — with the loop closed the same place returns the same "
          f"object more reliably as the route repeats")

    print("\n=== verdict ===")
    print(f"  near beats far: {'PASS' if s1 else 'FAIL'} · binding firms up: {'PASS' if s2 else 'FAIL'}")
    print("  ⊙ Both claims were made about DRIVING, and this route is teleported at a fixed step —")
    print("    no speed to vary, no reason for the eye to dwell, no braking into a corner. What is")
    print("    measured here is the WIRING; the behaviour it exists to produce needs a real drive.")
    return 0 if (s1 and s2) else 1


if __name__ == "__main__":
    sys.exit(main())
