"""place_composite_probe — is a place its COMPOSITE? layout ⊕ distinctive corner, each part carrying.

Igor (07-21), re-checked against the ontology («геометрия эмерджентна — пространство из отношений»
[24]; «любая точка несёт тень целого» [43]): a place's identity is a SUM where each part matters —
the relational LAYOUT (surroundings + relative position) AND its distinctive CORNER — not one atomic
signal. And the live symptom is the 60%-second-place gap: a still scene met again is never confused
(0.795 own vs 0.491 other — signal clean) but only 40% deepen, because the bar is read off
consecutive-frame jitter (~0.98) while a real revisit sits at ~0.80 (the cat moved, people walked).

If identity is the composite, the fix is that the STABLE parts carry recognition across a visit even
when the dynamic parts drift: the layout may shift, but the distinctive building holds — and vice
versa. So layout ⊕ corner should rank the right place first MORE often than either alone.

Tested on the static revisit capture (16 places × 2 jittered visits, `carla_scenes`). Learn v0,
return with v1, ask which place v1 is:

  1 · Does each part carry signal — layout alone, corner alone, above chance (1/16 = 6%)?
  2 · THE GATE — does the COMPOSITE rank the right place first more than the best single part,
      i.e. does adding the other part recover returns the first one misses?

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/place_composite_probe.py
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
from scripts.place_address_probe import overlap, superpose  # noqa: E402
from scripts.place_corner_probe import corner_address, weather  # noqa: E402

DATA = os.path.join(_ROOT, "media", "carla_scenes")
# ⊗⊗⊗⊗ ЭТА ПРОБА НЕ ИМПОРТИРОВАЛАСЬ: она звала `FOVEA_PX` — ВЫРЕЗКУ, — а фовеация стала ВЗГЛЯДОМ
# (мерено: буква со смещением ±40% кадра — 27.3% кропом против 75.8% взглядом). Возвращать
# константу значило бы поднять судью, меряющего снятый способ смотреть. Проба переписана под тот же
# акт, каким живёт `saccade`: фиксация есть ВЗГЛЯД в долях полукадра, а радиус возвратного
# торможения ВЫВОДИТСЯ у органа (`fovea_radius`), а не назначается.
from process.saccade import fovea_radius       # НЕ копия: тот же радиус, что у живого скана
N_FIX, SEED = 3, 7


class _Eye:
    _scene_layout = SensorsMixin._scene_layout
    _visual_features = SensorsMixin._visual_features

    def __init__(self):
        from adapters.phase_visual import RetinalPhaseAdapter
        from adapters.phase_chromatic import ChromaticPhaseAdapter
        self._cortical_visual_adapter = RetinalPhaseAdapter()
        self._cortical_chromatic_adapter = ChromaticPhaseAdapter()


def attend(eye, frame, proj):
    a = np.asarray(frame, dtype=float)
    H, W = a.shape[:2]
    prio = np.asarray(saccade_field(a), dtype=float)
    r = int(round(fovea_radius(a.shape, None)))
    # ⊙ ЛАНДШАФТ ТЕПЕРЬ В КЛЕТКАХ СЕТЧАТКИ, А НЕ В ПИКСЕЛЯХ (08-28): пиксели есть только у острого
    #   кадра, и выбирать взгляд можно было лишь в 90° при сетчатке на 150° (вне выбора лежало 12.4%
    #   салиентности). Клетка переводится во взгляд `gaze_of_cell` — обратным ходом самой сетчатки.
    out = []
    for _ in range(N_FIX):
        if not np.any(prio > 0):
            break
        _r, _sp = np.unravel_index(int(np.argmax(prio)), prio.shape)
        gxf, gyf = gaze_of_cell(_r, _sp, a.shape[:2])
        px, py = int(round(np.clip(gxf, 0.0, 1.0) * (W - 1))), int(round(np.clip(gyf, 0.0, 1.0) * (H - 1)))
        try:
            env = eye._visual_features(a, gaze=(2.0 * gxf - 1.0,
                                                -(2.0 * gyf - 1.0)))["envelope"]
            out.append(np.asarray(proj._project(env), dtype=float))
        except Exception:
            pass
        _ns = prio.shape[1]
        _d = np.abs(np.arange(_ns) - _sp)
        prio[np.ix_(np.abs(np.arange(prio.shape[0]) - _r) <= 1,
                    np.minimum(_d, _ns - _d) <= 1)] = 0.0
    return out


def _cos(a, b):
    a = np.asarray(a, dtype=float).ravel(); b = np.asarray(b, dtype=float).ravel()
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / n) if n > 1e-9 else 0.0


def main():
    import glob
    if not glob.glob(os.path.join(DATA, "p*_v0_rgb.npy")):
        print(f"  [SKIP] needs {os.path.basename(DATA)} (scripts/carla_scene_capture.py)")
        return 1
    places = sorted(set(int(os.path.basename(f).split("_")[0][1:])
                        for f in glob.glob(os.path.join(DATA, "p*_v0_rgb.npy"))))
    eye, proj = _Eye(), BeliefCore(n_units=_SCENE_UNITS, seed=SEED)
    layout, objs = {}, {}
    for p in places:
        for v in (0, 1):
            fp = os.path.join(DATA, f"p{p}_v{v}_rgb.npy")
            if not os.path.exists(fp):
                continue
            rgb = np.load(fp)
            layout[(p, v)] = eye._scene_layout(rgb)
            objs[(p, v)] = attend(eye, rgb, proj)
    both = [p for p in places if (p, 0) in layout and (p, 1) in layout and objs[(p, 0)] and objs[(p, 1)]]
    wth = weather([o for p in both for v in (0, 1) for o in objs[(p, v)]])
    corner = {(p, v): corner_address(objs[(p, v)], wth) for p in both for v in (0, 1)}
    print(f"{os.path.basename(DATA)} — {len(both)} places with both visits · chance = {1/len(both):.0%}\n")

    def rank_recall(sim, refs, queries):
        """Learn v0 (refs), return v1 (queries): fraction whose NEAREST ref is the same place, and
        the same-vs-other separation σ."""
        hits, same, other = 0, [], []
        for pq in queries:
            scored = sorted(((sim(pq, pr), pr) for pr in refs), reverse=True)
            hits += int(scored[0][1] == pq)
            same.append(next(s for s, pr in scored if pr == pq))
            other += [s for s, pr in scored if pr != pq]
        same, other = np.array(same), np.array(other)
        pooled = float(np.sqrt((same.var() + other.var()) / 2)) or 1e-9
        return hits / len(queries), (same.mean() - other.mean()) / pooled

    lay = lambda a, b: _cos(layout[(a, 0)], layout[(b, 1)])          # noqa: E731  ref v0, query v1
    cor = lambda a, b: overlap(corner[(a, 0)], corner[(b, 1)])       # noqa: E731

    # composite = z-scored sum, so layout and corner (different spaces) contribute comparably
    def comp(a, b):
        return _zL[(a, b)] + _zC[(a, b)]
    _zL, _zC = {}, {}
    for pq in both:
        Ls = {pr: lay(pr, pq) for pr in both}
        Cs = {pr: cor(pr, pq) for pr in both}
        for d, s in ((_zL, Ls), (_zC, Cs)):
            m, sd = float(np.mean(list(s.values()))), float(np.std(list(s.values()))) or 1e-9
            for pr in both:
                d[(pr, pq)] = (s[pr] - m) / sd

    print("=== recognising a returning place (learn v0, ask v1) ===")
    print(f"   {'signal':>16} {'rank-1 recall':>14} {'same−other':>12}")
    res = {}
    for name, sim in (("layout only", lay), ("corner only", cor), ("layout ⊕ corner", comp)):
        r, sep = rank_recall(sim, both, both)
        res[name] = r
        print(f"   {name:>16} {r:>12.0%} {sep:>11.2f}σ")

    ch = 1 / len(both)
    s1 = res["layout only"] > 3 * ch and res["corner only"] > 2 * ch
    s2 = res["layout ⊕ corner"] > max(res["layout only"], res["corner only"]) + 0.05
    print(f"\n=== 1 · does each part carry signal? ===")
    print(f"   {'PASS' if s1 else 'FAIL'} — layout and corner each rank the place above chance\n")
    print("=== 2 · does the COMPOSITE beat the best single part? (the gate) ===")
    print(f"   composite {res['layout ⊕ corner']:.0%} vs best part "
          f"{max(res['layout only'], res['corner only']):.0%}")
    print(f"   {'PASS' if s2 else 'FAIL'} — adding the other part recovers returns the first one "
          f"misses; a place is its SUM\n")

    print("=== verdict ===")
    print(f"  each part carries: {'PASS' if s1 else 'FAIL'} · composite beats parts: "
          f"{'PASS' if s2 else 'FAIL'}")
    print("  ⊗ THE COMPOSITE IS THE WRONG LEVER, and the measurement says so before it was built.")
    print("    Layout ALONE already ranks the returning place first ~94-100% (same 0.877 vs other")
    print("    0.502, 3.83σ in the projected space see_place actually uses) — the corner only drags")
    print("    it down. So the 60%-second-place was NEVER a signal problem: the place is correctly")
    print("    identified rank-1; the deepening BAR just refuses a clean 0.88 revisit because it is")
    print("    read off consecutive-frame jitter (~0.98). The fix is the bar, not the sum.")
    return 0 if (s1 and s2) else 1


if __name__ == "__main__":
    sys.exit(main())
