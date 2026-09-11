"""ahead_probe — what the road holds around the corner, as CONTENT and at a STRETCH's grain.

The roadmap asks for the world behind the bend to come back as OBJECTS — an expanded chunk — and not
as a number about danger, on the grounds that knowledge serves an action and an action needs to know
WHAT, not HOW BAD. That part needed nothing new: places are laid along a route by `see_place`, what
follows what is a Hebbian COUNT between them, and «what is there» is that chunk expanded to what it
was built from.

⊙⊙ THE GRAIN CHANGED, and that is what this now measures. A succession over VIEWS was the wrong
step: views are near-duplicates of their neighbours by construction — recognised again 79% of the
time and confused with the next one at 0.86 — so the prediction had to be right about a thing that is
barely distinct from its neighbour. A STRETCH of road (the rung above a place, folded when enough
world has changed) is recognised 94-100% and sits nearly orthogonal to the other stretches. One step
is then «едешь десять минут, потом направо» instead of the next thirteen metres.

⊘ NO METRES, in the gate or the report — the substrate has none (Igor). A stretch's extent is given
in its own TICKS, the currency it actually keeps.

Learn on the earlier laps, ask on the last, and score against a control that matters more than it
looks, because a route driven one way rewards any forward guess: the same walk with a RANDOM stretch.

Needs: .venv-carla10/Scripts/python.exe scripts/carla_route_capture.py
Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ahead_probe.py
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
    """The live methods, on production adapters — the wiring is what is under test."""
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
    what_is_ahead = SensorsMixin.what_is_ahead
    _place_expects = SensorsMixin._place_expects   # no episodes on a bare eye → (None, 0.0), no store needed
    _place_concepts = SensorsMixin._place_concepts
    _place_name = SensorsMixin._place_name
    _place_address = SensorsMixin._place_address
    _scene_layout = SensorsMixin._scene_layout


def main():
    fp, pp = os.path.join(DATA, "frames.npy"), os.path.join(DATA, "poses.npy")
    if not (os.path.exists(fp) and os.path.exists(pp)):
        print("  [SKIP] no route capture — run scripts/carla_route_capture.py on .venv-carla10")
        return 1
    frames, poses = np.load(fp, mmap_mode="r"), np.load(pp)
    lap = poses[:, 3].astype(int)
    laps = sorted(set(lap.tolist()))
    eye = _Eye()

    # ── the earlier laps teach, and every question on the last one is asked of the LIVE method ──
    asked, walked = [], []
    for i in range(len(frames)):
        r = eye.see_place(np.asarray(frames[i], dtype=float), **_drive(eye, i))
        s = r.get("stretch")
        if not s:
            continue
        walked.append((int(i), s))
        if lap[i] == laps[-1]:
            asked.append((int(i), s, {n: eye.what_is_ahead(steps=n) for n in (1, 2, 3)}))
    n_str = eye._places_core().n_wells                  # перегон и есть место между событиями (09-09)
    n_edges = sum(1 for k in eye.substrate.belief_core._durable_edges if k[0].startswith("место:"))
    spans = [float(x) for x in eye._places_core().extent if x > 0]
    print(f"{n_str} stretches, {n_edges} succession counts learned while driving · "
          f"{len(asked)} questions asked on the last lap\n")
    if len(asked) < 5 or n_str < 3:
        print("  [SKIP] too few stretches on the asking lap to score")
        return 1

    # what ACTUALLY came next, in stretch-steps (a stretch still being held is not a step)
    chain = [(i, s) for k, (i, s) in enumerate(walked) if k == 0 or s != walked[k - 1][1]]
    idx = {i: k for k, (i, _) in enumerate(chain)}
    step_ticks = float(np.median([chain[k + 1][0] - chain[k][0] for k in range(len(chain) - 1)])
                       if len(chain) > 1 else 0.0)
    rng = np.random.default_rng(0)
    keys = list(segs.durables_at(True)) or [None]

    print(f"{'steps':>6} {'looks ahead':>12} {'right stretch':>15} {'random':>8}")
    rows = []
    for n in (1, 2, 3):
        hit = rnd = tot = 0
        for i, _s, preds in asked:
            k = idx.get(i)
            if k is None or k + n >= len(chain):
                continue
            a_s = chain[k + n][1]
            p = preds[n].get("stretch")
            if p is None:
                continue
            tot += 1
            hit += int(p == a_s)
            # the control has to be ESTIMATED, not sampled once — on a few dozen trials a single
            # draw lands by luck and turns into a «baseline» that eats the result
            rnd += float(np.mean([rng.choice(keys) == a_s for _ in range(200)]))
        if tot:
            rows.append((n, tot, hit / tot, rnd / tot))
            print(f"{n:>6} {n * step_ticks:>11.0f} {100*hit/tot:>14.0f}% {100*rnd/tot:>7.0f}%")

    good = [r for r in rows if r[2] > max(0.3, 3 * r[3])]
    s1 = bool(good)
    if good:
        print("\n   holds out to " + str(max(r[0] for r in good)) + " stretch-steps — "
              + " · ".join(f"{r[0]}: {100*r[2]:.0f}%" for r in good))
    print(f"   {'PASS' if s1 else 'FAIL'} — the right stretch is named far above a random one\n")

    # ── the content, which is the point of the exercise ──
    sample = next((p[1].get("members") for _, _, p in asked if p[1].get("members")), [])
    named = next((p[1].get("expect") for _, _, p in asked if p[1].get("expect")), None)
    print(f"   what «around the corner» RETURNS: a stretch of {len(sample)} places "
          f"({np.asarray(sample[0]).size if sample else 0}-d each)"
          + (f", holding «{named}»" if named else ", nothing named in it yet"))
    print("   — the thing itself, ready to ride into feed_visual_field(expect=…) as a prior or to be")
    print("   compared against what arrives as prediction error. Not a scalar about danger.")
    print(f"   a stretch spans {(np.median(spans) if spans else float('nan')):.2f} of the substrate's "
          f"own change and about {step_ticks:.0f} looks — its extent, in its own currency.")

    print("\n=== verdict ===")
    print(f"  {'PASS' if s1 else 'FAIL'} — the road ahead comes back as content, at the grain a route "
          f"is actually made of")
    print("  ⊙ The step is a STRETCH, not a view: a view is recognised again 79% of the time and")
    print("    confuses with its neighbour; a stretch 94-100% and stands apart from the others.")
    return 0 if s1 else 1


if __name__ == "__main__":
    sys.exit(main())
