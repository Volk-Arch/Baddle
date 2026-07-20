"""episode_bind_probe — §4 of the vision pipeline: does (place ⊕ object) become an EPISODE that
FIRMS WITH REPETITION, in the organ that exists for exactly that?

The claim (docs/vision-pipeline.ru.md §4): a landmark is neither a view nor an object — it is an
episode binding both, and the binding organ already exists. PhaseMemory's merge-on-add IS «крепнет
повторами»: the same pair met again scores above the organ's own bar, blends, and takes weight +=1.
Nothing new is built here — the two branches already run on every frame and simply never met.

The episode signature is concat(place attractor phases, attended-object phases), so the 0.85 merge
bar structurally demands BOTH halves agree: the place half alone tops out at 0.5 of the mean.

⊙ The eye attends the way it actually attends — `saccade`, three fixations, inhibition-of-return.
A frame therefore lays up to three CANDIDATE episodes and a landmark has to be only AMONG them;
which one is the landmark is not decided here, it SELF-SELECTS by being the pair that recurs, and
the selection mechanism is merge weight. ⚠ This is the whole finding of the first version of this
probe, which took a single argmax instead and measured 0.46σ where the real eye gets 1.90σ — the
brittleness was the probe's, not the substrate's.

  1 · Report: episodes firm across laps at all — snapshots fed by ≥2 laps, and weight accumulating.
  2 · THE GATE — the episode UNFOLDS on a held-out lap: «what stands here», recalled from the place's
      strongest surviving episode, lands nearer what is actually attended there than elsewhere; and
      a control that shuffles WHICH object was attended at WHICH frame cannot do it.
  3 · Report: do the survivors COVER the corners? The place-only portrait frays exactly at decision
      points (12% against an expected 30%) — closing that is why §4 exists.

⚠ Counting cross-lap snapshots is NOT the test and was the first version's mistake: the count rewards
promiscuous merging, so the shuffled control beat the real data on it (103 against 74) while being
unable to unfold anything. A metric has to be able to answer its own question.

Needs: media/carla_route (scripts/carla_route_capture.py — 4 laps + depth + poses).
Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/episode_bind_probe.py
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
from core.phase_memory import PhaseMemory  # noqa: E402
from process.saccade import saccade  # noqa: E402

DATA = os.path.join(_ROOT, "media", "carla_route")
# The object pathway's own projector — its own organ, its own seed. SWEPT, not chosen: the place
# memory's own headline swung 2.4–6.7 m across projection seeds, so a single draw of a random
# projection is one roll of a die and reporting it alone is how a marginal result gets believed.
OBJ_SEEDS = (7, 11, 23, 42, 101)
N_FIX = 3             # what `feed_visual_field` actually runs


class _Eye:
    see_place = SensorsMixin.see_place
    _scene_layout = SensorsMixin._scene_layout
    _visual_features = SensorsMixin._visual_features

    def __init__(self):
        from adapters.phase_visual import RetinalPhaseAdapter
        from adapters.phase_chromatic import ChromaticPhaseAdapter
        self._cortical_visual_adapter = RetinalPhaseAdapter()
        self._cortical_chromatic_adapter = ChromaticPhaseAdapter()


def scan(frames, depths, lap):
    """ONE pass of the eye over the capture → per-frame rows, projected under EVERY seed at once
    (the Gabor pass is the cost; a projection is a matmul, so the sweep is nearly free). The place
    half is the view's durable prototype AT THAT MOMENT — it keeps accreting, so copy it."""
    eye = _Eye()
    projs = {s: BeliefCore(n_units=_SCENE_UNITS, seed=s) for s in OBJ_SEEDS}
    rows = []
    for i in range(len(frames)):
        im = np.asarray(frames[i], dtype=float)
        v = eye.see_place(im).get("view")
        if v is None:
            continue
        objs = {s: [] for s in OBJ_SEEDS}

        def foveate(crop):
            try:
                f = eye._visual_features(crop)
                for s, p in projs.items():
                    objs[s].append(np.asarray(p._project(f["envelope"]), dtype=float))
                return None, 0.0, f
            except Exception:
                return None, 0.0, None
        try:
            saccade(im, foveate, n_fixations=N_FIX, prev=None, bias=None)
        except Exception:
            pass
        if not objs[OBJ_SEEDS[0]]:
            continue
        rows.append(dict(i=i, lap=int(lap[i]), view=v, by_seed=objs,
                         place=np.asarray(eye._scene_views._durable_chunks[v][0], dtype=float).copy()))
    return rows


def at_seed(rows, seed):
    return [dict(r, objs=r["by_seed"][seed]) for r in rows]


def bind(rows):
    """Feed every (place ⊕ attended object) candidate through the REAL organ — PhaseMemory.add with
    its own 0.85 bar, untexted so merge is eligible. Returns a journal: snapshot → who fed it."""
    mem = PhaseMemory()
    journal = {}
    for r in rows:
        for k, o in enumerate(r["objs"]):
            ts = float(r["i"]) + k * 1e-3
            mem.add(np.concatenate([r["place"], o]), ts=ts,
                    context={"view": r["view"], "lap": r["lap"]}, merge=True)
            snap = next(s for s in reversed(mem._snapshots) if s.ts == ts)
            j = journal.setdefault(id(snap), {"snap": snap, "laps": set(), "frames": [], "views": set()})
            j["laps"].add(r["lap"])
            j["frames"].append(r["i"])
            j["views"].add(r["view"])
    return mem, journal


def cross_lap(journal):
    return [j for j in journal.values() if len(j["laps"]) >= 2]


def unfold(train, test, rng):
    """THE measurement — ask each held-out frame's place what stands there, and score the answer.

    A place's answer is the object half of its strongest single-view cross-lap episode. It is scored
    against what the eye actually attended at that frame (the landmark only has to be AMONG the three
    fixations — the same rule that laid the episode) versus what it attends at other places.
    Returns (separation σ, n asked, n places)."""
    cross = cross_lap(bind(train)[1])
    best = {}
    for j in cross:
        if len(j["views"]) == 1:
            v = next(iter(j["views"]))
            if v not in best or j["snap"].weight > best[v]["snap"].weight:
                best[v] = j
    hit = lambda pred, row: max(float(np.cos(pred - o).mean()) for o in row["objs"])  # noqa: E731
    true, other = [], []
    for r in test:
        j = best.get(r["view"])
        if j is None:
            continue
        pred = j["snap"].phases[_SCENE_UNITS:]
        true.append(hit(pred, r))
        rest = [t for t in test if t["view"] != r["view"]]
        if rest:
            pick = (rest if len(rest) <= 8
                    else [rest[k] for k in rng.choice(len(rest), 8, replace=False)])
            other.extend(hit(pred, t) for t in pick)
    if not true or not other:
        return None, 0, len(best)
    a, b = np.array(true), np.array(other)
    pooled = float(np.sqrt((a.var() + b.var()) / 2)) or 1e-9
    return (a.mean() - b.mean()) / pooled, len(a), len(best)


def shuffled(train, rng):
    """Break the place↔object correspondence, keep both marginals: each frame keeps three attended
    objects, but they are drawn from elsewhere on the route."""
    flat = [o for r in train for o in r["objs"]]
    it = iter(rng.permutation(len(flat)))
    return [dict(r, objs=[flat[next(it)] for _ in r["objs"]]) for r in train]


def main():
    fp, dp, pp = (os.path.join(DATA, f) for f in ("frames.npy", "depths.npy", "poses.npy"))
    if not all(os.path.exists(f) for f in (fp, dp, pp)):
        print("  [SKIP] needs a route capture WITH depth — rerun scripts/carla_route_capture.py")
        return 1
    frames = np.load(fp, mmap_mode="r")
    depths = np.load(dp, mmap_mode="r")
    poses = np.load(pp)
    lap = poses[:, 3].astype(int)
    laps = sorted(set(lap.tolist()))
    test_lap = laps[-1]
    print(f"{len(frames)} frames · laps {laps} (episodes learn on {laps[:-1]}, unfold asked on {test_lap})\n")

    rows = scan(frames, depths, lap)
    train = [r for r in rows if r["lap"] != test_lap]
    test = [r for r in rows if r["lap"] == test_lap]
    print(f"rows: {len(rows)} attended frames × {N_FIX} fixations · {len(train)} train · "
          f"{len(test)} held-out\n")

    # ═══ 1 · report: do episodes firm across laps at all? ═══
    mem, journal = bind(at_seed(train, OBJ_SEEDS[0]))
    cross = cross_lap(journal)
    print(f"=== 1 · episodes that firmed across laps (report, seed {OBJ_SEEDS[0]}) ===")
    print(f"   {len(mem)} episodes laid · {len(cross)} CROSS-LAP")
    if cross:
        w = sorted((j["snap"].weight for j in cross), reverse=True)
        print(f"   cross-lap weights: max {w[0]:.0f} · median {w[len(w) // 2]:.0f} · "
              f"{sum(1 for j in cross if len(j['views']) == 1)}/{len(cross)} kept a single view")
    print("   ⊙ a COUNT is not evidence — promiscuous merging inflates it. The gate is below.\n")

    # ═══ 2 · THE GATE — the episode unfolds, and a shuffled binding cannot. Every seed. ═══
    print("=== 2 · the episode unfolds: place → its object, on the held-out lap ===")
    print(f"   {'seed':>6} {'places':>7} {'asked':>6} {'real':>8} {'shuffled':>16}")
    reals, margins = [], []
    for s in OBJ_SEEDS:
        tr, te = at_seed(train, s), at_seed(test, s)
        sep, n_asked, n_places = unfold(tr, te, np.random.default_rng(1))
        if sep is None:
            print(f"   {s:>6} {n_places:>7} {n_asked:>6}   — nothing askable")
            continue
        nulls = [unfold(shuffled(tr, np.random.default_rng(100 + k)), te,
                        np.random.default_rng(1))[0] for k in range(5)]
        nulls = [x for x in nulls if x is not None]
        nm = float(np.mean(nulls)) if nulls else 0.0
        ns = float(np.std(nulls)) if nulls else 0.0
        reals.append(sep)
        margins.append(sep - (nm + 2 * max(ns, 1e-9)))
        print(f"   {s:>6} {n_places:>7} {n_asked:>6} {sep:>7.2f}σ {nm:>9.2f} ± {ns:.2f}σ")
    s2 = False
    if reals:
        won = sum(1 for m in margins if m > 0)
        print(f"\n   real across seeds: {np.mean(reals):.2f} ± {np.std(reals):.2f}σ "
              f"(min {min(reals):.2f}, max {max(reals):.2f})")
        print(f"   beats its own shuffled control in {won}/{len(reals)} seeds")
        s2 = np.mean(reals) >= 0.5 and won >= (len(reals) + 1) // 2
        print(f"   {'PASS' if s2 else 'FAIL'} — the surviving episode answers «что здесь стоит», "
              f"and it is the PAIR that carries it\n")

    # ═══ 3 · report: do the survivors COVER the corners? (the place-only portrait frays there) ═══
    yaw = poses[:, 2]
    dyaw = np.abs(((np.diff(yaw) + 180.0) % 360.0) - 180.0)
    dyaw = np.convolve(dyaw, np.ones(5) / 5.0, mode="same")
    # substrate-relative, not a hand-set degree bar: a corner is a turn-rate OUTLIER against this
    # route's own spread (a fixed 1.0°/frame called 87% of a waypoint-teleported route a corner)
    bar = float(dyaw.mean() + dyaw.std())
    corner = np.zeros(len(poses), dtype=bool)
    corner[1:] = dyaw > bar
    ep_frames = sorted({f for j in cross for f in j["frames"]})
    near = np.zeros(len(poses), dtype=bool)
    for f in ep_frames:
        near[max(0, f - 5):f + 6] = True
    cov_c = float(near[corner].mean()) if corner.any() else 0.0
    cov_s = float(near[~corner].mean()) if (~corner).any() else 0.0
    print("=== 3 · corner coverage (report) ===")
    print(f"   corners: {int(corner.sum())}/{len(poses)} frames ({corner.mean():.0%}), "
          f"bar = mean+σ of turn rate = {bar:.2f}°/frame")
    print(f"   a cross-lap episode within ±5 frames: corners {cov_c:.0%} · straights {cov_s:.0%}")
    print("   (views alone sat at 12% on corners against an expected 30% — the fray hole)\n")

    print("=== verdict ===")
    print(f"  episode unfolds place→object, and the pair carries it: {'PASS' if s2 else 'FAIL'}")
    print("  ⊙ The episode lives in the HIPPOCAMPUS — neither branch was touched, and nothing was")
    print("    built: the merge that firms it is the store's own. The felt third of (место ⊕ объект")
    print("    ⊕ состояние) needs a live drive with speed; this binds the two halves teleport has.")
    return 0 if s2 else 1


if __name__ == "__main__":
    sys.exit(main())
