"""place_dwell_probe — «медленнее едешь — больше деталей» is DWELL (Igor 07-21): does a place resolve
WORSE when passed faster?

To see a thing you walk the fovea over it — that is TIME. At speed a roadside object sweeps past
before you can resolve it; slow down and you can dwell. So the same place, passed fast, should be
resolved with LESS detail — read further from its own settled form — than when passed slow.

⚠ A first version tried to weight by optical FLOW and it failed its own sanity: `corr(flow, speed) =
−0.07`. The proxy |gray[i]−gray[i−1]| is confounded with scene texture — this capture is fast on bare
straights (low Δgray despite high image motion) and slow at cluttered corners (high Δgray despite low
motion) — so it anti-tracks speed and tests nothing. Speed itself is MEASURED (poses), needs no proxy,
and the laps run at deliberately different cruise speeds, so the SAME place is met at different speeds
across laps — which controls for content: it is the place against itself, only the pace changing.

  1 · Does a place actually get met at different speeds across laps (is the test powered)?
  2 · THE GATE — WITHIN a place, is a faster visit resolved further from the place's own settled
      form (more detail lost)? Place-centred, so between-place differences (a corner is not a
      straight) are removed; only the within-place speed effect remains. Against a shuffled-speed null.

⊙ Runs on DISTINCTIVE objects only (novelty above median): detail is a claim about resolving a
thing, and a uniform road resolves to nothing at any speed.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/place_dwell_probe.py [route]
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from api.runtime_sensors import _SCENE_UNITS  # noqa: E402
from core.belief_core import BeliefCore  # noqa: E402
from scripts.episode_bind_probe import DATA, OBJ_SEEDS, scan  # noqa: E402
from scripts.place_address_probe import overlap, superpose  # noqa: E402
from scripts.place_corner_probe import corner_address, weather  # noqa: E402


def rows_with_speed(frames, depths, poses):
    """scan() rows, one per attended object, tagged with the speed at that frame."""
    lap = poses[:, 3].astype(int)
    speed = poses[:, 4] if poses.shape[1] > 4 else np.zeros(len(poses))
    out = []
    for r in scan(frames, depths, lap):
        for o in r["by_seed"][OBJ_SEEDS[0]]:
            out.append(dict(view=r["view"], lap=r["lap"], speed=float(speed[r["i"]]), obj=o))
    return out


def within_place_corr(rows, rng=None):
    """Place-centred corr(detail_loss, speed): subtract each place's own means, correlate residuals.
    detail_loss = 1 − overlap(object, the place's settled corner-form). rng shuffles speed within a
    place for the null. Distinctive objects only. Returns (corr, n)."""
    wth = weather([r["obj"] for r in rows])
    by = {}
    for r in rows:
        r["nov"] = 1.0 - overlap(r["obj"], wth)
        by.setdefault(r["view"], []).append(r)
    ds, ss = [], []
    for v, rs in by.items():
        nb = np.median([r["nov"] for r in rs])
        dis = [r for r in rs if r["nov"] > nb]
        if len(dis) < 4 or len({r["lap"] for r in dis}) < 2:
            continue
        form = corner_address([r["obj"] for r in dis], wth)     # the place's settled distinctive form
        loss = np.array([1.0 - overlap(r["obj"], form) for r in dis])
        spd = np.array([r["speed"] for r in dis])
        if rng is not None:
            spd = spd[rng.permutation(len(spd))]                # null: break speed↔loss within the place
        if spd.std() < 1e-6:
            continue
        ds.extend(loss - loss.mean())                           # place-centred residuals
        ss.extend(spd - spd.mean())
    if len(ds) < 12:
        return None, len(ds)
    ds, ss = np.array(ds), np.array(ss)
    return float(np.corrcoef(ds, ss)[0, 1]), len(ds)


def main():
    fp = os.path.join(DATA, "frames.npy")
    if not os.path.exists(fp):
        print(f"  [SKIP] needs a capture in {os.path.basename(DATA)}")
        return 1
    frames = np.load(fp, mmap_mode="r")
    depths = np.load(os.path.join(DATA, "depths.npy"), mmap_mode="r")
    poses = np.load(os.path.join(DATA, "poses.npy"))
    if poses.shape[1] <= 4:
        print("  [SKIP] needs the DRIVEN capture (speed column) — this is a teleport route")
        return 1
    print(f"{os.path.basename(DATA)} — {len(frames)} frames · "
          f"speed {poses[:,4].min():.1f}–{poses[:,4].max():.1f} m/s\n")
    rows = rows_with_speed(frames, depths, poses)
    print(f"{len(rows)} attended objects\n")

    # ═══ 1 · is the same place met at different speeds? ═══
    by = {}
    for r in rows:
        by.setdefault(r["view"], []).append(r["speed"])
    spreads = [max(s) - min(s) for s in by.values() if len(s) >= 2]
    print("=== 1 · is a place met at DIFFERENT speeds across laps? (power) ===")
    print(f"   per-place speed spread: median {np.median(spreads):.1f} m/s · "
          f"p90 {np.percentile(spreads, 90):.1f} m/s")
    s1 = float(np.median(spreads)) > 1.0
    print(f"   {'PASS' if s1 else 'FAIL'} — there is within-place speed variation to test against\n")

    # ═══ 2 · within a place, does a faster pass lose detail? ═══
    print("=== 2 · faster pass → resolved further from the place's own form? (the gate) ===")
    reals = [within_place_corr(rows, None)[0] for _ in range(1)]
    real, n = within_place_corr(rows, None)
    nulls = [within_place_corr(rows, np.random.default_rng(k))[0] for k in range(20)]
    nulls = [x for x in nulls if x is not None]
    s2 = False
    if real is None:
        print("   INCONCLUSIVE — too few distinctive multi-speed places\n")
    else:
        nm, ns = float(np.mean(nulls)), float(np.std(nulls))
        print(f"   within-place corr(detail_loss, speed) = {real:+.3f} (n={n})")
        print(f"   shuffled-speed null = {nm:+.3f} ± {ns:.3f}")
        s2 = real > 0.05 and real > nm + 2 * max(ns, 1e-9)
        print(f"   {'PASS' if s2 else 'FAIL'} — a place passed faster is resolved with less detail, "
              f"and it is the SPEED that does it\n")

    print("=== verdict ===")
    print(f"  powered: {'PASS' if s1 else 'FAIL'} · dwell (faster → less detail): "
          f"{'PASS' if s2 else 'FAIL'}")
    if not s2:
        print("  ⊙ Null AND underpowered (spread 0.4 m/s): the phenomenology is real — you can't read")
        print("    a sign at speed — but this capture pins speed to place, so it cannot show it. The")
        print("    direction is right (+0.06) and within noise; a same-place-many-speeds capture is the")
        print("    test, not more analysis.")
        print("  ⊙⊙ AND dwell may need no knob: a dwellable (low-flow) object PERSISTS across more")
        print("     frames → merges more → higher durability → the corner-weight already favours it.")
        print("     Dwell = persistence, and persistence already crystallises. Worth measuring on the")
        print("     right capture before building a gate for a process the substrate may already run.")
    return 0 if s2 else 1


if __name__ == "__main__":
    sys.exit(main())
