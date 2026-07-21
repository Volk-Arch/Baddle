"""place_corner_probe — a place is anchored on its distinctive CORNER, not on the average of the scene.

Igor's reframe (07-21): a place is a RARE abstraction built on a keystone — «синее здание», then
«синее здание после поворота к метро». Not a view laid every 10 m; the set barely changes, and a
human hardly remembers them. What makes a place a place — and memorable — is its DISTINCTIVE object,
the thing that cleared the significance gate because it stood out.

⊙⊙ This is the same mechanism as three separate problems, which is why it is worth testing first:
  · RARITY — only a distinctive corner clears the encode gate, so places are sparse (not per-frame).
  · SEPARABILITY — yesterday `_place_address` superposed ALL attended objects and places overlapped
    +0.707, because every place shares the generic background (road, asphalt, sky). An OUTLIER does
    not share the background, so anchoring on it should separate places the mean could not. That
    dissolves the instance-separation bottleneck.
  · THE METRIC WEIGHTS the phase law demands (`wave-operations`): «weight toward where places differ»
    IS «weight toward the distinctive member». The corner is the high-weight component made concrete.

So the corner is the novelty outlier: the attended object farthest from the WEATHER — the running
mean of everything the eye has seen, «как мир обычно выглядит», which the substrate already habituates.

  1 · Is there a corner to anchor on — do places actually hold a distinctive member?
  2 · THE GATE — does a corner-anchored address separate places across laps where the mean did not,
      and beat a shuffled-identity null?

No teacher anywhere: the corner is picked by novelty, not by a label.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/place_corner_probe.py [route]
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from scripts.episode_bind_probe import DATA, OBJ_SEEDS, scan  # noqa: E402
from scripts.place_address_probe import overlap, superpose  # noqa: E402

TWO_PI = 2 * np.pi


def weather(objs):
    """«Как мир обычно выглядит» — the circular mean of every attended object this seed."""
    return superpose(objs)[0] if objs else None


def mean_address(members):
    return superpose(members)[0]


def corner_address(members, wth, hard=False):
    """Anchor on the DISTINCTIVE member — the novelty outlier against the weather. Graded by default
    (novelty²-weighted superpose, keeps the wave), or hard (the single most-novel member)."""
    nov = np.array([max(0.0, 1.0 - overlap(m, wth)) for m in members])
    if hard:
        return np.asarray(members[int(np.argmax(nov))], dtype=float)
    w = nov ** 2
    return superpose(members, w)[0] if w.sum() > 1e-9 else mean_address(members)


def separation(addr):
    """addr: place -> lap -> phases. Same place across laps vs a different place. (σ, n places)."""
    multi = [v for v, d in addr.items() if len(d) >= 2]
    if len(multi) < 4:
        return None, len(multi)
    same, diff = [], []
    for v in multi:
        ls = sorted(addr[v])
        same.append(overlap(addr[v][ls[0]], addr[v][ls[1]]))
    for v in multi:
        for w in multi:
            if v != w:
                diff.append(overlap(addr[v][sorted(addr[v])[0]], addr[w][sorted(addr[w])[1]]))
    same, diff = np.array(same), np.array(diff)
    pooled = float(np.sqrt((same.var() + diff.var()) / 2)) or 1e-9
    return (same.mean() - diff.mean()) / pooled, len(multi)


def addresses(rows, seed, kind):
    """place -> lap -> address, for kind in {mean, corner, hard}."""
    objs = [o for r in rows for o in r["by_seed"][seed]]
    wth = weather(objs)
    by = {}
    for r in rows:
        by.setdefault(r["view"], {}).setdefault(r["lap"], []).extend(r["by_seed"][seed])
    out = {}
    for v, laps in by.items():
        out[v] = {}
        for L, mem in laps.items():
            if kind == "mean":
                out[v][L] = mean_address(mem)
            else:
                out[v][L] = corner_address(mem, wth, hard=(kind == "hard"))
    return out


def main():
    fp = os.path.join(DATA, "frames.npy")
    if not os.path.exists(fp):
        print(f"  [SKIP] needs a capture in {os.path.basename(DATA)}")
        return 1
    frames = np.load(fp, mmap_mode="r")
    depths = np.load(os.path.join(DATA, "depths.npy"), mmap_mode="r")
    poses = np.load(os.path.join(DATA, "poses.npy"))
    lap = poses[:, 3].astype(int)
    print(f"{os.path.basename(DATA)} — {len(frames)} frames\n")
    rows = scan(frames, depths, lap)

    # ═══ 1 · is there a corner — a distinctive member — at all? ═══
    spread = []
    for s in OBJ_SEEDS:
        objs = [o for r in rows for o in r["by_seed"][s]]
        wth = weather(objs)
        by = {}
        for r in rows:
            by.setdefault(r["view"], []).extend(r["by_seed"][s])
        for v, mem in by.items():
            nov = [1.0 - overlap(m, wth) for m in mem]
            if nov:
                spread.append(max(nov))
    print("=== 1 · does a place hold a distinctive member (a corner)? ===")
    print(f"   most-novel member per place: median {np.median(spread):.3f} · "
          f"p90 {np.percentile(spread, 90):.3f} (0 = looks like the generic world)")
    s1 = float(np.median(spread)) > 0.1
    print(f"   {'PASS' if s1 else 'FAIL'} — there is something distinctive to anchor on\n")

    # ═══ 2 · does the corner separate places the mean could not? ═══
    print("=== 2 · does anchoring on the corner separate places? (the gate) ===")
    print(f"   {'anchor':>18} {'places':>7} {'separation σ':>13}")
    res = {}
    for kind, label in (("mean", "mean of all (y-day)"), ("corner", "corner (nov²-weighted)"),
                        ("hard", "corner (hard outlier)")):
        seps = [separation(addresses(rows, s, kind))[0] for s in OBJ_SEEDS]
        seps = [x for x in seps if x is not None]
        n = separation(addresses(rows, OBJ_SEEDS[0], kind))[1]
        res[kind] = (float(np.mean(seps)), float(np.std(seps))) if seps else (0.0, 0.0)
        print(f"   {label:>18} {n:>7} {res[kind][0]:>10.2f}σ ± {res[kind][1]:.2f}")

    # null on the winning corner variant — shuffle which place is which, within a lap
    def relabel(rows_, rng):
        out = []
        per = {}
        laps = sorted({r["lap"] for r in rows_})
        for L in laps:
            vs = sorted({r["view"] for r in rows_ if r["lap"] == L})
            per[L] = dict(zip(vs, [vs[k] for k in rng.permutation(len(vs))]))
        for r in rows_:
            out.append({**r, "view": per[r["lap"]][r["view"]]})
        return out

    win = "corner" if res["corner"][0] >= res["hard"][0] else "hard"
    nulls = [separation(addresses(relabel(rows, np.random.default_rng(300 + k)), OBJ_SEEDS[0], win))[0]
             for k in range(5)]
    nulls = [x for x in nulls if x is not None]
    nm, ns = (float(np.mean(nulls)), float(np.std(nulls))) if nulls else (0.0, 0.0)
    print(f"\n   winning anchor «{win}»: {res[win][0]:.2f}σ · shuffled-identity null "
          f"{nm:+.2f} ± {ns:.2f}σ")
    beats_mean = res[win][0] > res["mean"][0] + 0.2
    beats_null = res[win][0] > nm + 2 * max(ns, 1e-9)
    s2 = beats_mean and beats_null
    print(f"   {'PASS' if s2 else 'FAIL'} — the corner separates instances better than the mean "
          f"({res[win][0] - res['mean'][0]:+.2f}σ) and beats chance\n")

    print("=== verdict ===")
    print(f"  a corner exists: {'PASS' if s1 else 'FAIL'} · it separates places: "
          f"{'PASS' if s2 else 'FAIL'}")
    print("  ⊙ If both: the distinctive anchor is rarity, separability and the metric-weight all at")
    print("    once — a place is its corner, not the average of everything the eye swept past.")
    return 0 if (s1 and s2) else 1


if __name__ == "__main__":
    sys.exit(main())
