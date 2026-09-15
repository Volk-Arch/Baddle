"""place_in_field_probe — can a place be PLANTED among the concepts without drowning them?

This is the last step of hole §6. A place is a well of the place field (its `_place_address` went with
the old floor), and it is
only useful in thought once it is a NODE in the same field concepts live in — then causality,
topology and analogy work on it like on anything else.

The risk was named in the doc long before the code: «место как узел в общем поле — риск: коррелированные
виды затопят концепты, ровно та болезнь, от которой поставлена зубчатая извилина». And it is a real
risk here, measured: place addresses overlap each other at +0.70 where their own members overlap at
+0.47. Planting a dense, mutually-similar cluster into an attractor store is exactly how recognition
dies — every settle lands in the cluster, and the substrate-relative bar (mean + kσ over nodes)
inflates until nothing clears it.

⊙⊙ The dentate cannot be the answer here even in principle: it maps a FEATURE to a sparse code
before projection, and an address is already phases, with no feature behind it. What removes the
flood is offsetting the address by the place-cluster's own mean — measured below, along with what
that operation does NOT do.

  1 · Does planting raw addresses DROWN the concepts already in the field?
  2 · THE GATE — does offsetting by the cluster mean let places live in the field with the concepts
      still recognisable AND the places themselves recoverable?
  ⊘ What this does NOT solve, and the probe says so: places stay +0.707 similar TO EACH OTHER. They
      are recoverable because self-match beats mutual match, but that margin thins as places
      accumulate — instance separation is the open problem, and on phases it cannot be a transform.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/place_in_field_probe.py [drive]
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from core.belief_core import BeliefCore  # noqa: E402
from api.runtime_sensors import _SCENE_UNITS  # noqa: E402
from scripts.episode_bind_probe import DATA, OBJ_SEEDS, scan  # noqa: E402
from scripts.place_address_probe import address_of, overlap  # noqa: E402

TWO_PI = 2 * np.pi


def offset_from_cluster(addrs):
    """Subtract the cluster's own per-dimension mean — «what makes THIS place unlike a place in general».

    ⚠ NAMED CAREFULLY, because the first version called this divisive normalisation and it is not.
    Subtracting the SAME vector from two patterns is a rigid rotation: `cos((a−m)−(b−m)) = cos(a−b)`,
    per-dimension or not. It CANNOT change a pairwise similarity, and measured, it does not (+0.707
    before and after). What it actually does is move the whole place population AWAY from the concept
    population — TYPE separation, not instance separation.

    ⊙⊙ And that is not a shortfall of this implementation, it is a property of the substrate: a unit
    phase has NO MAGNITUDE to divide by, so divisive normalisation cannot be a transform of a phase
    pattern at all. On phases, decorrelation has to live in the METRIC — per-dimension weights, which
    `phase_proximity(a, b, weights=…)` already takes. That is why the three decorrelators of
    `docs/vision-laws.md` §3 — are genuinely different mechanisms: two act on FEATURES (which have
    magnitude), and neither survives the move to phases."""
    if not addrs:
        return {}
    mean = np.angle(np.exp(1j * np.stack(list(addrs.values()))).mean(0))
    return {k: (v - mean) % TWO_PI for k, v in addrs.items()}


def recall_rate(field, truth, noise, rng, n=3):
    """Plant-then-recognise: settle a NOISY copy of each pattern and see if it lands on itself.
    This is the production recognition shape — the store's dense read (`_nearest`; ⊗ 09-16: no descent)."""
    ok = tot = 0
    for key, ph in truth.items():
        for _ in range(n):
            q = (ph + rng.normal(0, noise, ph.shape)) % TWO_PI
            got, _ = field.recognize(q)
            ok += int(got == key)
            tot += 1
    return ok / max(1, tot)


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

    print(f"   {'seed':>6} {'concepts':>9} {'places':>7} "
          f"{'concepts alone':>15} {'+ raw places':>13} {'+ offset':>15}")
    base, raw, dec, ctrl, pl_raw, pl_dec, blur_r, blur_d = [], [], [], [], [], [], [], []
    for s in OBJ_SEEDS:
        adr = address_of(rows, s)
        if len(adr) < 4:
            continue
        # the CONCEPTS already in the field: the things that stand at places — one per episode
        concepts = {}
        for v, (_, _, mem) in adr.items():
            for i, (m, _) in enumerate(mem):
                concepts[f"{v}#{i}"] = np.asarray(m, dtype=float)
        places = {f"place:{v}": a for v, (a, _, _) in adr.items()}
        places_d = offset_from_cluster(places)
        rng = np.random.default_rng(4)

        def build(extra):
            f = BeliefCore(n_units=_SCENE_UNITS, seed=3)
            for k, ph in {**concepts, **extra}.items():
                f.plant_node(k, ph)
            return f

        # CONTROL: the same NUMBER of nodes, planted far from the concepts but carrying nothing.
        # Needed because the offset version scored ABOVE the concepts-alone baseline, and «adding
        # nodes improved recognition» is the kind of result that has to be explained before it is
        # believed — if random distant nodes do it too, the gain is about the field, not the places.
        rnd_nodes = {f"rnd{i}": np.random.default_rng(900 + i).uniform(0, TWO_PI, _SCENE_UNITS)
                     for i in range(len(places))}
        f0, f1, f2 = build({}), build(places), build(places_d)
        f3 = build(rnd_nodes)
        base.append(recall_rate(f0, concepts, 0.5, np.random.default_rng(4)))
        raw.append(recall_rate(f1, concepts, 0.5, np.random.default_rng(4)))
        dec.append(recall_rate(f2, concepts, 0.5, np.random.default_rng(4)))
        ctrl.append(recall_rate(f3, concepts, 0.5, np.random.default_rng(4)))
        pl_raw.append(recall_rate(f1, places, 0.5, np.random.default_rng(5)))
        pl_dec.append(recall_rate(f2, places_d, 0.5, np.random.default_rng(5)))
        ks = list(places)
        blur_r.append(np.mean([overlap(places[a], places[b])
                               for i, a in enumerate(ks) for b in ks[i + 1:]]))
        blur_d.append(np.mean([overlap(places_d[a], places_d[b])
                               for i, a in enumerate(ks) for b in ks[i + 1:]]))
        print(f"   {s:>6} {len(concepts):>9} {len(places):>7} {base[-1]:>14.0%} "
              f"{raw[-1]:>12.0%} {dec[-1]:>14.0%}")

    if not base:
        print("  [FAIL] not enough places to plant")
        return 1
    b, r, d, c = np.mean(base), np.mean(raw), np.mean(dec), np.mean(ctrl)
    print(f"\n=== 1 · does planting raw addresses DROWN the concepts? ===")
    print(f"   concepts recognised: alone {b:.0%} → with raw places {r:.0%} ({r - b:+.0%})")
    print(f"   places overlap each other: raw {np.mean(blur_r):+.3f} → "
          f"offset {np.mean(blur_d):+.3f}")
    print("   ⊙⊙ IDENTICAL, and necessarily so: subtracting the SAME vector from both is a rigid")
    print("      rotation, which cannot change a pairwise similarity. So this is NOT decorrelation —")
    print("      it is SEPARATION OF POPULATIONS: the places move away from the concepts while staying")
    print("      exactly as similar to each other. Naming it right matters, because the thing it does")
    print("      NOT do is make places distinguishable from one another.")
    drowned = (b - r) > 0.05
    print(f"   {'YES — the flood is real' if drowned else 'no measurable flood'}\n")

    print("=== 2 · does subtracting the running mean let both live? (the gate) ===")
    print(f"   concepts recognised: alone {b:.0%} · with offset places {d:.0%} ({d - b:+.0%})")
    print(f"   places themselves recovered: raw {np.mean(pl_raw):.0%} · offset {np.mean(pl_dec):.0%}")
    print(f"   CONTROL — same node count, random patterns: concepts {c:.0%}")
    print(f"   → the gain over baseline is {'GENERIC (any distant nodes do it)' if abs(c - d) < 0.08 else 'specific to the places'}")
    s2 = (b - d) <= 0.05 and np.mean(pl_dec) >= 0.5
    print(f"   {'PASS' if s2 else 'FAIL'} — a place can be a node among the concepts without "
          f"costing them, and is still findable itself\n")

    print("=== verdict ===")
    print(f"  place plantable in the shared field: {'PASS' if s2 else 'FAIL'}")
    print("  ⊙ The offset separates TYPES (places from things); it does NOT separate places from")
    print("    each other — that overlap is unchanged by construction. Instance separation stays open,")
    print("    and on a unit-phase substrate it cannot be a transform of the pattern: a phase has no")
    print("    magnitude to divide by, so it belongs in the METRIC (`phase_proximity(weights=…)`).")
    return 0 if s2 else 1


if __name__ == "__main__":
    sys.exit(main())
