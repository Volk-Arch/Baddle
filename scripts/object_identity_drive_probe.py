"""object_identity_drive_probe — self-learned object identity, re-measured on a REAL DRIVE where
egomotion actually segments the foveated object (the clean test the still-video probe couldn't run).

`object_identity_probe` found the identity ORGAN sound but left SEPARATION inconclusive: the still
object clips never trigger figure-ground (fixed foveal mask on all four), so the +0.98 collapse
couldn't be blamed on the feature vs the media. Igor: take a drive capture and settle it.

On a drive the eye saccades to distinct attended objects (`saccade`, 3 fixations, IOR) and
egomotion carves them from the ground — real segmentation, distinct things. Ground truth for «same
object» is the POSE: the same place across laps holds the same characteristic object.

`place_identity_probe` already ran this and got 23% vs 9% — «above noise, unusable» — and concluded
identity lives at the PLACE, not the corner. But it ran WITHOUT the two ingredients today's probe
showed the organ needs:
  · the DENTATE separator — a settle collapses correlated features into one basin without it;
  · KEY-STABLE scoring — durable-chunk keys mutate on merge, so an id read mid-learn goes invalid;
    every corner is re-recognised on the FINAL field.
So this asks the honest question: does the missing decorrelator rescue self-learned identity on
real segmented objects, or was «lives at the place» the true ceiling?

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/object_identity_drive_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from core.belief_core import BeliefCore  # noqa: E402
from core.dentate import DentateGyrus  # noqa: E402
from api.runtime_sensors import _SCENE_UNITS  # noqa: E402
from scripts.episode_bind_probe import DATA, OBJ_SEEDS, scan  # noqa: E402
from scripts.place_address_probe import overlap, superpose  # noqa: E402


def crystallise(stream, dg, seed=31):
    """The see_place organ on an object stream, WITH the dentate before the settle. Returns the
    crystalliser (durable chunks live in it) — ids are re-read on the final field afterwards."""
    bc = BeliefCore(n_units=_SCENE_UNITS, seed=seed)
    prev, change, n = None, [], 0
    for raw in stream:
        ph = bc._project(dg(raw))                    # SEPARATE, then project — the settle needs it
        d = 0.0 if prev is None else 1.0 - overlap(prev, ph)
        prev = ph
        fray = 1.0
        if len(change) >= 5:
            m, s = float(np.mean(change)), float(np.std(change)) or 1e-9
            fray = 1.0 + max(0.0, (d - m) / s)
        change.append(d)
        if len(change) > 200:
            change.pop(0)
        n += 1
        bc.accrete_window([(f"o{n}", ph)], fray=fray, capacity=5, chunk_min=3)
    return bc


def agreement(triples):
    """For each place seen on ≥2 laps, do its objects carry the SAME id across laps? Fraction of
    same-place lap-pairs sharing their modal id (the place_identity_probe metric, verbatim)."""
    by = {}
    for lp, v, cid in triples:
        by.setdefault(v, {}).setdefault(lp, []).append(cid)
    hits = tot = 0
    for v, laps in by.items():
        if len(laps) < 2:
            continue
        modal = {L: max(sorted(set(cs)), key=cs.count) for L, cs in laps.items()}
        ls = sorted(modal)
        for a in range(len(ls)):
            for b in range(a + 1, len(ls)):
                hits += int(modal[ls[a]] == modal[ls[b]])
                tot += 1
    return hits / max(1, tot), tot


def main():
    fp = os.path.join(DATA, "frames.npy")
    if not os.path.exists(fp):
        print(f"  [SKIP] needs a capture in {os.path.basename(DATA)}")
        return 1
    frames = np.load(fp, mmap_mode="r")
    depths = np.load(os.path.join(DATA, "depths.npy"), mmap_mode="r")
    poses = np.load(os.path.join(DATA, "poses.npy"))
    lap = poses[:, 3].astype(int)
    print(f"{os.path.basename(DATA)} — {len(frames)} frames, laps {sorted(set(lap.tolist()))}\n")
    rows = scan(frames, depths, lap)

    seed = OBJ_SEEDS[0]
    objs = [(r["i"], r["lap"], r["view"], o) for r in rows for o in r["by_seed"][seed]]
    # the distinctive attended object — novelty against the weather, one per fixation (the corner)
    wth = superpose([o for _, _, _, o in objs])[0]
    nb = float(np.median([1.0 - overlap(o, wth) for _, _, _, o in objs]))
    corners = [(i, lp, v, o) for (i, lp, v, o) in objs if (1.0 - overlap(o, wth)) > nb]
    corners.sort(key=lambda t: t[0])
    print(f"{len(objs)} attended objects → {len(corners)} distinctive (novelty > median)\n")

    dg = DentateGyrus(seed=17)
    bc = crystallise([o for _, _, _, o in corners], dg)
    ndur = len(bc._durable_chunks)

    # KEY-STABLE: re-recognise every corner on the FINAL field, never a mid-learn key
    def recog(raw):
        ph = bc._project(dg(raw))
        got = bc.recognize(ph)
        return str(got[0]) if isinstance(got, (tuple, list)) and got else str(got)
    idv = [(lp, v, recog(o)) for (_, lp, v, o) in corners]

    print("=== 1 · sparsity ===")
    print(f"   {len(corners)} objects → {ndur} durable ids ({len(corners) / max(1, ndur):.0f} per id)")
    s1 = 0 < ndur < 0.5 * len(corners)
    print(f"   {'PASS' if s1 else 'FAIL'} — a few stable ids, not one per object\n")

    real, n = agreement(idv)
    rng = np.random.default_rng(0)
    allids = [c for _, _, c in idv]
    nulls = []
    for _ in range(200):
        perm = rng.permutation(len(idv))
        nulls.append(agreement([(idv[k][0], idv[k][1], allids[perm[j]])
                                 for j, k in enumerate(range(len(idv)))])[0])
    nm, ns = float(np.mean(nulls)), float(np.std(nulls))
    print("=== 2 · same place → same object id across laps? (the gate, WITH the dentate) ===")
    print(f"   same-place lap-pairs sharing an id: {real:.0%} (n={n}) · "
          f"shuffled-id null {nm:.0%} ± {ns:.0%}")
    print(f"   place_identity_probe WITHOUT the dentate got 23% vs 9% here — the comparison point")
    s2 = real > nm + 2 * max(ns, 1e-9) and real > 0.3
    print(f"   {'PASS' if s2 else 'FAIL'} — an object self-identifies as the SAME thing a lap later\n")

    # ═══ 3 · SEPARATION — the half `agreement` doesn't measure. A high null (41%) warns of chunk
    # skew: if one id swallows most objects, same-place consistency is trivially high AND places
    # don't separate. So ask directly: do DIFFERENT places get DIFFERENT modal ids, and how
    # concentrated is the id mass? ═══
    by_place = {}
    for lp, v, cid in idv:
        by_place.setdefault(v, []).append(cid)
    modal_of = {v: max(sorted(set(cs)), key=cs.count) for v, cs in by_place.items() if len(cs) >= 2}
    places = list(modal_of)
    distinct = len(set(modal_of.values()))
    # id-mass concentration: what fraction of all objects fall in the single biggest id
    _, counts = np.unique(np.array(allids, dtype=object), return_counts=True)
    top_mass = float(counts.max()) / float(counts.sum())
    # between-place: fraction of different-place pairs whose modal ids DIFFER
    diff = tot = 0
    for a in range(len(places)):
        for b in range(a + 1, len(places)):
            diff += int(modal_of[places[a]] != modal_of[places[b]])
            tot += 1
    sep = diff / max(1, tot)
    print("=== 3 · SEPARATION — do DIFFERENT places get DIFFERENT ids? ===")
    print(f"   {len(places)} places with a modal id → {distinct} DISTINCT ids "
          f"({distinct / max(1, len(places)):.0%} of places separable)")
    print(f"   different-place pairs with different ids: {sep:.0%} "
          f"(⚠ trivially high with few ids — read the distinct-count, not this)")
    print(f"   id-mass in the single biggest chunk: {top_mass:.0%} "
          f"{'(SKEWED — one id dominates)' if top_mass > 0.4 else '(spread)'}")
    # separation is REAL only if distinct ids actually track places (most places get their own id)
    # and no single chunk swallows the mass — «pairs differ» is meaningless when there are 3 ids
    s3 = (distinct / max(1, len(places))) > 0.5 and top_mass <= 0.4
    print(f"   {'PASS' if s3 else 'FAIL'} — places carry DISTINCT self-learned ids, not a few shared ids\n")

    print("=== verdict ===")
    if s1 and s2 and s3:
        print("  ⊙ The DENTATE rescues it: on real driving-segmented objects, self-learned identity")
        print("    crystallises, holds across laps AND separates places — the still-video collapse")
        print("    WAS the missing separator, not a feature limit. «что вокруг» / place NAME can ride")
        print("    self-learned ids.")
    elif s2 and not s3:
        print("  ⊘ HALF closed, honestly. Same place → same id holds above the null (consistency),")
        print("    but the ids are SKEWED — a few chunks swallow the mass, so places don't cleanly")
        print("    SEPARATE. That is place_identity's ceiling seen from here: a single attended")
        print("    object is one noisy projection; identity sharpens only at the AGGREGATE (place =")
        print("    superpose of its objects, +1.28σ). So «что вокруг» names at the PLACE level (the")
        print("    address, already built); object-level self-id wants aggregation across")
        print("    appearances, not a per-view settle.")
    else:
        print("  ⊗ No stable self-id across laps even with the dentate — identity lives at the")
        print("    aggregate (the place address), not the per-appearance object.")
    return 0 if (s1 and s2 and s3) else 1


if __name__ == "__main__":
    sys.exit(main())
