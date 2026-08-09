"""object_spiral_probe — the visual spiral's floor, LIVE: does `see_object` self-learn an identity that
holds across laps, above the envelope surrogate (28%) and a shuffle null?

Igor's reframe made live: an object is an abstraction over facets. `see_object` segments, fuses facets
(form ⊕ colour ⊕ texture ⊕ structure), and recognises each against a durable proto set by RESONANCE —
self-learned, no teacher. This drives the REAL runtime path over a route and asks the object_identity
question on the LIVE organ: does the same place across laps get the same self-learned object id?

Ground truth = the place view (`see_place`) — the same corner across laps holds its characteristic
object, the same anchor object_identity_drive used, so «agreement» is comparable to its 28% (< 32% null).

Needs media/carla_route (frames + depths + poses). Run:
  PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/object_spiral_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
from process.carla_host import nearness  # noqa: E402  — метры капчура → канал субстрата (небо = 0)


def agreement(triples):
    """For each place seen on ≥2 laps, do its objects carry the SAME id across laps? Fraction of
    same-place lap-pairs sharing their modal id (object_identity_drive's metric, verbatim)."""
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
    DATA = os.path.join(_ROOT, "media", "carla_route")
    fp = os.path.join(DATA, "frames.npy")
    if not os.path.exists(fp) or not os.path.exists(os.path.join(DATA, "depths.npy")):
        print(f"  [SKIP] needs frames+depths in {os.path.basename(DATA)}")
        return 1
    from api.runtime import Runtime
    frames = np.load(fp, mmap_mode="r")
    depths = np.load(os.path.join(DATA, "depths.npy"), mmap_mode="r")
    poses = np.load(os.path.join(DATA, "poses.npy"))
    lap = poses[:, 3].astype(int)
    print(f"{os.path.basename(DATA)} — {len(frames)} frames, laps {sorted(set(lap.tolist()))}\n")

    rt = Runtime(auto_load=False)
    triples = []
    for i in range(len(frames)):
        im = np.asarray(frames[i], dtype=float)
        d = nearness(depths[i])            # канал субстрата, не метры капчура
        v = rt.see_place(im).get("view")
        if v is None:
            continue
        res = rt.see_object(im, d)
        objs = res.get("objects") or []
        if objs:                                              # the attended (largest) object of this frame
            triples.append((int(lap[i]), v, objs[0]["id"]))

    n_ids = len({t[2] for t in triples})
    print(f"{len(triples)} attended objects over the drive → {n_ids} self-learned identities\n")

    real, n = agreement(triples)
    rng = np.random.default_rng(0)
    ids = [t[2] for t in triples]
    nulls = []
    for _ in range(200):
        perm = rng.permutation(len(triples))
        nulls.append(agreement([(triples[k][0], triples[k][1], ids[perm[j]])
                                 for j, k in enumerate(range(len(triples)))])[0])
    nm, ns = float(np.mean(nulls)), float(np.std(nulls))
    print("=== same place → same self-learned object id, across laps (LIVE see_object) ===")
    print(f"   agreement: {real:.0%} (n={n})  ·  shuffle null {nm:.0%} ± {ns:.0%}")
    print(f"   object_identity_drive on ENVELOPE got 28% (< 32% null) — the comparison point\n")

    print("=== verdict ===")
    beats_null = real > nm + 2 * max(ns, 1e-9)
    beats_surrogate = real > 0.32
    if beats_null and beats_surrogate:
        print("  ⊙ THE VISUAL SPIRAL'S FLOOR HOLDS LIVE: `see_object` self-learns an identity that recurs")
        print("    across laps, above the shuffle null AND above the envelope surrogate (28%). Object =")
        print("    abstraction over facets, recognised sharp — no teacher. NEXT rungs: place = chunk of")
        print("    object-ids (place says what stands in it), then the namer on the object chunk.")
        return 0
    if beats_null:
        print(f"  ⊘ Above the null but not clearly above the surrogate ({real:.0%} vs 32%). The identity")
        print("    is real but weak on this footage — depth-segmentation gives ~1 mask a frame, 2% of the")
        print("    view. ⚠ Not because the world is thin (measured, object_attention_probe 07-26): the same")
        print("    footage separates at 4.7-5.5σ once the identities stop collapsing onto one id.")
        return 0
    print(f"  ⊘ Not above the null ({real:.0%} vs {nm:.0%}±{ns:.0%}). ⚠ «The world is thin» is the WRONG")
    print("    reading — it was measured (object_attention_probe, 07-26) and it is not the world: the")
    print("    identities COLLAPSE onto one dominant id at this gate, so the shuffle guesses just as well")
    print("    (null 34% → 47%). Sweeping the «what counts as a thing» threshold over 60× leaves the")
    print("    separation flat at 4.7-5.5σ everywhere EXCEPT the production point (3.2σ). So the gate is")
    print("    not the lever either — nor depth banding, nor facet accent by subtraction (all ⊗ there).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
