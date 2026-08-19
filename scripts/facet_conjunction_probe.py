"""facet_conjunction_probe — does the CONJUNCTION of facets separate objects where one facet drowns?

Igor's reframe: an object is not one thing but a CONJUNCTION of facets — form, colour, texture, structure
(part-nesting) — exactly as «лес» is a conjunction of animals+trees. The prior identity probes measured
ENVELOPE (one averaged facet) and got 28% (< null). But the real recogniser fuses facets
(`_fuse_recognition` = form ⊕ colour ⊕ structure ⊕ texture), and distinct facets DECORRELATE (form ≠
colour ≠ texture), so their conjunction should separate objects where one facet — the high-correlation
between-floor (+0.47) — cannot. This measures it, self-supervised (no teacher): does FUSED separate the
same object across laps, above different objects, better than any SINGLE facet?

Ground truth = pose (a place seen again holds its characteristic object), the same anchor as
object_identity_drive — so «SEP» here is comparable. Real depth segmentation, real facet organs.

Needs media/carla_route (frames + depths + poses). Run:
  PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/facet_conjunction_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
from process.carla_host import nearness  # noqa: E402  — метры капчура → канал субстрата (небо = 0)

from core.belief_core import BeliefCore  # noqa: E402
from scripts.episode_bind_probe import _Eye  # noqa: E402
from process.video import (  # noqa: E402
    _segment_objects, _shape_signature, _mask_chroma, _object_texture,
    _object_structure, _fuse_recognition,
)
from adapters.phase_visual import RetinalPhaseAdapter  # noqa: E402

DATA = os.path.join(_ROOT, "media", "carla_route")


def scan_facets(frames, depths, lap):
    """Per frame: depth-segment → the largest (attended) object mask → its FACETS (form/colour/texture/
    structure) and the FUSED feature, with the place view id + lap (ground-truth anchor)."""
    eye = _Eye()
    retina = RetinalPhaseAdapter()
    rows = []
    for i in range(len(frames)):
        im = np.asarray(frames[i], dtype=float)
        d = nearness(depths[i])            # канал субстрата, не метры капчура
        v = eye.see_place(im).get("view")
        if v is None:
            continue
        try:
            masks = _segment_objects(d, out_hw=np.shape(d)[:2])
        except Exception:
            masks = None
        if not masks:
            continue
        m = max(masks, key=lambda mm: int(np.asarray(mm).sum()))
        try:
            shape = _shape_signature(m)
            col = _mask_chroma(im, m)
            tex = _object_texture(im, m, retina)
            struct = _object_structure(im, m)
            fused = _fuse_recognition(shape, col, struct, tex)
        except Exception:
            continue
        if shape is None or fused is None:
            continue
        rows.append(dict(lap=int(lap[i]), view=v, shape=np.asarray(shape, dtype=float),
                         colour=np.asarray(col, dtype=float) if col is not None else np.zeros(2),
                         texture=np.asarray(tex, dtype=float) if tex is not None else None,
                         fused=np.asarray(fused, dtype=float)))
    return rows


def main():
    fp = os.path.join(DATA, "frames.npy")
    if not os.path.exists(fp) or not os.path.exists(os.path.join(DATA, "depths.npy")):
        print(f"  [SKIP] needs frames+depths in {os.path.basename(DATA)}")
        return 1
    frames = np.load(fp, mmap_mode="r")
    depths = np.load(os.path.join(DATA, "depths.npy"), mmap_mode="r")
    poses = np.load(os.path.join(DATA, "poses.npy"))
    lap = poses[:, 3].astype(int)
    print(f"{os.path.basename(DATA)} — {len(frames)} frames, laps {sorted(set(lap.tolist()))}\n")
    rows = scan_facets(frames, depths, lap)
    print(f"{len(rows)} attended object masks segmented\n")

    # group by view (same place across laps = same characteristic object — the ground truth)
    def sep_for(key):
        by = {}
        for r in rows:
            f = r.get(key)
            if f is None or not np.any(f):
                continue
            by.setdefault(r["view"], {}).setdefault(r["lap"], []).append(f)
        multi = {v: d for v, d in by.items() if len(d) >= 2}
        if len(multi) < 4:
            return None
        proj = BeliefCore(n_units=128, seed=17)
        reps = {v: {lp: proj._project(np.mean(fs, axis=0)) for lp, fs in d.items()} for v, d in multi.items()}
        within, between = [], []
        vs = list(reps)
        for v in vs:
            lps = sorted(reps[v])
            for a in range(len(lps)):
                for b in range(a + 1, len(lps)):
                    within.append(float(np.cos(reps[v][lps[a]] - reps[v][lps[b]]).mean()))
        for a in range(len(vs)):
            for b in range(a + 1, len(vs)):
                between.append(float(np.cos(reps[vs[a]][sorted(reps[vs[a]])[0]]
                                            - reps[vs[b]][sorted(reps[vs[b]])[0]]).mean()))
        w, bt = float(np.mean(within)), float(np.mean(between))
        std = float(np.sqrt(np.var(within) / max(1, len(within)) + np.var(between) / max(1, len(between))))
        return w, bt, w - bt, std, len(multi)

    print("=== separation (same place → same object, above different places) per facet ===")
    results = {}
    for key in ["shape", "colour", "texture", "fused"]:
        r = sep_for(key)
        results[key] = r
        if r is None:
            print(f"   {key:8}: (too few recurring views)")
        else:
            w, bt, s, std, n = r
            print(f"   {key:8}: within {w:+.3f} · between {bt:+.3f} · SEP {s:+.3f} ± {std:.3f}  (n={n})")

    fused = results.get("fused")
    singles = [results[k] for k in ["shape", "colour", "texture"] if results.get(k)]
    print()
    print("=== verdict ===")
    if fused is None or not singles:
        print("  INCONCLUSIVE — not enough segmented recurring objects to compare (depth seg too sparse?).")
        return 1
    best_single_sep = max(s[2] for s in singles)
    best_single_std = max(s[3] for s in singles)
    gain = fused[2] - best_single_sep
    noise = float(np.sqrt(fused[3] ** 2 + best_single_std ** 2))
    print(f"   best single facet SEP {best_single_sep:+.3f} · FUSED SEP {fused[2]:+.3f} · "
          f"conjunction gain {gain:+.3f} (noise ±{noise:.3f})")
    if gain > 2 * noise and fused[2] > 0.05:
        print("  ⊙ THE CONJUNCTION SEPARATES: fusing decorrelated facets tells objects apart beyond any")
        print("    single facet — mixed selectivity, self-supervised, no teacher. object-identity is a")
        print("    conjunction of facets (like «лес»), and the facet organs already exist. The prior")
        print("    28% measured ENVELOPE — one facet — not this. BUILD: feed FUSED (not envelope) into")
        print("    the identity/chunk path; DINO stays optional, the self-grown facets carry it.")
        return 0
    print(f"  ⊘ Fusion does NOT beat the best single facet beyond noise (gain {gain:+.3f} ±{noise:.3f}).")
    print("    Either depth-segmentation is too coarse on this footage to give clean facets, or the")
    print("    between-floor is shared across facets too. The honest next question: is it the segmentation")
    print("    (a driven road gives few clean object masks) or the facets themselves?")
    return 1


if __name__ == "__main__":
    sys.exit(main())
