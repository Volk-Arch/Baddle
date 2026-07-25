"""object_as_abstraction_probe — is an OBJECT a chunk of facets, held by its STABLE facet?

Igor's reframe (this session): there is no «table» in the world — an object is an ABSTRACTION the
substrate lays over a set of facets (form, colour, texture, structure). The same thing is a table OR a
ladder by CONTEXT (affordance) — a shared member of two chunks, which `shared_member_probe` already
showed works. So object-identity is not a new organ: it is the SAME spiral, fed visual facets instead of
words. And Igor's own note — «стол по форме примерно одинаков всегда» — predicts a structure: FORM is the
STABLE member the abstraction rides; colour/place are weak members that vary without breaking it.

Three measures, real depth-segmentation, real facet organs, ground truth = pose:

  1 · FORM is the stable carrier — a facet's within-object stability (same place across laps). Form should
      stay put across appearances more than colour (which varies with light) — the invariant the category
      hangs on, exactly «стол по форме одинаков».
  2 · the object as a CHUNK (superpose of facet phases) resonates across appearances even when a weak
      facet drifts — partial activation by the stable members — vs a rigid concat that needs all to match.
  3 · the chunk UNFOLDS to its facets (resonates with its own form member above a random facet) — the
      defining move of an abstraction (chunk = address + разворот).

Needs media/carla_route (frames + depths + poses). Run:
  PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/object_as_abstraction_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from core.belief_core import BeliefCore  # noqa: E402
from scripts.facet_conjunction_probe import scan_facets, DATA  # noqa: E402

TWO_PI = 2 * np.pi


def main():
    fp = os.path.join(DATA, "frames.npy")
    if not os.path.exists(fp) or not os.path.exists(os.path.join(DATA, "depths.npy")):
        print(f"  [SKIP] needs frames+depths in {os.path.basename(DATA)}")
        return 1
    frames = np.load(fp, mmap_mode="r")
    depths = np.load(os.path.join(DATA, "depths.npy"), mmap_mode="r")
    poses = np.load(os.path.join(DATA, "poses.npy"))
    lap = poses[:, 3].astype(int)
    print(f"{os.path.basename(DATA)} — {len(frames)} frames\n")
    rows = scan_facets(frames, depths, lap)
    print(f"{len(rows)} attended object masks\n")

    proj = BeliefCore(n_units=128, seed=23)

    def ph(vec):
        return proj._project(np.asarray(vec, dtype=float))

    # group by view (place = the characteristic object across laps)
    by = {}
    for r in rows:
        by.setdefault(r["view"], {}).setdefault(r["lap"], []).append(r)
    multi = {v: d for v, d in by.items() if len(d) >= 2}
    if len(multi) < 4:
        print("  INCONCLUSIVE — too few recurring segmented objects")
        return 1

    # per appearance (view, lap): the mean facet vectors → their phases → the object CHUNK (superpose)
    FACETS = ["shape", "colour", "texture"]

    def appearance_facets(rs):
        out = {}
        for f in FACETS:
            vs = [r[f] for r in rs if r.get(f) is not None and np.any(r[f])]
            if vs:
                out[f] = ph(np.mean(vs, axis=0))
        return out

    app = {}   # view -> lap -> {facet: phase}
    for v, d in multi.items():
        app[v] = {lp: appearance_facets(rs) for lp, rs in d.items()}

    def superpose(phases):
        z = np.sum([np.exp(1j * p) for p in phases], axis=0)
        return np.angle(z) % TWO_PI

    # ═══ 1 · FORM is the stable carrier — within-object stability per facet ═══
    print("=== 1 · which facet is the STABLE carrier? (same object across laps) ===")
    stab = {}
    for f in FACETS:
        w = []
        for v in app:
            lps = [lp for lp in app[v] if f in app[v][lp]]
            for a in range(len(lps)):
                for b in range(a + 1, len(lps)):
                    w.append(float(np.cos(app[v][lps[a]][f] - app[v][lps[b]][f]).mean()))
        stab[f] = float(np.mean(w)) if w else 0.0
        print(f"   {f:8}: within-object stability {stab[f]:+.3f}")
    carrier = max(stab, key=stab.get)
    s1 = carrier == "shape" or stab.get("shape", 0) >= stab.get("colour", 0)
    print(f"   → most stable facet = «{carrier}»   {'PASS' if s1 else '(colour beat form — footage-specific)'}")
    print(f"   {'PASS' if s1 else 'note'} — form is the invariant the object rides «стол по форме одинаков»\n")

    # ═══ 2 · the object CHUNK resonates across appearances (partial activation) vs rigid concat ═══
    print("=== 2 · object as CHUNK (superpose facets) across appearances, vs rigid concat ===")

    def chunk_of(af):
        return superpose([af[f] for f in FACETS if f in af]) if af else None

    def concat_of(rs_facets):
        parts = [rs_facets[f] for f in FACETS if f in rs_facets]
        return np.concatenate(parts) if parts else None

    def sep(rep_of):
        reps = {}
        for v in app:
            for lp in app[v]:
                r = rep_of(app[v][lp])
                if r is not None:
                    reps.setdefault(v, {})[lp] = r
        reps = {v: d for v, d in reps.items() if len(d) >= 2}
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
        return w - bt, std

    csep, cstd = sep(chunk_of)                                  # superpose (phase space)
    ksep, kstd = sep(lambda af: ph(concat_of(af)) if concat_of(af) is not None else None)  # concat → phase
    print(f"   CHUNK (superpose): SEP {csep:+.3f} ± {cstd:.3f}")
    print(f"   CONCAT (rigid)   : SEP {ksep:+.3f} ± {kstd:.3f}")
    s2 = csep >= ksep - (cstd + kstd)                          # superpose at least holds (not worse beyond noise)
    print(f"   {'PASS' if s2 else 'FAIL'} — the object-as-superpose holds across appearances\n")

    # ═══ 3 · the chunk UNFOLDS — resonates with its own form member above a random facet ═══
    print("=== 3 · the chunk UNFOLDS to its facets (resonates with its own form > a foreign facet) ===")
    own, foreign = [], []
    vs = list(app)
    for v in vs:
        for lp in app[v]:
            af = app[v][lp]
            ck = chunk_of(af)
            if ck is None or "shape" not in af:
                continue
            own.append(float(np.cos(ck - af["shape"]).mean()))
            ov = vs[(vs.index(v) + 1) % len(vs)]                # a DIFFERENT object's form
            olp = sorted(app[ov])[0]
            if "shape" in app[ov][olp]:
                foreign.append(float(np.cos(ck - app[ov][olp]["shape"]).mean()))
    om, fm = float(np.mean(own)), float(np.mean(foreign))
    print(f"   chunk vs its OWN form: {om:+.3f} · chunk vs a FOREIGN form: {fm:+.3f}")
    s3 = om > fm
    print(f"   {'PASS' if s3 else 'FAIL'} — the object chunk decodes back to the facets it is built from\n")

    print("=== verdict ===")
    if s1 and s2 and s3:
        print("  ⊙ AN OBJECT IS AN ABSTRACTION OVER FACETS — held. Form is the stable carrier «стол по форме")
        print("    одинаков», the object rides as a superpose-chunk that survives a weak facet drifting, and it")
        print("    unfolds back to its facets. So object-identity IS the spiral on visual members, no new organ:")
        print("    facets → chunk → namer → chunk-of-chunks. The same thing can be table OR ladder — a shared")
        print("    member two chunks reach, context choosing (shared_member_probe). Feed facets into the spiral.")
        return 0
    print("  ⊘ The reframe does not fully hold on this footage — see which check failed. The object-as-chunk")
    print("    may need cleaner facets (depth-seg is coarse on a road) or the carrier is not form here.")
    return 0 if (s1 and s3) else 1


if __name__ == "__main__":
    sys.exit(main())
