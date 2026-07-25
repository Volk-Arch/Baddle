"""track_category_probe — does the CONTINUITY floor (object file) hand the chunk-machine a cleaner element?

Igor's frame (this session): object-identity is chunk-of-chunks for VIDEO, but with an extra floor UNDER
the text spiral — because a raw view is not stable (front⊥back ~0.3), superpose of raw views is «муть», so
first a continuity floor (object file = ObjectTracker RIDE along a track) must stitch the stream into ONE
stable proto; only THEN does the proto aggregate into a category by the ordinary chunk-superpose.
per-view settle FAILED (object_identity_drive: 28% < 32% null). This asks the physical prerequisite:

  does a RIDE-stabilised PROTO separate objects (same place → same thing) better than the raw VIEW it is
  built from?

If yes, the continuity floor gives the chunk-machine the stable element the raw stream never did — the
missing bottom rung of the video spiral. If no, continuity does not buy separation in this footage and the
gap is elsewhere. Ground truth is the POSE (a place seen again across laps holds its characteristic object)
— the same anchor object_identity_drive used, so the numbers are comparable.

Needs media/carla_route (4 laps). Run:
  PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/track_category_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from core.belief_core import BeliefCore  # noqa: E402
from process.saccade import saccade  # noqa: E402
from process.video import ObjectTracker  # noqa: E402
from scripts.episode_bind_probe import DATA, _Eye  # noqa: E402


def scan_envelopes(frames, lap):
    """One eye-pass → per-frame attended-object ENVELOPES (feature space, un-projected — the tracker rides
    in feature space) with the place view id and lap. The distinctive attended object = the envelope
    furthest from the running weather mean (the corner, as object_identity picks it)."""
    eye = _Eye()
    rows, weather, n = [], None, 0
    for i in range(len(frames)):
        im = np.asarray(frames[i], dtype=float)
        v = eye.see_place(im).get("view")
        if v is None:
            continue
        envs = []

        def foveate(crop):
            try:
                f = eye._visual_features(crop)
                envs.append(np.asarray(f["envelope"], dtype=float))
            except Exception:
                pass
            return None, 0.0, None
        try:
            saccade(im, foveate, n_fixations=3, prev=None, bias=None)
        except Exception:
            pass
        if not envs:
            continue
        for e in envs:                                          # track the running «weather» (background)
            weather = e.copy() if weather is None else 0.98 * weather + 0.02 * e
            n += 1
        # the distinctive object = the fixation whose envelope is furthest from the weather
        dist = max(envs, key=lambda e: float(np.linalg.norm(e - weather)))
        rows.append(dict(i=i, lap=int(lap[i]), view=v, env=dist))
    return rows


def main():
    fp = os.path.join(DATA, "frames.npy")
    if not os.path.exists(fp):
        print(f"  [SKIP] needs a capture in {os.path.basename(DATA)}")
        return 1
    frames = np.load(fp, mmap_mode="r")
    poses = np.load(os.path.join(DATA, "poses.npy"))
    lap = poses[:, 3].astype(int)
    print(f"{os.path.basename(DATA)} — {len(frames)} frames, laps {sorted(set(lap.tolist()))}\n")
    rows = scan_envelopes(frames, lap)

    # group attended objects into APPEARANCES (view seen within one lap) — the track the object file rides
    appear = {}
    for r in rows:
        appear.setdefault((r["view"], r["lap"]), []).append(r["env"])
    # keep views that recur across ≥2 laps (ground-truth pairs)
    by_view = {}
    for (v, lp), envs in appear.items():
        by_view.setdefault(v, {})[lp] = envs
    multi = {v: d for v, d in by_view.items() if len(d) >= 2}
    print(f"{len(rows)} attended objects · {len(appear)} appearances · {len(multi)} views on ≥2 laps\n")
    if len(multi) < 4:
        print("  INCONCLUSIVE — too few recurring views to measure separation")
        return 1

    proj = BeliefCore(n_units=128, seed=13)

    def phase(vec):
        return proj._project(np.asarray(vec, dtype=float))

    def single_rep(envs):                                      # PER-VIEW: one raw envelope (what object_identity fed)
        return phase(envs[len(envs) // 2])

    def view_rep(envs):                                        # AGGREGATE: mean of the appearance's envelopes (no RIDE)
        return phase(np.mean(envs, axis=0))

    def proto_rep(envs):                                       # CONTINUITY: RIDE a fresh object file along the appearance
        t = ObjectTracker(n_units=128, lr=0.25, bar=0.0, seed=13)   # bar 0 → one object (this track), pure RIDE
        oid = None
        for e in envs:
            oid, _, _ = t.observe(e, allow_new=True)
        return phase(t._protos[oid]) if oid is not None and t._protos else phase(np.mean(envs, axis=0))

    def separation(rep_fn):
        """within-view (same place, different lap) resonance MINUS between-view — how much the
        representative tells same-object from different-object. Returns (within, between, sep, sep_std)
        where sep_std propagates the spread of BOTH pools (so «gain» can be judged against noise, not a
        made-up bar — the probe's own house rule: measure your target's spread before calling it big)."""
        reps = {v: {lp: rep_fn(envs) for lp, envs in d.items()} for v, d in multi.items()}
        within, between = [], []
        vs = list(reps)
        for v in vs:
            lps = sorted(reps[v])
            for a in range(len(lps)):
                for b in range(a + 1, len(lps)):
                    within.append(float(np.cos(reps[v][lps[a]] - reps[v][lps[b]]).mean()))
        for a in range(len(vs)):
            for b in range(a + 1, len(vs)):
                la, lb = sorted(reps[vs[a]])[0], sorted(reps[vs[b]])[0]
                between.append(float(np.cos(reps[vs[a]][la] - reps[vs[b]][lb]).mean()))
        w, bt = float(np.mean(within)), float(np.mean(between))
        sep_std = float(np.sqrt(np.var(within) / max(1, len(within)) + np.var(between) / max(1, len(between))))
        return w, bt, w - bt, sep_std

    sw, sb, ssep, sstd = separation(single_rep)                # per-view (object_identity's input)
    vw, vb, vsep, vstd = separation(view_rep)                  # aggregate (mean per appearance)
    pw, pb, psep, pstd = separation(proto_rep)                 # continuity (RIDE)
    agg_gain = vsep - ssep                                     # what AGGREGATION buys over one view
    cont_gain = psep - vsep                                    # what RIDE buys over plain mean
    agg_noise = float(np.sqrt(sstd ** 2 + vstd ** 2))
    cont_noise = float(np.sqrt(vstd ** 2 + pstd ** 2))
    print("=== separation: same place → same object, above different places ===")
    print(f"   PER-VIEW (1 raw): within {sw:+.3f} · between {sb:+.3f} · SEP {ssep:+.3f} ± {sstd:.3f}")
    print(f"   AGGREGATE (mean): within {vw:+.3f} · between {vb:+.3f} · SEP {vsep:+.3f} ± {vstd:.3f}")
    print(f"   CONTINUITY(RIDE): within {pw:+.3f} · between {pb:+.3f} · SEP {psep:+.3f} ± {pstd:.3f}")
    print(f"   aggregation gain (mean − per-view): {agg_gain:+.3f}  (noise ±{agg_noise:.3f})")
    print(f"   continuity  gain (RIDE − mean)    : {cont_gain:+.3f}  (noise ±{cont_noise:.3f})\n")

    print("=== verdict ===")
    agg_real = agg_gain > 2 * agg_noise
    cont_real = cont_gain > 2 * cont_noise
    if agg_real and not cont_real:
        print("  ⊙ The lever is AGGREGATION, not continuity. Pooling an object's recurrences (even a plain")
        print("    mean per appearance) separates it far better than a single view — the roadmap form")
        print(f"    («агрегирование рекурренций как адрес места») confirmed (+{agg_gain:.2f} over per-view).")
        print("    RIDE adds nothing over the mean here — a drive-by grows the corner but never ORBITS it,")
        print("    so continuity = smoothing, not front→back binding (that wants motion AROUND the object,")
        print("    the robot horizon). BUILD: feed the appearance-AGGREGATE (not per-view) into the chunk-")
        print("    machine; the continuity floor is real biology but idles until the body can circle a thing.")
    elif cont_real:
        print("  ⊙ RIDE-continuity separates beyond the plain mean — the object file earns its floor. Feed")
        print("    protos into `accrete_window`.")
    else:
        print(f"  ⊘ Neither aggregation ({agg_gain:+.3f}) nor continuity ({cont_gain:+.3f}) clears its noise —")
        print("    the separation seen is not from pooling. The gap is the projection/feature or the high")
        print("    between-floor (+0.47, everything correlates): DECORRELATION, not this path.")
    return 0 if (agg_real or cont_real) else 1


if __name__ == "__main__":
    sys.exit(main())
