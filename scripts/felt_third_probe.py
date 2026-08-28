"""felt_third_probe — the «состояние» of (место ⊕ объект ⊕ состояние). Is there anything in it?

The episode binds place and object, and lays the felt moment beside them in context. But the felt
third has never been measured: on a teleported route the substrate's state barely moves, so there
was nothing to measure. There is a driven capture now — braking into corners, 0.2–10 m/s — so the
question can finally be asked, and it is NOT «should felt go into the merged phases». It is:

  ⊙⊙ IS THE FELT STATE AT A PLACE REPRODUCIBLE? If arriving at the same place feels the same way on
  a later lap — more than it resembles how other places feel — then state is a real third dimension
  of the episode and can key recall. If it is noise, putting it into the merge would actively HURT,
  because two visits to one place would stop being one episode.

  1 · Does the felt state vary at all while driving? A flat third is an empty one.
  2 · THE GATE — is it reproducible at a place, against a shuffled assignment of felt to places?
  3 · Report — WHAT does it track? Correlated against speed and turn rate, which is what the road
      actually does to a driver.

RESULT — the felt third is a STAMP, not a KEY. It moves (valence 0→1.03, chem alive), but the real
labelling reads +0.21σ against a null of +0.01 ± 0.28σ: the effect sits INSIDE the null's own spread.
An earlier run without the null read +0.61σ on the same data and the same code — the value bounces
within the null band from run to run, which is itself the answer.
⊙⊙ What it tracks instead is in test 3: `corr(valence, speed) = +0.32`. **The felt state follows the
DRIVING, not the PLACE** — and since laps are driven at deliberately different cruise speeds (as real
laps are), the same place feels different each time. So the doc's «место ⊕ объект ⊕ состояние» is
one term too generous: the episode is **(место ⊕ объект), STAMPED with state**. Binding state into
the merge would split one place into many episodes, which is the opposite of «крепнет повторами».
⊘ Therefore nothing to build. The felt stamp is already stored in episode context, where recall reads
it — for episodes whose object was recognised, which is what carries the text recall requires.

⚠ Driven through `VideoStream.feed_frame`, not `feed_visual_field`. The cross-frame surprise and its
appraisal live in the stream driver — inside a saccade scan the visual precision is deliberately
dropped (the eye's own efference), so feeding frames straight to the eye mutes the very signal this
probe is about. Measuring the felt third on the wrong path would have produced a confident «it is
empty» that was entirely the harness (`thin=False, parvo=False` is the documented lockstep tick).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/felt_third_probe.py [route]
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

_WHICH = (sys.argv[1] if len(sys.argv) > 1 else "drive").strip().lower()
DATA = os.path.join(_ROOT, "media",
                    "carla_route" if _WHICH.startswith("r") else "carla_full")


def main():
    fp = os.path.join(DATA, "frames.npy")
    if not os.path.exists(fp):
        print(f"  [SKIP] needs a capture in {os.path.basename(DATA)}")
        return 1
    from api.runtime import Runtime
    from process.stream import Stream as VideoStream   # ⊙ тик собран в один файл 08-28
    from core.phase_memory import phase_proximity

    frames = np.load(fp, mmap_mode="r")
    depths = np.load(os.path.join(DATA, "depths.npy"), mmap_mode="r")
    poses = np.load(os.path.join(DATA, "poses.npy"))
    lap = poses[:, 3].astype(int)
    yaw = poses[:, 2]
    speed = poses[:, 4] if poses.shape[1] > 4 else np.zeros(len(poses))
    turn = np.zeros(len(poses))
    turn[1:] = np.abs(((np.diff(yaw) + 180.0) % 360.0) - 180.0)
    laps = sorted(set(lap.tolist()))
    print(f"[{_WHICH}] {len(frames)} frames · laps {laps} · "
          f"speed {speed.min():.1f}–{speed.max():.1f} m/s\n")

    rt = Runtime(auto_load=False)
    # the substrate's own autonomous ride would feed `rt._video_stream` underneath this probe
    dr = getattr(rt, "_drive_run", None)
    if dr is not None:
        try:
            dr.stop()
        except Exception:
            pass
        rt._drive_run = None
    rt._video_stream = None
    rt.tick(2)
    vs = VideoStream(rt)
    rows = []
    for i in range(len(frames)):
        try:
            vs.feed_frame(np.asarray(frames[i], dtype=float),
                          depth=np.asarray(depths[i], dtype=float), dt=0.2)
        except Exception:
            try:
                vs.feed_frame(np.asarray(frames[i], dtype=float), dt=0.2)
            except Exception:
                continue
        # ⚠ SUBSTRATE TIME HAS TO ADVANCE. The chem SDE and the Kuramoto body evolve on `tick`, so
        # without it the felt state is frozen BY CONSTRUCTION — the first run of this probe read six
        # of seven state channels at exactly zero variance and valence at a flat 0.000, and that was
        # the harness, not the substrate. A frame arriving is not time passing.
        rt.tick(1)
        felt = rt._felt_context()
        sig = felt.get("state_phases")
        view = (getattr(rt, "_scene_last", None))
        if not sig or view is None:
            continue
        rows.append(dict(i=i, lap=int(lap[i]), view=view, sig=np.asarray(sig, dtype=float),
                         val=float(felt.get("valence") or 0.0),
                         chem=np.asarray(felt.get("chem") or [], dtype=float)))
    if len(rows) < 20:
        print(f"  [FAIL] only {len(rows)} frames produced a felt reading")
        return 1
    print(f"{len(rows)} frames carried both a place and a felt state\n")

    # ═══ 1 · does the felt state vary at all? ═══
    sigs = np.array([r["sig"] for r in rows])
    vals = np.array([r["val"] for r in rows])
    chem = np.array([r["chem"] for r in rows]) if rows[0]["chem"].size else None
    print("=== 1 · does the felt state move while driving? ===")
    print(f"   state signature: {sigs.shape[1]}-d · per-channel sd "
          f"{np.array2string(sigs.std(0), precision=3, floatmode='fixed')}")
    print(f"   valence: {vals.min():+.3f}–{vals.max():+.3f} (sd {vals.std():.3f})")
    if chem is not None:
        print(f"   chem sd: {np.array2string(chem.std(0), precision=3, floatmode='fixed')}")
    s1 = float(sigs.std(0).max()) > 0.01
    print(f"   {'PASS' if s1 else 'FAIL'} — there is something to measure\n")

    # ═══ 2 · THE GATE — is the felt state REPRODUCIBLE at a place? ═══
    def mean_sig(lst):
        a = np.array(lst)
        return np.arctan2(np.sin(a).mean(0), np.cos(a).mean(0))

    def separation(labels):
        """labels: frame index → view identity. Everything else about the run is held fixed."""
        by = {}
        for r, v in zip(rows, labels):
            by.setdefault(v, {}).setdefault(r["lap"], []).append(r["sig"])
        multi = [v for v, d in by.items() if len(d) >= 2]
        if len(multi) < 4:
            return None, len(multi)
        same, diff = [], []
        for v in multi:
            ls = sorted(by[v])
            same.append(phase_proximity(mean_sig(by[v][ls[0]]), mean_sig(by[v][ls[1]])))
        for v in multi:
            for w in multi:
                if v != w:
                    diff.append(phase_proximity(mean_sig(by[v][sorted(by[v])[0]]),
                                                mean_sig(by[w][sorted(by[w])[1]])))
        same, diff = np.array(same), np.array(diff)
        pooled = float(np.sqrt((same.var() + diff.var()) / 2)) or 1e-9
        return (same.mean() - diff.mean()) / pooled, len(multi)

    def relabelled(rng):
        """THE NULL, and the whole gate turns on it. The route is driven in the SAME ORDER every lap,
        so «the same place» is also «the same fraction of the way round» — a felt state with any slow
        drift or rhythm in it would look reproducible at a place while being about TIME. So: permute
        the view IDENTITIES within each lap independently. Every stretch keeps its length, its
        position in the lap and its felt trace; only the correspondence between laps is broken. If
        the null scores as well as the real labelling, this measures the clock, not the road."""
        out, per_lap = [None] * len(rows), {}
        for L in laps:
            vs_ = sorted({r["view"] for r in rows if r["lap"] == L})
            per_lap[L] = dict(zip(vs_, [vs_[k] for k in rng.permutation(len(vs_))]))
        for n, r in enumerate(rows):
            out[n] = per_lap[r["lap"]][r["view"]]
        return out

    print("=== 2 · is the felt state reproducible at a place? (the gate) ===")
    real, n_multi = separation([r["view"] for r in rows])
    s2 = False
    if real is None:
        print(f"   INCONCLUSIVE — only {n_multi} places were met on ≥2 laps\n")
    else:
        nulls = [separation(relabelled(np.random.default_rng(100 + k)))[0] for k in range(7)]
        nulls = [x for x in nulls if x is not None]
        nm = float(np.mean(nulls)) if nulls else 0.0
        ns = float(np.std(nulls)) if nulls else 0.0
        print(f"   {n_multi} places met on ≥2 laps")
        print(f"   real labelling            : {real:+.2f}σ")
        print(f"   view identities shuffled  : {nm:+.2f} ± {ns:.2f}σ  (same laps, same stretches,"
              f" same felt — only WHICH place is which is broken)")
        s2 = real > 0.5 and real > nm + 2 * max(ns, 1e-9)
        if s2:
            print("   PASS — arriving somewhere FEELS like that place, and it is the PLACE that "
                  "carries it rather than the clock\n")
        else:
            print("   FAIL — the felt state at a place is NOT reproducible: the real labelling sits "
                  "inside\n          the null's own spread, so how it feels here says nothing about "
                  "WHERE here is\n")

    # ═══ 3 · report — what does the felt state actually track? ═══
    print("=== 3 · what does it track? (report) ===")
    sp = np.array([speed[r["i"]] for r in rows])
    tn = np.array([turn[r["i"]] for r in rows])
    mag = np.linalg.norm(np.stack([np.cos(sigs), np.sin(sigs)], -1).mean(1), axis=-1)
    for name, x in (("speed", sp), ("turn rate", tn)):
        if x.std() > 1e-9:
            print(f"   corr(|state|, {name:>9}) = {np.corrcoef(mag, x)[0, 1]:+.2f}   "
                  f"corr(valence, {name:>9}) = {np.corrcoef(vals, x)[0, 1]:+.2f}")
    print()

    print("=== verdict ===")
    print(f"  felt state moves: {'PASS' if s1 else 'FAIL'} · "
          f"reproducible at a place: {'PASS' if s2 else 'FAIL'}")
    print("  ⊙ This asks whether the third dimension EXISTS, not whether to put it in the merge.")
    print("    Merging on a state that is not reproducible would split one place into many episodes.")
    return 0 if (s1 and s2) else 1


if __name__ == "__main__":
    sys.exit(main())
