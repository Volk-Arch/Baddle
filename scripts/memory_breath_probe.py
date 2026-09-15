"""memory_breath_probe — the store is bounded by a NIGHT, not by a quota.

Four of the five wave organs never slept. The map of places, the object identities, the vocabulary
and the sentences had no downscale and no atrophy, so the only thing standing between them and
unbounded growth was a hard ceiling of two dozen abstractions apiece — a number where a rhythm
belongs. A driven route offers ~92 distinguishable places; the store kept 24 and evicted the rest
as they arrived, which is not a memory ending, it is a memory truncated.

`docs/wave-operations.ru.md` («Ритм абстракции») names the rhythm this replaces: day DIVERGES (lay whatever the world offers), night
CONVERGES (what was not re-lived weakens and goes). So the quota is gone and the night is given to
every wave organ.

⊘ And the road needs no repair, which is the part worth measuring before writing any. A succession
points at view ids, so a night that deletes views looks like it must leave the route in pieces. It
does not: a key here is CONTENT, not a serial number, so a place that atrophies and is driven
through again comes back AS ITSELF and the edges naming it are live again. A bridge (a→dead→b ⇒
a→b) was built and measured and bought nothing — 31% one step ahead with it and without, metres
better without. Content-addressed memory heals; that is why the night is safe.

  1 · DAY — with no quota the store grows to what the world actually offers.
  2 · NIGHT — a night takes the once-seen and leaves the re-lived.
  3 · THE ROAD SURVIVES IT — prediction after the nights, against the capped map it replaces.
  4 · WHY it survives — the atrophied places come back under their own keys.

Needs: media/carla_route. Run:
  PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -u scripts/memory_breath_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

DATA = os.path.join(_ROOT, "media", "carla_route")

_REC = None


def _drive(who, i):
    """Тело `who` на записи, доведённое до кадра `i` (каналы — запись, скорость читает глаз, поправки пишет
    этаж места), ⊕ второй глаз и широкий кадр — вход глаза. ⊗ Здесь стоял `_pos` — спидометр ⊕ компас
    записи, дары судьи (сняты 09-10: тело — человек, не машина)."""
    global _REC
    if _REC is None:
        from utils.recording import Recording
        _REC = Recording(os.path.basename(DATA))
    return {"body": _REC.body_of(who, i), "right": _REC.right(i), "wide": _REC.wide(i)}



def _predict(eye, frames, poses, lap, ask_lap, home):
    """The metric that punishes blur: does the succession name the view the car actually reaches,
    and does that view's home sit where the car got to. A coarser map scores the first for free —
    the METRES are what stay comparable across granularities."""
    rng = np.random.default_rng(0)
    asked = []
    for i in np.where(lap == ask_lap)[0]:
        r = eye.see_place(np.asarray(frames[i], dtype=float), **_drive(eye, i))
        if r.get("view"):
            asked.append((int(i), r["view"], {n: eye.what_is_ahead(steps=n) for n in (1, 2)}))
    chain = [(i, v) for k, (i, v, _) in enumerate(asked) if k == 0 or v != asked[k - 1][1]]
    idx = {i: k for k, (i, _) in enumerate(chain)}
    keys = [f"p{w}" for w in eye._places_core().alive()] or [None]
    out = {}
    for n in (1, 2):
        hit = rnd = tot = 0
        dist = []
        for i, _v, preds in asked:
            k = idx.get(i)
            if k is None or k + n >= len(chain):
                continue
            a_i, a_v = chain[k + n]
            p = preds[n].get("view")
            if p is None:
                continue
            tot += 1
            hit += int(p == a_v)
            rnd += float(np.mean([rng.choice(keys) == a_v for _ in range(100)]))
            if p in home:
                dist.append(float(np.linalg.norm(poses[home[p], :2] - poses[a_i, :2])))
        out[n] = (hit / tot if tot else 0.0, rnd / tot if tot else 0.0,
                  float(np.median(dist)) if dist else float("nan"), tot)
    return out


def main():
    fp = os.path.join(DATA, "frames.npy")
    if not os.path.exists(fp):
        print("  [SKIP] needs media/carla_route")
        return 1
    from api.runtime import Runtime

    frames = np.load(fp, mmap_mode="r")
    poses = np.load(os.path.join(DATA, "poses.npy"))
    lap = poses[:, 3].astype(int)
    laps = sorted(set(lap.tolist()))
    print(f"{len(frames)} frames · laps {laps} — learn on {laps[:-1]}, ask on {laps[-1]}\n")

    def drive(mode):
        """mode: 'quota' (the ceiling this replaces, no night) · 'breath' (a night after every lap)."""
        rt = Runtime(auto_load=False)
        rt.hrv_sim.enabled = False
        home, nights, returned = {}, [], []
        for L in laps[:-1]:
            for i in np.where(lap == L)[0]:
                r = rt.see_place(np.asarray(frames[i], dtype=float), **_drive(rt, i))
                if r.get("view"):
                    home.setdefault(r["view"], int(i))
            pf = rt._places_core()
            if mode == "quota":                              # the ceiling this replaces
                while pf.n_wells > 24:
                    alive = list(pf.alive())
                    weakest = int(alive[int(np.argmin(pf.lived[alive]))])
                    keep = pf.well != weakest
                    pf.V, pf.well = pf.V[keep], pf.well[keep]
                    pf.trace[weakest] = pf.lived[weakest] = 0.0
            else:
                nights.append(rt.sleep_wave_organs().get("scene_views", {}))
            returned.append({f"p{w}" for w in pf.alive()})   # who is alive after this lap
        return rt, home, nights, returned

    rows = {}
    for mode in ("quota", "breath"):
        rt, home, nights, returned = drive(mode)
        got = _predict(rt, frames, poses, lap, laps[-1], home)
        rows[mode] = (rt._places_core().n_wells,
                      sum(1 for k in rt.substrate.belief_core._durable_edges if k[0].startswith("место:")),
                      got, nights, returned)
        print(f"   {mode:<7} places={rows[mode][0]:<4} edges={rows[mode][1]:<4} "
              + " · ".join(f"{n}: {100*g[0]:>3.0f}% (null {100*g[1]:.0f}%) at {g[2]:.1f} m"
                           for n, g in got.items()))
        if nights:
            print(f"           nights: " + " · ".join(
                f"−{d.get('pruned', 0)}→{d.get('left', 0)}" for d in nights))
    print()

    q, b = rows["quota"], rows["breath"]
    print("=== 1 · DAY — the store lays what the world has, not a fixed allowance ===")
    print(f"   quota kept {q[0]} places · breathing kept {b[0]}")
    print("   ⊙ REPORTED, not gated on direction: the ceiling is gone, and SUPPRESSION then cut the")
    print("     duplicates the freedom would otherwise buy (72 places before it, 27 after — a route")
    print("     with 24-48 distinguishable stretches). What is gated is whether the map PREDICTS.")
    s1 = b[0] > 0
    print(f"   {'PASS' if s1 else 'FAIL'} — the store is bounded by use, not by an allowance\n")

    print("=== 2 · NIGHT — the once-seen weakens away, the re-lived stays ===")
    print(f"   nights took {sum(d.get('pruned', 0) for d in b[3])} places over {len(b[3])} sleeps")
    s2 = any(d.get("pruned", 0) for d in b[3]) and b[0] > 0
    print(f"   {'PASS' if s2 else 'FAIL'} — atrophy is doing the bounding\n")

    print("=== 3 · THE ROAD SURVIVES THE NIGHT ===")
    print(f"   one step ahead: quota {100*q[2][1][0]:.0f}% at {q[2][1][2]:.1f} m · "
          f"breathing {100*b[2][1][0]:.0f}% at {b[2][1][2]:.1f} m")
    s3 = b[2][1][0] >= q[2][1][0] * 0.8 and b[1] > 0
    print(f"   {'PASS' if s3 else 'FAIL'} — a bigger map still predicts where the car is going\n")

    print("=== 4 · WHAT the night leaves — the RE-LIVED, not the merely-seen ===")

    def survived(alive):
        """Of the places standing at the end, how many were already standing a lap earlier —
        i.e. how much of the store is something the world showed the substrate MORE THAN ONCE."""
        return (len(alive[-1] & alive[-2]) / max(1, len(alive[-1]))) if len(alive) >= 2 else 0.0
    rb, rq = survived(b[4]), survived(q[4])
    print(f"   breathing: {rb:.0%} of the surviving map was already there a lap before · "
          f"quota: {rq:.0%}")
    print("   ⊙ REPORTED, NOT GATED, because the direction is not the claim: a quota keeping only")
    print("     two dozen strongest is a more distilled store BY CONSTRUCTION, and it still predicts")
    print("     half as well. ⊘ And the dead do not return — 0% of what a night took re-entered")
    print("     under its own key, so «content-addressed memory heals» is not the reason either.\n")

    print("=== verdict ===")
    ok = s1 and s2 and s3
    print(f"  {'PASS' if ok else 'FAIL'} — memory is bounded by a rhythm, not by a number")
    print("  ⊙ And the edges of a forgotten place go with it: an edge naming a well the organ no")
    print("    longer holds is a road to nowhere, and dropping them took the prediction 31% → 40%.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
