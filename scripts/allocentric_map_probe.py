"""allocentric_map_probe — the biologically-correct place code: ONE allocentric map, egocentric views
registered into it by HEAD-DIRECTION (the retrosplenial transform), not N viewpoint-locked views.

The chain that led here (all measured this session): appearance forks across heading (+0.08σ); metric
position drifts (28-40%); a durable object-bag loses to layout (41% vs 77%). What the brain actually does
(Byrne-Becker-Burgess retrosplenial model; boundary-vector cells; O'Keefe/Moser): store the place
ALLOCENTRICALLY and transform the incoming egocentric view into that frame using the HEAD-DIRECTION signal
before matching. The substrate has the head-direction (path_integration_probe: dx→yaw, r=0.98) and depth
(distance to boundaries — a BVC range profile). So: a view's boundary profile, placed at ABSOLUTE bearing =
heading + column-bearing, lands in the SAME allocentric bin from any approach — one map, filled from every
side. Novel arcs (what was never in view — behind me) stay a real limit, as they are for a person.

  A · does HEAD-DIRECTION registration make different-heading views AGREE? For a place, do two frames'
      allocentric range profiles match on the arc they SHARE — where the egocentric profiles (heading-
      locked) do not?
  B · recognition: a test view's arc vs each place's accumulated allocentric map — allocentric vs the
      egocentric baseline, split by whether the heading was covered.

⊘ Uses ground-truth heading (the r=0.98 substrate head-direction would sit just under this ceiling). Depth →
  a per-column near-range (the nearest boundary in each direction), capped at 50 m; sky/far dropped.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/allocentric_map_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

DATA = os.path.join(_ROOT, "media", "carla_wander")
W, H, FOV = 256, 144, 90.0
COLS = 32                       # bearing bins across the 90° view
ABINS = 36                      # allocentric bins over 360° (10° each)
CELL = 10.0
DCAP = 50.0


def range_profile(depth):
    """Nearest-boundary range per bearing column (a 1-D BVC scan). Median of the near half of each column,
    capped; a column that is all sky/far → NaN (no boundary seen that way)."""
    d = np.asarray(depth, dtype=float)
    cols = np.array_split(np.arange(W), COLS)
    prof = np.full(COLS, np.nan)
    for k, cc in enumerate(cols):
        v = d[:, cc].ravel()
        v = v[v < DCAP]
        if v.size > 5:
            prof[k] = float(np.median(np.sort(v)[: max(1, v.size // 2)]))   # nearest half = the boundary
    return prof


def allo_bins(prof, yaw):
    """Place each column's range at its ABSOLUTE bearing (heading + column offset) → (bin, value) pairs."""
    out = []
    for k in range(COLS):
        if np.isnan(prof[k]):
            continue
        bearing = yaw + (k / (COLS - 1) - 0.5) * FOV          # deg, allocentric
        b = int(round((bearing % 360.0) / (360.0 / ABINS))) % ABINS
        out.append((b, prof[k]))
    return out


def main():
    dpf, pp = os.path.join(DATA, "depths.npy"), os.path.join(DATA, "poses.npy")
    if not all(os.path.exists(f) for f in (dpf, pp)):
        print("  [SKIP] needs media/carla_wander")
        return 1
    depths, poses = np.load(dpf, mmap_mode="r"), np.load(pp)
    rows = []
    for i in range(len(depths)):
        prof = range_profile(depths[i])
        if np.isfinite(prof).sum() >= COLS // 3:
            rows.append(dict(pos=poses[i, :2], yaw=float(poses[i, 2]), ego=prof,
                             allo=allo_bins(prof, float(poses[i, 2]))))
    places = {}
    for r in rows:
        places.setdefault(tuple(np.round(r["pos"] / CELL).astype(int)), []).append(r)
    def spread(rs):
        y = [r["yaw"] for r in rs]
        return max((abs(((a - b + 180) % 360) - 180) for a in y for b in y), default=0.0)
    places = {k: v for k, v in places.items() if len(v) >= 6 and spread(v) > 60.0}
    print(f"carla_wander — {len(rows)} frames · {len(places)} places (≥6 frames, >60° spread)\n")
    if len(places) < 5:
        print("  too few multi-heading places")
        return 1
    keys = list(places)
    rng = np.random.default_rng(3)
    train, test = {}, {}
    for k in keys:
        v = list(places[k])
        rng.shuffle(v)
        c = max(2, len(v) // 2)
        train[k], test[k] = v[:c], v[c:]

    # ═══ A · does head-direction registration make different-heading views AGREE? ═══
    def ego_agree(a, b):
        m = np.isfinite(a["ego"]) & np.isfinite(b["ego"])
        return float(np.mean(np.abs(a["ego"][m] - b["ego"][m]))) if m.sum() >= 4 else np.nan

    def allo_agree(a, b):
        da, db = dict(a["allo"]), dict(b["allo"])
        sh = set(da) & set(db)
        return float(np.mean([abs(da[x] - db[x]) for x in sh])) if len(sh) >= 3 else np.nan

    ego_d, allo_d = [], []
    for k in keys:
        v = places[k]
        for a in range(len(v)):
            for b in range(a + 1, len(v)):
                if abs(((v[a]["yaw"] - v[b]["yaw"] + 180) % 360) - 180) > 60:   # different-heading pair
                    e, al = ego_agree(v[a], v[b]), allo_agree(v[a], v[b])
                    if not np.isnan(e):
                        ego_d.append(e)
                    if not np.isnan(al):
                        allo_d.append(al)
    print("=== A · do different-heading views of a place AGREE on their shared arc? (range error, m) ===")
    print(f"   EGOCENTRIC (heading-locked): {np.mean(ego_d):.1f} m mismatch  (n={len(ego_d)})")
    print(f"   ALLOCENTRIC (head-dir registered): {np.mean(allo_d):.1f} m  (n={len(allo_d)})")
    reg = np.mean(allo_d) < np.mean(ego_d) - 1.0
    print(f"   → head-direction {'REGISTERS them into one map (shared arc agrees)' if reg else 'does not help agreement'}\n")

    # ═══ B · recognition — allocentric map vs egocentric baseline ═══
    def place_map(rs):
        acc = {}
        for r in rs:
            for b, val in r["allo"]:
                acc.setdefault(b, []).append(val)
        return {b: float(np.mean(v)) for b, v in acc.items()}
    amap = {k: place_map(train[k]) for k in keys}

    def allo_score(r, k):
        m = amap[k]
        sh = [(val, m[b]) for b, val in r["allo"] if b in m]
        return -np.mean([abs(a - c) for a, c in sh]) if len(sh) >= 3 else -1e9

    def ego_score(r, k):
        best = 1e9
        for t in train[k]:
            mm = np.isfinite(r["ego"]) & np.isfinite(t["ego"])
            if mm.sum() >= 4:
                best = min(best, float(np.mean(np.abs(r["ego"][mm] - t["ego"][mm]))))
        return -best

    def recog(scorer):
        ok = cov_ok = cov_n = nov_ok = nov_n = tot = 0
        for k in keys:
            for r in test[k]:
                tot += 1
                hit = int(max(keys, key=lambda kk: scorer(r, kk)) == k)
                ok += hit
                covered = any(abs(((r["yaw"] - t["yaw"] + 180) % 360) - 180) < 45 for t in train[k])
                if covered:
                    cov_n += 1
                    cov_ok += hit
                else:
                    nov_n += 1
                    nov_ok += hit
        return ok / max(1, tot), cov_ok / max(1, cov_n), nov_ok / max(1, nov_n), cov_n, nov_n
    ch = 1.0 / len(keys)
    e = recog(ego_score)
    a = recog(allo_score)
    print(f"=== B · recognition (chance {ch:.0%}) ===")
    print(f"   {'representation':<22}{'all':>7}{'covered':>10}{'novel':>8}")
    print(f"   {'EGOCENTRIC range':<22}{e[0]:>7.0%}{e[1]:>10.0%}{e[2]:>8.0%}")
    print(f"   {'ALLOCENTRIC map':<22}{a[0]:>7.0%}{a[1]:>10.0%}{a[2]:>8.0%}   (cov n={a[3]}, nov n={a[4]})\n")

    print("=== verdict ===")
    print(f"  A head-direction registers views into one map: {'YES' if reg else 'no'}")
    print(f"  B allocentric ≥ egocentric recognition: {'YES' if a[0] >= e[0] - 0.02 else 'no'} ({a[0]:.0%} vs {e[0]:.0%})")
    print("  ⊙ Depth-geometry may be generic (§8: all streets alike) — then the map is heading-INVARIANT")
    print("    but weak on WHICH place; appearance registered the same way is the next content. The point")
    print("    here is the REGISTRATION: one allocentric map, not N views. Novel arcs stay a real limit.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
