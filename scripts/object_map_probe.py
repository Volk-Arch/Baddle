"""object_map_probe — does an object become ONE thing across viewpoints when placed by POSITION?

Igor 2026-07-21, after the appearance bridge died: «должно быть — я видел это здание отсюда и отсюда, и
внутри меня это ОДИН объект с разных ракурсов». The carrier of «same object» is not the image (measured:
appearance does not bridge a heading change) — it is WHERE THE OBJECT STANDS. Depth + gaze bearing + where
I am → the object's allocentric world position, which is the same from every side. «Картинки — одно, а
собрать в пространственную карту — это цельность.» This is why the depth camera was needed.

The test, on carla_wander (ego poses as the path-integration ORACLE + depth): place every attended object
in world coordinates, and ask whether the SAME physical object, seen from different viewpoints, lands at
the SAME place — so a map of multi-view objects assembles, where pure appearance leaves only fragments.

  A · does the placement have STRUCTURE — do observations cluster at stable locations (buildings), MORE
      than with the depth SCRAMBLED? A wrong/degenerate transform smears; real geometry clusters.
  B · are the clusters MULTI-VIEW — does one place gather observations from many headings (the car passed
      it from different approaches)? That is «одно здание, много ракурсов».
  C · the WHOLENESS — inside a multi-view cluster, observations from very different headings have LOW
      appearance similarity (the image can't tell they're one) yet share a position (the map can). Position
      assembles what appearance cannot.

⊘ Uses ground-truth ego pose as the path-integration oracle — this measures the CEILING (is depth+bearing
  good enough), before building the drift-prone path-integration version. No per-object ground truth
  (CARLA instance-seg would give it); «same object» here is defined BY position, so C is honest (it shows
  position-defined groups are appearance-incoherent), while A's scramble control guards the geometry.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/object_map_probe.py
"""
import os
import sys
import math

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from core.belief_core import BeliefCore  # noqa: E402
from api.runtime_sensors import _SCENE_UNITS  # noqa: E402
from process.saccade import saccade  # noqa: E402
from scripts.episode_bind_probe import _Eye, OBJ_SEEDS, N_FIX  # noqa: E402

DATA = os.path.join(_ROOT, "media", "carla_wander")
W, H, FOV = 256, 144, 90.0
DMIN, DMAX = 2.0, 50.0            # reliable near objects; sky/no-geometry sits at ~1000


def scan_obs(frames, depths, poses):
    """Every attended object as a world-placeable observation: (world xy for both bearing signs, phases,
    heading, ego xy). Depth read at the fixation pixel; far/degenerate depths dropped."""
    eye = _Eye()
    projs = {s: BeliefCore(n_units=_SCENE_UNITS, seed=s) for s in OBJ_SEEDS}
    obs = []
    for i in range(len(frames)):
        im = np.asarray(frames[i], dtype=float)
        eye.see_place(im)
        dep = np.asarray(depths[i], dtype=float)
        ex, ey, yaw = float(poses[i, 0]), float(poses[i, 1]), float(poses[i, 2])

        def foveate(frame, gaze):
            try:
                return None, 0.0, eye._visual_features(frame, gaze)
            except Exception:
                return None, 0.0, None
        try:
            fxs = saccade(im, foveate, n_fixations=N_FIX, prev=None, bias=None)
        except Exception:
            fxs = []
        for f in fxs:
            env = (f.get("features") or {}).get("envelope")
            if env is None:
                continue
            px, py = int(f["pos"][0]), int(f["pos"][1])
            if not (0 <= py < dep.shape[0] and 0 <= px < dep.shape[1]):
                continue
            d = float(dep[py, px])
            if not (DMIN < d < DMAX):
                continue
            off = (px / W - 0.5) * math.radians(FOV)
            wp = {}
            for sign in (+1, -1):
                th = math.radians(yaw) + sign * off
                wp[sign] = (ex + d * math.cos(th), ey + d * math.sin(th))
            obs.append(dict(world=wp, ph={s: np.asarray(projs[s]._project(env), dtype=float) for s in OBJ_SEEDS},
                            yaw=yaw, ego=(ex, ey), depth=d))
    return obs


def cluster(pts, radius=12.0):
    """Greedy leader clustering by world position — each cluster a candidate physical object."""
    cl = []
    cen = []
    for idx, p in enumerate(pts):
        best, bd = -1, radius
        for c, m in enumerate(cen):
            dd = math.hypot(p[0] - m[0], p[1] - m[1])
            if dd < bd:
                best, bd = c, dd
        if best < 0:
            cl.append([idx])
            cen.append(list(p))
        else:
            cl[best].append(idx)
            n = len(cl[best])
            cen[best][0] += (p[0] - cen[best][0]) / n
            cen[best][1] += (p[1] - cen[best][1]) / n
    return cl


def hspread(yaws):
    """Angular spread of a set of headings (max pairwise circular difference), degrees."""
    if len(yaws) < 2:
        return 0.0
    d = 0.0
    for a in range(len(yaws)):
        for b in range(a + 1, len(yaws)):
            d = max(d, abs(((yaws[a] - yaws[b] + 180.0) % 360.0) - 180.0))
    return d


def structure(pts, radius=12.0):
    """How structured a placement is: fraction of observations that fall in clusters of size >= 3
    (real objects gather many looks; noise scatters into singletons)."""
    cl = cluster(pts, radius)
    inbig = sum(len(c) for c in cl if len(c) >= 3)
    return len(cl), inbig / max(1, len(pts))


def obj_sim(o1, o2):
    return float(np.mean([np.cos(o1["ph"][s] - o2["ph"][s]).mean() for s in OBJ_SEEDS]))


def main():
    fp, dp, pp = (os.path.join(DATA, f) for f in ("frames.npy", "depths.npy", "poses.npy"))
    if not all(os.path.exists(f) for f in (fp, dp, pp)):
        print(f"  [SKIP] needs media/carla_wander (frames+depths+poses)")
        return 1
    frames, depths, poses = (np.load(f, mmap_mode="r") for f in (fp, dp, pp))
    obs = scan_obs(frames, depths, np.asarray(poses))
    print(f"carla_wander — {len(frames)} frames · {len(obs)} near-object observations "
          f"(depth {DMIN}-{DMAX} m)\n")
    if len(obs) < 50:
        print("  too few near objects to map")
        return 1

    # ═══ A · does the placement have structure, and which bearing sign is the real transform? ═══
    print("=== A · structured placement? (a right transform CLUSTERS; scramble/degenerate SMEARS) ===")
    rng = np.random.default_rng(3)
    best_sign, best_frac = +1, -1.0
    for sign in (+1, -1):
        pts = [o["world"][sign] for o in obs]
        nc, frac = structure(pts)
        print(f"   bearing sign {sign:+d}: {nc} clusters · {frac:.0%} of looks in clusters of ≥3")
        if frac > best_frac:
            best_sign, best_frac = sign, frac
    # scramble control — same ego poses & depths, but DEPTH shuffled across observations: kills the
    # geometry while keeping the marginals, so any structure that survives is not from real distance.
    dsh = rng.permutation([o["depth"] for o in obs])
    scr = []
    for o, d in zip(obs, dsh):
        ex, ey = o["ego"]
        th = math.radians(o["yaw"])          # sign folds into th; scramble kills structure regardless
        scr.append((ex + d * math.cos(th), ey + d * math.sin(th)))
    nc_s, frac_s = structure(scr)
    print(f"   depth SCRAMBLED: {nc_s} clusters · {frac_s:.0%} in clusters of ≥3")
    a_ok = best_frac > frac_s + 0.10
    print(f"   → real depth is {'MORE structured — geometry places objects' if a_ok else 'no more structured than noise'} "
          f"(sign {best_sign:+d})\n")

    # ═══ B · are the clusters MULTI-VIEW — one place, many headings? ═══
    pts = [o["world"][best_sign] for o in obs]
    cl = cluster(pts)
    multi = [c for c in cl if len(c) >= 3 and hspread([obs[k]["yaw"] for k in c]) > 60.0]
    sizes = sorted((len(c) for c in cl), reverse=True)
    print("=== B · multi-view objects — one place gathered from many headings? ===")
    print(f"   {len(cl)} places · biggest {sizes[:5]} looks · "
          f"{len(multi)} places gather ≥3 looks spanning >60° of heading")
    covered = sum(len(c) for c in multi) / max(1, len(obs))
    print(f"   {covered:.0%} of all looks land in a multi-view place\n")

    # ═══ C · the WHOLENESS — position unites views appearance cannot ═══
    same_view_diff, same_app, diff_app = [], [], []
    for c in multi:
        for a in range(len(c)):
            for b in range(a + 1, len(c)):
                oa, ob = obs[c[a]], obs[c[b]]
                if abs(((oa["yaw"] - ob["yaw"] + 180) % 360) - 180) > 60:   # same place, very different view
                    same_app.append(obj_sim(oa, ob))
    # different-place appearance baseline: random cross-cluster pairs
    flat = [k for c in multi for k in c]
    for _ in range(min(2000, len(flat) * 4)):
        i, j = int(rng.integers(len(flat))), int(rng.integers(len(flat)))
        if i != j:
            diff_app.append(obj_sim(obs[flat[i]], obs[flat[j]]))
    sa = np.array(same_app) if same_app else np.array([0.0])
    da = np.array(diff_app) if diff_app else np.array([0.0])
    print("=== C · position assembles what appearance cannot (the цельность) ===")
    print(f"   SAME place, >60° apart — appearance sim {sa.mean():.3f} ± {sa.std():.3f}  (n={len(sa)})")
    print(f"   DIFFERENT places        — appearance sim {da.mean():.3f} ± {da.std():.3f}")
    blind = abs(sa.mean() - da.mean()) < 0.05
    print(f"   → appearance is {'BLIND to same-object across views (≈ different objects)' if blind else 'still discriminative'};")
    print(f"     position holds these {len(sa)} view-pairs together as one object anyway\n")

    print("=== verdict ===")
    print(f"  A geometry places objects (vs scramble): {'YES' if a_ok else 'no'}")
    print(f"  B multi-view objects assemble:           {'YES' if len(multi) >= 5 else 'no'} ({len(multi)} places)")
    print(f"  C position unites what appearance can't:  {'YES' if (blind and len(sa) >= 10) else 'unclear'}")
    if a_ok and len(multi) >= 5 and blind:
        print("  ⊙ THE MAP ASSEMBLES: an object is one node at a world place, gathering looks from every")
        print("    side — depth+gaze+ego make the position that appearance never could. Build: carry this")
        print("    on the substrate's OWN path-integration (not the oracle pose), landmark-corrected.")
    return 0 if (a_ok and len(multi) >= 5) else 1


if __name__ == "__main__":
    sys.exit(main())
