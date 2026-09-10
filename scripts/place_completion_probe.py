"""place_completion_probe — is a place ONE allocentric frame completed across visits, and what carries
«это одно место» across a big HEADING change: the layout, or a recurring OBJECT anchor?

Igor's reframe (2026-07-21): «я одним проходом смотрел налево, другим направо, но на основе знания что
это одно место, картина дополнялась». A place is one allocentric frame, filled sector by sector across
visits, glued by a KNOWN object held while the fovea is on an unknown one; «знакомое якорит незнакомое».

Measured on carla_wander — a LONG autopilot free-roam that revisits MANY distinct junctions from
different approaches (the route captures excluded this on purpose; the completion arc needs exactly it).
Per DISTINCT spot (8 m cell), one representative closest-approach pass-pair, so the n is independent
places — not the pseudo-replicated pair-count that inflated the loop-closure demo. The null is
POOL-MATCHED (a single far frame, same 3-fixation budget as the signal) — the earlier region-null was
bigger than the signal and buried it.

  A · IDENTITY across heading — do the two passes of a spot share a view? split by heading-diff.
  B · does a recurring OBJECT bridge the heading gap — best cross-pass match vs a pool-matched far frame?
  D · is the bridge the CORNER (novelty vs the weather), or a durable-but-generic member?
  E · do the passes share ONLY the anchor (top match ≫ 2nd) — disjoint sectors, so combining COMPLETES?

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/place_completion_probe.py [capture_name]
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
from process.saccade import saccade  # noqa: E402
from scripts.episode_bind_probe import _Eye, OBJ_SEEDS, N_FIX  # noqa: E402

CAPTURE = sys.argv[1] if len(sys.argv) > 1 else "carla_wander"
DATA = os.path.join(_ROOT, "media", CAPTURE)
TWO_PI = 2 * np.pi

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



def scan_pos(frames):
    eye = _Eye()
    projs = {s: BeliefCore(n_units=_SCENE_UNITS, seed=s) for s in OBJ_SEEDS}
    out = []
    for i in range(len(frames)):
        im = np.asarray(frames[i], dtype=float)
        v = eye.see_place(im, **_drive(eye, i)).get("view")

        def foveate(frame, gaze):
            try:
                return None, 0.0, eye._visual_features(frame, gaze)
            except Exception:
                return None, 0.0, None
        try:
            fxs = saccade(im, foveate, n_fixations=N_FIX, bias=None)
        except Exception:
            fxs = []
        h, w = im.shape[:2]
        objs = []
        for f in fxs:
            env = (f.get("features") or {}).get("envelope")
            if env is None:
                continue
            objs.append(dict(pos=(f["pos"][0] / max(1, w), f["pos"][1] / max(1, h)),
                             ph={s: np.asarray(projs[s]._project(env), dtype=float) for s in OBJ_SEEDS}))
        out.append(dict(i=i, view=v, objs=objs))
    return out


def add_novelty(rows):
    weather = {s: None for s in OBJ_SEEDS}
    for r in rows:
        for o in r["objs"]:
            novs = []
            for s in OBJ_SEEDS:
                ph, w = o["ph"][s], weather[s]
                if w is None:
                    weather[s] = ph.copy()
                    novs.append(1.0)
                else:
                    novs.append(max(0.0, 1.0 - float(np.cos(ph - w).mean())))
                    weather[s] = np.angle(0.98 * np.exp(1j * w) + 0.02 * np.exp(1j * ph)) % TWO_PI
            o["nov"] = float(np.mean(novs))
    return rows


def obj_sim(o1, o2):
    return float(np.mean([np.cos(o1["ph"][s] - o2["ph"][s]).mean() for s in OBJ_SEEDS]))


def matches(a, b, nov_bar=None):
    """Sorted object-match list between two frames' fixations (best first). nov_bar keeps distinctive
    members only. [] if either side empty."""
    A = [o for o in a["objs"] if nov_bar is None or o["nov"] >= nov_bar]
    B = [o for o in b["objs"] if nov_bar is None or o["nov"] >= nov_bar]
    if not A or not B:
        return []
    return sorted((obj_sim(x, y) for x in A for y in B), reverse=True)


def find_crossings(poses, gap=30, radius=8.0):
    xy, yaw, n = poses[:, :2], poses[:, 2], len(poses)
    return [(i, j, abs(((yaw[i] - yaw[j] + 180.0) % 360.0) - 180.0), float(np.hypot(*(xy[i] - xy[j]))))
            for i in range(n) for j in range(i + gap, n) if np.hypot(*(xy[i] - xy[j])) < radius]


def cluster_spots(cr, xy, cell=8.0):
    """Group crossing pairs into distinct spatial cells; per spot keep the CLOSEST-approach pair as its
    representative (best-aligned revisit), and its heading-diff."""
    spots = {}
    for i, j, dh, d in cr:
        key = tuple(np.round((xy[i] + xy[j]) / 2 / cell).astype(int))
        s = spots.setdefault(key, [])
        s.append((d, i, j, dh))
    reps = []
    for pairs in spots.values():
        d, i, j, dh = min(pairs, key=lambda t: t[0])
        reps.append((i, j, dh))
    return reps


def cohend(a, b):
    a, b = np.asarray(a), np.asarray(b)
    p = float(np.sqrt((a.var() + b.var()) / 2)) or 1e-9
    return (a.mean() - b.mean()) / p


def main():
    fp, pp = os.path.join(DATA, "frames.npy"), os.path.join(DATA, "poses.npy")
    if not all(os.path.exists(f) for f in (fp, pp)):
        print(f"  [SKIP] no capture in media/{CAPTURE} — run scripts/carla_wander_capture.py")
        return 1
    frames = np.load(fp, mmap_mode="r")
    poses = np.load(pp)
    xy = poses[:, :2]
    reps = cluster_spots(find_crossings(poses), xy)
    dh_all = np.array([r[2] for r in reps])
    print(f"{CAPTURE} — {len(frames)} frames · {len(reps)} DISTINCT revisit spots "
          f"(heading-diff median {np.median(dh_all):.0f}° [{dh_all.min():.0f}–{dh_all.max():.0f}°])")
    diff = [(i, j, dh) for i, j, dh in reps if dh > 60]      # the completion case
    same = [(i, j, dh) for i, j, dh in reps if dh < 45]      # layout should handle these
    print(f"   heading-DIFFERENT (>60°): {len(diff)} spots · same-heading (<45°): {len(same)} spots\n")

    rows = add_novelty(scan_pos(frames))
    nov_bar = float(np.median([o["nov"] for r in rows for o in r["objs"]]))
    rng = np.random.default_rng(7)

    def far_frames(i, k=8):
        out = []
        for _ in range(60):
            m = int(rng.integers(len(rows)))
            if abs(m - i) > 30 and np.hypot(*(xy[i] - xy[m])) > 20.0 and rows[m]["objs"]:
                out.append(m)
                if len(out) >= k:
                    break
        return out

    # ═══ A · identity across heading ═══
    def fork_rate(group):
        n = sum(1 for i, j, _ in group
                if rows[i]["view"] and rows[i]["view"] == rows[j]["view"])
        return n, len(group)
    sd, nd = fork_rate(diff)
    ss, ns = fork_rate(same)
    print("=== A · does place-identity (layout) survive the heading change? ===")
    print(f"   heading-DIFFERENT spots sharing a view: {sd}/{nd}  ·  same-heading spots: {ss}/{ns}")
    print(f"   → layout is {'HEADING-BOUND' if nd and sd <= 0.2 * nd else 'heading-invariant'} "
          f"(same-heading merges, heading-different forks)\n")

    # ═══ B · does a recurring OBJECT bridge the heading gap? (pool-matched null) ═══
    sig, null, anch_nov, corner_sig, e_anchor, e_second = [], [], [], [], [], []
    per_spot = []      # (heading-diff, bridge, this spot's null-mean) — to split by turn vs reversal
    for i, j, dh in diff:
        ms = matches(rows[i], rows[j])
        if not ms:
            continue
        sig.append(ms[0])
        e_anchor.append(ms[0])
        e_second.append(ms[1] if len(ms) > 1 else ms[0])
        spot_null = []
        for m in far_frames(i):
            mm = matches(rows[i], rows[m])
            if mm:
                null.append(mm[0])
                spot_null.append(mm[0])
        per_spot.append((dh, ms[0], float(np.mean(spot_null)) if spot_null else np.nan))
        cs = matches(rows[i], rows[j], nov_bar=nov_bar)
        if cs:
            corner_sig.append(cs[0])
        # novelty of the anchor pair
        A = rows[i]["objs"]
        B = rows[j]["objs"]
        best = max(((obj_sim(x, y), x["nov"], y["nov"]) for x in A for y in B), key=lambda t: t[0])
        anch_nov.append(0.5 * (best[1] + best[2]))
    sig, null = np.array(sig), np.array(null)
    print("=== B · does a recurring object bridge the heading gap? (pool-matched far-frame null) ===")
    print(f"   bridge {sig.mean():.3f} ± {sig.std():.3f} (n={len(sig)} spots) · "
          f"null {null.mean():.3f} ± {null.std():.3f}")
    print(f"   excess {sig.mean() - null.mean():+.3f}  ({cohend(sig, null):+.2f}σ)  "
          f"→ {'object BRIDGES across independent places' if cohend(sig, null) >= 0.5 else 'no bridge'}")
    ps = np.array([(d, b, nm) for d, b, nm in per_spot if not np.isnan(nm)])
    print("   split by heading-diff (bridge − this-spot's own null) — a 90° TURN keeps a corner in view,")
    print("   a 180° REVERSAL shows the other face:")
    for lo, hi in [(60, 100), (100, 140), (140, 181)]:
        sel = (ps[:, 0] >= lo) & (ps[:, 0] < hi)
        if int(sel.sum()) >= 2:
            ex = ps[sel, 1] - ps[sel, 2]
            print(f"     {lo:3d}-{hi:3d}°: n={int(sel.sum()):2d}  excess {ex.mean():+.3f} ± {ex.std():.3f}")
        else:
            print(f"     {lo:3d}-{hi:3d}°: n={int(sel.sum()):2d}  (too few)")
    print()

    # ═══ D · corner or durable-generic? ═══
    cbar = float(null.mean())
    print("=== D · is the bridge the CORNER (distinctive) or a durable-generic member? ===")
    print(f"   anchor novelty median {np.median(anch_nov):.3f} vs all-median {nov_bar:.3f} "
          f"({'distinctive' if np.median(anch_nov) > nov_bar else 'generic'})")
    if corner_sig:
        cs = np.array(corner_sig)
        print(f"   corner-only bridge {cs.mean():.3f} vs null {null.mean():.3f} → {cohend(cs, null):+.2f}σ "
              f"(raw {cohend(sig, null):+.2f}σ) — {'corner carries it' if cohend(cs, null) >= 0.5 else 'novelty weakens it → DURABILITY bridges, not novelty'}\n")

    # ═══ E · disjoint sectors — anchor ≫ 2nd (≈ null) ═══
    ea, es = np.array(e_anchor), np.array(e_second)
    print("=== E · do the passes share ONLY the anchor (disjoint sectors)? ===")
    print(f"   anchor {ea.mean():.3f} · 2nd match {es.mean():.3f} · null {null.mean():.3f}")
    e_disjoint = (ea.mean() - es.mean()) >= 0.4 * (sig.mean() - null.mean()) and es.mean() <= null.mean() + null.std()
    print(f"   → {'shared anchor, the rest at background = DISJOINT sectors, the frame COMPLETES' if e_disjoint else 'the 2nd also matches — passes re-view more than they complete'}\n")

    print("=== verdict ===")
    a_forks = bool(nd) and sd <= 0.2 * nd
    b_bridges = cohend(sig, null) >= 0.5
    print(f"  A layout forks by heading: {'YES' if a_forks else 'no'}  ·  "
          f"B object bridges (n={len(sig)} places): {'YES' if b_bridges else 'no'}  ·  "
          f"E disjoint/completes: {'YES' if e_disjoint else 'no'}")
    if a_forks and b_bridges and e_disjoint:
        print("  ⊙ COMPLETION HOLDS across independent places: the layout forks a place by heading, a")
        print("    recurring OBJECT reunites the fragments, and the rest is disjoint — a revisit COMPLETES.")
        print("    Build: a persistent place-frame keyed by its recurring object-anchor (durability, not")
        print(f"    novelty — D says {'novelty' if np.median(anch_nov) > nov_bar else 'a durable-generic member'} carries it), each visit registering its sector.")
    return 0 if (a_forks and b_bridges) else 1


if __name__ == "__main__":
    sys.exit(main())
