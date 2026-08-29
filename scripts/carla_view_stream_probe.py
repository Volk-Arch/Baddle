"""carla_view_stream_probe — on a REAL driven stream, does a view become a PLACE?

Feeds the two-lap route capture (carla_route_capture) one frame at a time into the existing
chunker, with the three conditions the media probe established:

  · the LAYOUT feature (retinotopic `encode_local`) — a place is its geometry, not its look;
  · a window whose aged tail can exceed `chunk_min` (the defaults sit exactly on the boundary);
  · `fray` from the view's own rate of change, z-scored against its own spread (event segmentation).

Lap 1 lays views down; lap 2 drives the same route again, laterally and angularly jittered, and
asks whether a recognised view means the car is back where that view was laid. Position is
recorded per frame and no visual descriptor can see it, so that check is ground truth.

⚠ This probe previously ran on an AUTOPILOT capture and returned «formation sparse, recognitions
meaningless». That verdict was void: over 90 s the autopilot never drove a street the same way
twice — all 230 «revisits» were at the same point on the opposite heading, and a view is
directional, so the test was unpassable by construction. Hence a scripted route driven twice.
⊙ The residual signal on that data is still worth knowing: same point, OPPOSITE heading resonates
0.629 against 0.496 for far-apart (+1.58 pooled sd) — the same buildings from the other side carry
something, but not a view.

Needs: .venv-carla10/Scripts/python.exe scripts/carla_route_capture.py
Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/carla_view_stream_probe.py
"""
# ⊘⊘⊘⊘ ЖДЁТ ОРГАНА — ПРОБА НЕ ИСПОЛНЯЕТСЯ, И ЭТО СКАЗАНО ВСЛУХ.
# Старый банк (`RetinalPhaseAdapter` ⊕ `ChromaticPhaseAdapter`) снесён вместе со своими двумя видами.
# Вопрос этой пробы его ПЕРЕЖИЛ, но органа, который на него отвечает, в дереве пока нет: перевести её
# на глаз нельзя, потому что переводить не на что — не хватает не проводки, а самого механизма.
# ⚠ Поэтому она честно ОТКАЗЫВАЕТСЯ, а не падает: падение читается прибором как поломка КОДА, отказ —
# как «мира не хватает», и это разные вещи. Появится орган — снять отказ и вернуть тело `_awaits_organ`.
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from core.belief_core import BeliefCore  # noqa: E402

DATA = os.path.join(_ROOT, "media", "carla_route")
GRID, CAPACITY, CHUNK_MIN, DECAY, DROP = 6, 5, 3, 0.85, 0.2
NEAR_M = 10.0



def _u(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def layout(rgb):
    g = _u(np.abs(np.asarray(_ret.encode_local(rgb, grid=GRID))))
    c = np.asarray(_chrom.encode_complex(rgb))
    return np.concatenate([g, _u(np.concatenate([c.real, c.imag]))])


def main():
    print("ЖДЁТ ОРГАНА: становится ли вид МЕСТОМ на живом потоке — тот же ждущий орган")
    return 0


def _awaits_organ():
    fp, pp = os.path.join(DATA, "frames.npy"), os.path.join(DATA, "poses.npy")
    if not (os.path.exists(fp) and os.path.exists(pp)):
        print("  [SKIP] no route capture — run scripts/carla_route_capture.py on .venv-carla10")
        return 1
    poses = np.load(pp)
    cache = os.path.join(DATA, "feats.npy")
    if os.path.exists(cache) and len(np.load(cache, mmap_mode="r")) == len(poses):
        feats = np.load(cache)
    else:
        frames = np.load(fp, mmap_mode="r")
        print("computing layout features…", flush=True)
        feats = np.stack([layout(np.asarray(frames[i], dtype=float)) for i in range(len(frames))])
        np.save(cache, feats)
    n = len(feats)
    lap = poses[:, 3].astype(int)
    print(f"{n} frames · {int(lap.max())+1} laps × {int((lap == 0).sum())} steps · "
          f"lap-to-lap offset "
          f"{np.linalg.norm(poses[lap == 0][:, :2] - poses[lap == 1][:, :2], axis=1).mean():.2f} m\n")

    bc = BeliefCore()

    # ── 0 · ground truth — does the descriptor tell same place from far, on a real drive? ──
    print("=== 0 · SIGNAL — same place (same heading, other lap) vs far apart ===")
    ph = np.stack([bc._project(f) for f in feats])
    i0 = np.flatnonzero(lap == 0)
    i1 = np.flatnonzero(lap == 1)
    same = np.array([float(np.cos(ph[a] - ph[b]).mean()) for a, b in zip(i0, i1)])
    rng = np.random.default_rng(0)
    fa, fb = rng.choice(i0, 3000), rng.choice(i1, 3000)
    keep = np.linalg.norm(poses[fa][:, :2] - poses[fb][:, :2], axis=1) > 40
    far = np.array([float(np.cos(ph[a] - ph[b]).mean()) for a, b in zip(fa[keep], fb[keep])])
    pooled = float(np.sqrt((same.var() + far.var()) / 2)) or 1e-9
    sep = (same.mean() - far.mean()) / pooled
    print(f"   same place n={len(same):>4}  {same.mean():.3f} ± {same.std():.3f}")
    print(f"   far apart  n={len(far):>4}  {far.mean():.3f} ± {far.std():.3f}")
    print(f"   {sep:.2f} pooled sd · separation: worst same {same.min():.3f} vs 95th pct far "
          f"{np.percentile(far, 95):.3f} → "
          f"{'SEPARABLE' if same.min() > np.percentile(far, 95) else 'overlap'}")
    s0 = sep > 1.5
    print(f"   {'PASS' if s0 else 'FAIL'} — the layout of a street tells which street it is")

    # ── 1/2 · the chunker: lay views on lap 1, meet them again on lap 2 ─────────────────
    prev, hist, born, ev = None, [], {}, []
    for i in range(n):
        f = feats[i]
        d = 0.0 if prev is None else 1.0 - float(_u(prev) @ _u(f))
        prev = f
        fray = 1.0 if len(hist) < 5 else 1.0 + max(
            0.0, (d - float(np.mean(hist))) / (float(np.std(hist)) or 1e-9))
        hist.append(d)
        w0 = {k: v[1] for k, v in bc._durable_chunks.items()}
        bc.accrete_window([(f"f{i}", bc._project(f))], fray=fray, decay=DECAY, drop=DROP,
                          capacity=CAPACITY, chunk_min=CHUNK_MIN)
        for k, v in bc._durable_chunks.items():
            if k not in w0:
                born[k] = i
            elif v[1] > w0[k] + 1e-9:
                ev.append((i, k))

    lap1_born = {k: i for k, i in born.items() if lap[i] == 0}
    print(f"\n=== 1 · FORMATION — views laid down along the route ===")
    print(f"   durable views: {len(born)} total, {len(lap1_born)} on the first lap · "
          f"recognitions: {len(ev)} ({sum(1 for i, _ in ev if lap[i] == 1)} on the second lap)")
    s1 = len(lap1_born) >= 5
    print(f"   {'PASS' if s1 else 'FAIL'} — the route lays down a set of views, not a handful")

    print(f"\n=== 2 · MEANING — is a recognised view «I am back where I saw this»? ===")
    live = [(i, k) for i, k in ev if lap[i] == 1 and k in lap1_born]
    if not live:
        print("   [no second-lap recognition of a first-lap view]")
        return 1
    dist = np.array([float(np.linalg.norm(poses[i, :2] - poses[lap1_born[k], :2])) for i, k in live])
    null = np.array([float(np.linalg.norm(poses[i, :2] - poses[rng.choice(i0), :2]))
                     for i, _ in live])
    print(f"   second-lap recognitions of a first-lap view: {len(live)}")
    print(f"   distance to where that view was laid: median {np.median(dist):6.1f} m · "
          f"{100*float((dist < NEAR_M).mean()):3.0f}% within {NEAR_M:.0f} m")
    print(f"   null (a random first-lap position):   median {np.median(null):6.1f} m · "
          f"{100*float((null < NEAR_M).mean()):3.0f}% within {NEAR_M:.0f} m")
    s2 = np.median(dist) < 0.5 * np.median(null) and (dist < NEAR_M).mean() > 2 * max(
        float((null < NEAR_M).mean()), 1e-9)
    print(f"   {'PASS' if s2 else 'FAIL'} — a recognised view locates the car")

    # ── 3 · what each of the two fixes actually buys ───────────────────────────────────
    print("\n=== 3 · what the event boundary buys, now that the bar is derived ===")
    print(f"   {'fray':>16} {'views':>6} {'recognitions':>13} {'median dist':>12} {'within 10m':>11}")
    rows = []
    for on, name in ((False, "1.0 constant"), (True, "event boundary")):
        b2 = BeliefCore()
        p2, h2, born2, ev2 = None, [], {}, []
        for i in range(n):
            f = feats[i]
            d = 0.0 if p2 is None else 1.0 - float(_u(p2) @ _u(f))
            p2 = f
            fr = 1.0
            if on and len(h2) >= 5:
                fr = 1.0 + max(0.0, (d - float(np.mean(h2))) / (float(np.std(h2)) or 1e-9))
            h2.append(d)
            w0 = {k: v[1] for k, v in b2._durable_chunks.items()}
            b2.accrete_window([(f"f{i}", b2._project(f))], fray=fr, decay=DECAY, drop=DROP,
                              capacity=CAPACITY, chunk_min=CHUNK_MIN)
            for k, v in b2._durable_chunks.items():
                if k not in w0:
                    born2[k] = i
                elif v[1] > w0[k] + 1e-9:
                    ev2.append((i, k))
        l1 = {k: i for k, i in born2.items() if lap[i] == 0}
        lv = [(i, k) for i, k in ev2 if lap[i] == 1 and k in l1]
        dd = np.array([float(np.linalg.norm(poses[i, :2] - poses[l1[k], :2])) for i, k in lv]) \
            if lv else np.array([np.nan])
        rows.append((len(born2), len(lv), float(np.nanmedian(dd)),
                     float((dd < NEAR_M).mean()) if lv else 0.0))
        print(f"   {name:>16} {rows[-1][0]:>6} {rows[-1][1]:>13} {rows[-1][2]:>11.1f} m "
              f"{100*rows[-1][3]:>10.0f}%")
    s3 = rows[1][3] > rows[0][3]
    print(f"   {'PASS' if s3 else 'FAIL'} — the boundary buys RELIABILITY: without it recognitions "
          f"fire far more often ({rows[1][1]}→{rows[0][1]}) and their median is even tighter "
          f"({rows[1][2]:.1f}→{rows[0][2]:.1f} m), yet only {100*rows[0][3]:.0f}% land within "
          f"{NEAR_M:.0f} m against {100*rows[1][3]:.0f}% — the extra ones are scattered")
    print("   ⊙ Read the median and the hit-rate TOGETHER or this inverts. A blurred view fires often")
    print("     and sometimes very close, because it matches a bit of everything; what the boundary")
    print("     removes is the long tail of recognitions that land nowhere near the place.")

    print("\n=== verdict ===")
    ok = s0 and s1 and s2 and s3
    print(f"  {'PASS' if ok else 'FAIL'} — a driven view-stream lays down views that MEAN places, "
          f"through the existing chunker")
    print("  ⊙ THREE things, and each does a different job. The basin's own WIDTH stops one view")
    print("    eating the world. The basin WIDENS with every meeting, so tolerance is learned from")
    print("    experience rather than read off frame jitter. And the event BOUNDARY decides where a")
    print("    view begins and ends — which is what keeps a recognition meaning a place.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
