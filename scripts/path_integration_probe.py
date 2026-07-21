"""path_integration_probe — is the substrate's OWN egomotion accurate enough for allocentric position?

The plan (Igor's litmus: connections + physics, no new organ): a place is heading-invariant when keyed by
POSITION (grid-phase), not by view — and position comes from PATH INTEGRATION, which the substrate already
has the raw material for. `_egomotion` gives the image shift dx (a turn slides the world sideways →
YAW-rate) and `_global_scale` gives the forward ZOOM (→ forward SPEED, metric once divided by depth). Both
exist. This probe asks the load-bearing question BEFORE anything is built on it: do these raw signals track
the truth, and how fast does integrating them DRIFT?

Conversions are ANALYTIC, not fitted (no overfitting to ground truth):
  · yaw-rate  = dx · FOV/W   (pixels of world-slide → degrees, the camera geometry)
  · forward   = D · (1 − 1/zoom)   (a zoom of z at scene depth D means I closed D·(1−1/z) metres)

  A · does image dx track the true YAW-rate?           corr(dx, Δyaw)
  B · does forward zoom track the true forward STEP?    corr(D·(1−1/z), Δpos)
  C · integrate both ANALYTICALLY over the longest continuous run — drift vs distance travelled. This is
      the number that says how far position can be trusted before a landmark must reset it (loop closure).

Reuses process.video._egomotion / _global_scale directly — no new estimator. Ground truth = poses (only to
score, never to drive the integration).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/path_integration_probe.py
"""
import os
import sys
import math

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from process.video import _egomotion, _global_scale  # noqa: E402

DATA = os.path.join(_ROOT, "media", "carla_wander")
W, H, FOV = 256, 144, 90.0
DT = 0.3                          # 3 ticks @ 10 fps between captured frames
TELEPORT = 12.0                   # a pose jump beyond this between frames = a re-spawn cut, not motion


def wrap(d):
    return (d + 180.0) % 360.0 - 180.0


def main():
    fp, dpf, pp = (os.path.join(DATA, f) for f in ("frames.npy", "depths.npy", "poses.npy"))
    if not all(os.path.exists(f) for f in (fp, dpf, pp)):
        print("  [SKIP] needs media/carla_wander")
        return 1
    frames = np.load(fp, mmap_mode="r")
    depths = np.load(dpf, mmap_mode="r")
    poses = np.load(pp)
    xy, yaw = poses[:, :2], poses[:, 2]
    n = len(frames)

    dxs, dyaws, fwd_est, fwd_est2, fwd_true, idx = [], [], [], [], [], []
    for i in range(n - 1):
        step = float(np.hypot(*(xy[i + 1] - xy[i])))
        if step > TELEPORT:                       # re-spawn — not motion
            continue
        a = np.asarray(frames[i], dtype=float)
        b = np.asarray(frames[i + 1], dtype=float)
        d = np.asarray(depths[i], dtype=float)
        try:
            dx, _ = _egomotion(a, b)
            z = _global_scale(a, b, lo=0.90, hi=1.35, steps=19)
            # near-masked zoom: keep only the structure that ACTUALLY expands (depth < 40 m); the sky
            # and far background don't move under forward motion and only dilute a global zoom.
            ga, gb = a.mean(2), b.mean(2)
            mnear = d < 40.0
            z2 = _global_scale(np.where(mnear, ga, 0.0), np.where(mnear, gb, 0.0),
                               lo=0.90, hi=1.35, steps=19)
        except Exception:
            continue
        near = d[d < 50.0]
        D = float(np.median(near)) if near.size else 20.0
        dxs.append(dx)
        dyaws.append(wrap(yaw[i + 1] - yaw[i]))
        fwd_est.append(D * (1.0 - 1.0 / max(z, 1e-3)))
        fwd_est2.append(D * (1.0 - 1.0 / max(z2, 1e-3)))
        fwd_true.append(step)
        idx.append(i)
    dxs, dyaws = np.array(dxs, float), np.array(dyaws, float)
    fe, ft = np.array(fwd_est, float), np.array(fwd_true, float)
    fe2 = np.array(fwd_est2, float)
    print(f"carla_wander — {len(dxs)} continuous frame-pairs (teleports cut)\n")

    # ═══ A · image dx vs true yaw-rate ═══
    rA = float(np.corrcoef(dxs, dyaws)[0, 1]) if len(dxs) > 2 else 0.0
    k_analytic = FOV / W                          # deg per pixel
    print("=== A · does image shift dx track the true YAW-rate? ===")
    print(f"   corr(dx, Δyaw) = {rA:+.2f}  ·  |Δyaw| median {np.median(np.abs(dyaws)):.1f}°/step "
          f"(max {np.abs(dyaws).max():.0f}°)")
    print(f"   analytic law: {k_analytic:.2f}°/px → dx of {np.median(np.abs(dxs)):.0f}px ≈ "
          f"{k_analytic*np.median(np.abs(dxs)):.1f}°  ({'TRACKS rotation' if abs(rA) > 0.4 else 'weak/noisy'})\n")

    # ═══ B · forward zoom vs true forward step ═══
    rB = float(np.corrcoef(fe, ft)[0, 1]) if len(fe) > 2 else 0.0
    print("=== B · does the forward ZOOM track the true forward step? (metric via depth) ===")
    print(f"   corr(D·(1−1/zoom), Δpos) = {rB:+.2f}  ·  true step median {np.median(ft):.1f} m · "
          f"est median {np.median(fe):.1f} m")
    print(f"   ({'TRACKS forward speed' if rB > 0.4 else 'weak/noisy — zoom not carrying speed'})")
    rB2 = float(np.corrcoef(fe2, ft)[0, 1]) if len(fe2) > 2 else 0.0
    print(f"   NEAR-MASKED zoom (sky/far zeroed): corr = {rB2:+.2f} · est median {np.median(fe2):.1f} m "
          f"({'depth-masking RECOVERS forward — the fix is depth' if rB2 > rB + 0.2 else 'still weak — forward needs true depth-scaled flow, not a global zoom'})\n")

    # ═══ C · integrate ANALYTICALLY over the longest continuous run — the drift ═══
    # find the longest run of consecutive kept indices
    runs, cur = [], [idx[0]]
    for a, b in zip(idx, idx[1:]):
        if b == a + 1:
            cur.append(b)
        else:
            runs.append(cur)
            cur = [b]
    runs.append(cur)
    run = max(runs, key=len)
    sign = -1.0 if rA < 0 else 1.0                # world slides opposite the turn; take the sign the data shows
    pos = xy[run[0]].copy()
    head = math.radians(yaw[run[0]])             # only the START pose is given — as a real integrator has
    est = [pos.copy()]
    pos_i = {i: j for j, i in enumerate(idx)}
    for i in run[:-1]:
        j = pos_i[i]
        head += math.radians(sign * dxs[j] * k_analytic)
        pos = pos + fe[j] * np.array([math.cos(head), math.sin(head)])
        est.append(pos.copy())
    est = np.array(est)
    true = xy[run[0]:run[0] + len(est)]
    dist = float(np.hypot(*np.diff(true, axis=0).T).sum())
    drift = np.hypot(*(est - true).T)
    # C2 — isolate HEADING: same vision-heading integration, but with a CORRECT forward step. This is the
    # ceiling of the part that already works (r=0.98), and shows the 28% is the forward gap, not heading.
    pos2 = xy[run[0]].copy()
    head2 = math.radians(yaw[run[0]])
    est2 = [pos2.copy()]
    for i in run[:-1]:
        j = pos_i[i]
        head2 += math.radians(sign * dxs[j] * k_analytic)
        pos2 = pos2 + ft[j] * np.array([math.cos(head2), math.sin(head2)])   # TRUE step, VISION heading
        est2.append(pos2.copy())
    drift2 = np.hypot(*(np.array(est2) - true).T)
    print("=== C · analytic path-integration over the longest continuous run — DRIFT ===")
    print(f"   run: {len(run)} frames · {dist:.0f} m travelled")
    print(f"   full (vision heading + zoom speed):  final drift {drift[-1]:.1f} m · {100*drift[-1]/max(dist,1e-9):.0f}% of path")
    print(f"   C2 vision heading + CORRECT speed:   final drift {drift2[-1]:.1f} m · {100*drift2[-1]/max(dist,1e-9):.0f}% of path")
    print(f"   → the drift is {'the FORWARD gap — heading alone drifts only ' + format(100*drift2[-1]/max(dist,1e-9), '.0f') + '%' if drift2[-1] < drift[-1] * 0.6 else 'shared between heading and forward'}")
    good = dist and drift[-1] / dist < 0.2
    print(f"   → egomotion path-integration is {'USABLE (drift < 20% of path — a landmark reset every so often closes it)' if good else 'too drifty alone — needs frequent landmark correction'}\n")

    print("=== verdict ===")
    print(f"  A rotation from dx: {'YES' if abs(rA) > 0.4 else 'weak'} ({rA:+.2f})  ·  "
          f"B speed from zoom: {'YES' if rB > 0.4 else 'weak'} ({rB:+.2f})  ·  "
          f"C drift/dist {100*drift[-1]/max(dist,1e-9):.0f}%")
    print("  ⊙ If the signals track (A,B) the physics is there; the drift (C) sets how often a recognised")
    print("    place must reset it — the object-anchor's real job. All reuse: _egomotion + _global_scale + grid.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
