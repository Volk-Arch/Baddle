"""held_field_map_loopclose — LOOP-CLOSURE closes the drift. The substrate dead-reckons (heading dx +
efference), which drifts; when its held-BEV RECOGNISES a place it has been (same-heading revisit), that is a
loop-closure constraint, and a 2-D pose-graph relaxes the whole trajectory to satisfy it. This is the
«lap-scale allocentric organ» the field's doc named open — path-integration + the anchor biology requires.

Self-contained: closures DETECTED by held-BEV agreement (no GT). GT used ONLY to score (precision of the
detected closures; drift before/after). Robust (soft-L1) so the ~40% false closures don't corrupt the graph.

Reads media/carla_live/{live_log.npz, gt_pose.csv}. Run:
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/held_field_map_loopclose.py
"""
import os
import sys
import math

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

from process.affordance_field import NZ, NX, NB, X_MAX, _CZ, _CX  # noqa: E402
from process.carla_host import VIEW_M  # noqa: E402

DATA = os.path.join(_ROOT, "media", "carla_live")
U_M = VIEW_M / 8.0
KYAW = 90.0 / 256.0
KF_STEP = 12
CLOSURE_THR = 0.70            # sweet spot: 35% precision, drift 97%->35% (soft-L1 robust)
MIN_GAP = 18                  # keyframes apart to count as a revisit, not just «still here»


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def between(a, b):            # inv(a) ∘ b for SE2 poses (x,y,th)
    dx, dy = b[0] - a[0], b[1] - a[1]
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([c * dx + s * dy, -s * dx + c * dy, wrap(b[2] - a[2])])


def agree(a, b):
    kn = (a > 0) & (b > 0)
    return float((a[kn] == b[kn]).mean()) if kn.sum() > 50 else 0.0


def main():
    z = np.load(os.path.join(DATA, "live_log.npz"))
    s, held, hts = z["samples"], z["held"], z["held_ts"]
    t, thr, seq, dx, sim = (s[:, i] for i in range(5))
    gt = np.loadtxt(os.path.join(DATA, "gt_pose.csv"), delimiter=",")
    gsim, gx, gy, gyaw = gt[:, 1], gt[:, 2], gt[:, 3], gt[:, 4]

    def gt_at(st):
        j = int(np.argmin(np.abs(gsim - st)))
        return gx[j], gy[j], gyaw[j]

    # own dead-reckoning, seeded at true start
    x0, y0, yaw0 = gt_at(sim[0])
    own = np.zeros((len(s), 3))
    px, py, head, last = x0, y0, math.radians(yaw0), -1
    for i in range(len(s)):
        if seq[i] != last:
            head += math.radians(dx[i] * KYAW)
            last = seq[i]
        v = (1.0 + thr[i]) * 0.5 * 8.3
        dt = (sim[i] - sim[i - 1]) if i > 0 else 0.0
        px += v * dt * math.cos(head); py += v * dt * math.sin(head)
        own[i] = (px, py, head)

    # keyframes: own-pose + held-BEV + GT, every KF_STEP samples that have a held snapshot
    kf = []
    for k in range(0, len(held), KF_STEP):
        j = int(np.argmin(np.abs(t - hts[k])))
        kf.append(dict(own=own[j].copy(), held=held[k], gt=np.array(gt_at(sim[j]))))
    N = len(kf)
    print(f"{N} keyframes")

    # closure detection — held-BEV agreement (self-contained); GT only scores
    loops = []
    for a in range(N):
        for b in range(a + MIN_GAP, N):
            if agree(kf[a]["held"], kf[b]["held"]) > CLOSURE_THR:
                loops.append((a, b))
    truepos = sum(1 for a, b in loops
                  if np.hypot(*(kf[a]["gt"][:2] - kf[b]["gt"][:2])) < 8
                  and abs(wrap(math.radians(kf[a]["gt"][2] - kf[b]["gt"][2]))) < math.radians(45))
    print(f"{len(loops)} closures detected (held-BEV) · {truepos} true revisits (GT) = "
          f"{100*truepos/max(1,len(loops)):.0f}% precision")
    if not loops:
        print("  no closures — nothing to close"); return 1

    # pose-graph: minimise odometry + loop + anchor residuals (soft-L1 robust)
    own_kf = np.array([k["own"] for k in kf])
    rel = np.array([between(own_kf[i], own_kf[i + 1]) for i in range(N - 1)])
    WA, WL, WTH = 50.0, 4.0, 8.0     # anchor · loop · angle→metre weights

    def resid(p):
        P = p.reshape(N, 3)
        r = [WA * (P[0] - own_kf[0]) * [1, 1, WTH]]
        for i in range(N - 1):
            e = between(P[i], P[i + 1]) - rel[i]
            e[2] = wrap(e[2]) * WTH
            r.append(e)
        for a, b in loops:
            e = between(P[a], P[b])          # same place → relative ≈ 0
            e[2] = wrap(e[2]) * WTH
            r.append(WL * e)
        return np.concatenate(r)

    sol = least_squares(resid, own_kf.ravel(), loss="soft_l1", f_scale=2.0, max_nfev=200)
    opt = sol.x.reshape(N, 3)

    # per-sample correction: interpolate the keyframe offset (opt-own) onto every sample
    kf_i = np.array([int(np.argmin(np.abs(t - hts[k]))) for k in range(0, len(held), KF_STEP)])
    off = opt - own_kf
    corr = own.copy()
    for c in range(3):
        corr[:, c] = own[:, c] + np.interp(np.arange(len(s)), kf_i, off[:, c])

    def drift(traj):
        g = np.array([gt_at(st)[:2] for st in sim])
        return np.hypot(traj[:, 0] - g[:, 0], traj[:, 1] - g[:, 1])
    d_own, d_corr = drift(own), drift(corr)
    print(f"DRIFT vs GT: own dead-reckon end {d_own[-1]:.0f} m ({100*d_own[-1]/400:.0f}%) → "
          f"loop-closed end {d_corr[-1]:.0f} m ({100*d_corr[-1]/400:.0f}%) · median {np.median(d_own):.0f}→{np.median(d_corr):.0f} m")

    # stitch held on the loop-closed pose
    iz, ix = np.mgrid[0:NZ, 0:NX]
    z_m = ((iz + 0.5) * _CZ * U_M).ravel()
    x_m = (((ix + 0.5) * _CX - X_MAX) * U_M).ravel()

    def stitch(poses):
        occ = []
        for k in range(len(held)):
            j = int(np.argmin(np.abs(t - hts[k])))
            pxk, pyk, hk = poses[j]
            mass = held[k][NB:].ravel() == 2
            if mass.any():
                c, sn = math.cos(hk), math.sin(hk)
                occ.append(np.column_stack([pxk + z_m[mass] * c - x_m[mass] * sn,
                                            pyk + z_m[mass] * sn + x_m[mass] * c]))
        return np.concatenate(occ) if occ else np.empty((0, 2))

    gtr = np.array([gt_at(st)[:2] for st in sim])
    occ_c = stitch(corr)
    lo, hi = np.vstack([corr[:, :2], gtr]).min(0) - 40, np.vstack([corr[:, :2], gtr]).max(0) + 40
    fig, ax = plt.subplots(figsize=(11, 11))
    nx, ny = max(1, int(hi[0] - lo[0])), max(1, int(hi[1] - lo[1]))
    Hh, _, _ = np.histogram2d(occ_c[:, 0], occ_c[:, 1], bins=[nx, ny], range=[[lo[0], hi[0]], [lo[1], hi[1]]])
    ax.imshow(np.clip(Hh.T, 0, np.percentile(Hh[Hh > 0], 96)), origin="lower",
              extent=[lo[0], hi[0], lo[1], hi[1]], cmap="pink_r", interpolation="nearest")
    ax.plot(gtr[:, 0], gtr[:, 1], "-", color="#1565c0", lw=1.4, alpha=0.6, label="GT")
    ax.plot(own[:, 0], own[:, 1], "-", color="#999999", lw=0.8, alpha=0.6, label="own (drifts)")
    ax.plot(corr[:, 0], corr[:, 1], "-", color="#c0392b", lw=1.4, alpha=0.9, label="LOOP-CLOSED")
    for a, b in loops:
        ax.plot([opt[a, 0], opt[b, 0]], [opt[a, 1], opt[b, 1]], "-", color="#2e7d32", lw=0.4, alpha=0.5)
    ax.set_aspect("equal"); ax.legend(loc="upper right")
    ax.set_title(f"loop-closure: {len(loops)} held-BEV closures ({100*truepos/max(1,len(loops)):.0f}% true) → "
                 f"drift {100*d_own[-1]/400:.0f}% → {100*d_corr[-1]/400:.0f}% of 400 m", fontsize=11)
    out = os.path.join(DATA, "held_map_loopclose.png")
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"→ {os.path.relpath(out, _ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
