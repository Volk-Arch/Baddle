"""held_field_map_livepose — the SELF-CONTAINED map on the substrate's OWN signals, validated against GT.
Heading integrated from egomotion dx (r=0.98); forward speed from EFFERENCE — the pace the substrate itself
commanded (throttle lever → (1+t)·0.5·8.3 m/s), which is what proprioception is. Seeded at the true start
pose (a real drive knows its origin), then dead-reckoned with NO further ground truth. GT (from carla_host's
env-gated pose log) is used ONLY to seed + to score drift + to draw the ceiling map — never to drive it.

Two panels: LEFT own-pose held map + own(red)/GT(blue) trajectories; RIGHT the GT-pose ceiling map.

Reads media/carla_live/{live_log.npz, gt_pose.csv}. Run:
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/held_field_map_livepose.py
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

from process.affordance_field import NZ, NX, NB, X_MAX, _CZ, _CX  # noqa: E402
from process.carla_host import VIEW_M  # noqa: E402

DATA = os.path.join(_ROOT, "media", "carla_live")
U_M = VIEW_M / 8.0
KYAW = 90.0 / 256.0            # deg per px (the r=0.98 heading law), FOV/W
SIGN = +1.0


def stitch(held, held_ts, sample_t, poses):
    """poses: (N,3) px,py,head per sample. Place each held snapshot's mass at the pose of its nearest sample."""
    iz, ix = np.mgrid[0:NZ, 0:NX]
    z_m = ((iz + 0.5) * _CZ * U_M).ravel()
    x_m = (((ix + 0.5) * _CX - X_MAX) * U_M).ravel()
    occ = []
    for k in range(len(held)):
        j = int(np.argmin(np.abs(sample_t - held_ts[k])))
        pxk, pyk, hk = poses[j]
        mass = held[k][NB:].ravel() == 2
        if not mass.any():
            continue
        c, sn = math.cos(hk), math.sin(hk)
        occ.append(np.column_stack([pxk + z_m[mass] * c - x_m[mass] * sn,
                                    pyk + z_m[mass] * sn + x_m[mass] * c]))
    return np.concatenate(occ) if occ else np.empty((0, 2))


def dens_map(ax, occ, lo, hi, label):
    nx, ny = max(1, int(hi[0] - lo[0])), max(1, int(hi[1] - lo[1]))
    Hh, _, _ = np.histogram2d(occ[:, 0], occ[:, 1], bins=[nx, ny],
                              range=[[lo[0], hi[0]], [lo[1], hi[1]]])
    d = np.clip(Hh.T, 0, np.percentile(Hh[Hh > 0], 96) if (Hh > 0).any() else 1)
    ax.imshow(d, origin="lower", extent=[lo[0], hi[0], lo[1], hi[1]], cmap="pink_r", interpolation="nearest")
    ax.set_aspect("equal")
    ax.set_title(label, fontsize=11)


def main():
    z = np.load(os.path.join(DATA, "live_log.npz"))
    s, held, held_ts = z["samples"], z["held"], z["held_ts"]
    t, thr, seq, dx, sim = (s[:, i] for i in range(5))
    gt = np.loadtxt(os.path.join(DATA, "gt_pose.csv"), delimiter=",")   # ctr, sim, x, y, yaw
    gsim, gx, gy, gyaw = gt[:, 1], gt[:, 2], gt[:, 3], gt[:, 4]

    def gt_at(st):
        j = int(np.argmin(np.abs(gsim - st)))
        return gx[j], gy[j], gyaw[j]

    x0, y0, yaw0 = gt_at(sim[0])
    # OWN pose: seeded at the true start, then dead-reckoned from efference + dx only
    px, py, head, last = x0, y0, math.radians(yaw0), -1
    own = np.zeros((len(s), 3))
    gtr = np.zeros((len(s), 2))
    for i in range(len(s)):
        if seq[i] != last:
            head += math.radians(SIGN * dx[i] * KYAW)
            last = seq[i]
        v = (1.0 + thr[i]) * 0.5 * 8.3
        dt = (sim[i] - sim[i - 1]) if i > 0 else 0.0
        px += v * dt * math.cos(head)
        py += v * dt * math.sin(head)
        own[i] = (px, py, head)
        gxi, gyi, _ = gt_at(sim[i])
        gtr[i] = (gxi, gyi)
    drift = np.hypot(own[:, 0] - gtr[:, 0], own[:, 1] - gtr[:, 1])
    path = float(np.hypot(*np.diff(gtr, axis=0).T).sum())
    # heading check: own head vs GT yaw
    ghead = np.array([math.radians(gt_at(st)[2]) for st in sim])
    hd_err = np.degrees(np.abs(((own[:, 2] - ghead + np.pi) % (2 * np.pi)) - np.pi))
    print(f"{len(s)} samples · GT path {path:.0f} m")
    print(f"heading error own-vs-GT: median {np.median(hd_err):.1f}° · max {hd_err.max():.0f}°")
    print(f"OWN-POSE DRIFT vs GT: median {np.median(drift):.1f} m · end {drift[-1]:.1f} m · "
          f"{100*drift[-1]/max(path,1e-9):.0f}% of path")

    # GT-pose poses per sample (ceiling): true (x,y,yaw)
    gtp = np.array([[*gt_at(sim[i])[:2], math.radians(gt_at(sim[i])[2])] for i in range(len(s))])
    occ_own = stitch(held, held_ts, t, own)
    occ_gt = stitch(held, held_ts, t, gtp)

    all_xy = np.vstack([own[:, :2], gtr])
    lo, hi = all_xy.min(0) - 40, all_xy.max(0) + 40
    fig, ax = plt.subplots(1, 2, figsize=(20, 10))
    dens_map(ax[0], occ_own, lo, hi, f"OWN pose (efference + dx) — drift {100*drift[-1]/max(path,1e-9):.0f}% of {path:.0f} m")
    ax[0].plot(gtr[:, 0], gtr[:, 1], "-", color="#1565c0", lw=1.2, alpha=0.6, label="GT path")
    ax[0].plot(own[:, 0], own[:, 1], "-", color="#c0392b", lw=1.2, alpha=0.8, label="OWN dead-reckoned")
    ax[0].legend(loc="upper right")
    dens_map(ax[1], occ_gt, lo, hi, "GT-pose ceiling (same held field, true pose)")
    ax[1].plot(gtr[:, 0], gtr[:, 1], "-", color="#1565c0", lw=1.0, alpha=0.6)
    fig.suptitle("held map on the substrate's OWN dead-reckoning vs the GT ceiling — heading r=0.98, "
                 "forward from EFFERENCE, seeded at start, no further ground truth", fontsize=12)
    out = os.path.join(DATA, "held_map_livepose.png")
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"→ {os.path.relpath(out, _ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
