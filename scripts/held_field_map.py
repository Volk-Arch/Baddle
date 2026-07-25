"""held_field_map — the WHOLENESS: stitch the continuous affordance held-field across the whole drive into
ONE global BEV map. «Картинки — одно, а собрать в пространственную карту — это цельность» (Igor).

Each frame the held-field carries the local structure (verified continuous: held_field_run, 7% cell-change).
Placed at the ego's pose+heading, each frame's occupied cells (building mass) drop into a global grid; over
four laps the walls line up and the route draws itself. This is the lap-scale allocentric map the field's
own doc names open («Not a map — the lap-scale allocentric organ still waits for loop closure»), assembled by
continuous tracking + head-direction. Uses ground-truth poses (the r=0.98 substrate head-direction sits just
under this ceiling; path-integration drift is the separate, landmark-corrected story).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/held_field_map.py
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

from process.affordance_field import NZ, NX, NB, Z_MAX, X_MAX, _CZ, _CX  # noqa: E402
from process.carla_host import VIEW_M  # noqa: E402
from scripts.held_field_run import run_lap, DATA  # noqa: E402

U_M = VIEW_M / Z_MAX          # 7.5 m per field unit


def main():
    frames = np.load(os.path.join(DATA, "frames.npy"), mmap_mode="r")
    depths = np.load(os.path.join(DATA, "depths.npy"), mmap_mode="r")
    poses = np.asarray(np.load(os.path.join(DATA, "poses.npy")))
    laps = sorted(set(poses[:, 3].astype(int).tolist()))

    # per-cell local (forward z, lateral x) of the FORWARD held grid, in metres
    iz, ix = np.mgrid[0:NZ, 0:NX]
    z_m = ((iz + 0.5) * _CZ * U_M).ravel()
    x_m = (((ix + 0.5) * _CX - X_MAX) * U_M).ravel()

    occ_pts, ego_xy = [], []
    for lap in laps:
        sel, held = run_lap(frames, depths, poses, lap)
        for k, (i, hs, yaw_deg) in enumerate(held):
            ego_xy.append(poses[i, :2])
            if hs is None:
                continue
            fwd = hs[NB:]                      # forward part (NZ×NX), skip the tail
            mass = (fwd.ravel() == 2)
            if not mass.any():
                continue
            th = math.radians(yaw_deg)
            c, s = math.cos(th), math.sin(th)
            gx = poses[i, 0] + z_m[mass] * c - x_m[mass] * s
            gy = poses[i, 1] + z_m[mass] * s + x_m[mass] * c
            occ_pts.append(np.column_stack([gx, gy]))
        print(f"  lap {lap}: {len(sel)} frames stitched", flush=True)
    occ = np.concatenate(occ_pts) if occ_pts else np.empty((0, 2))
    ego_xy = np.array(ego_xy)
    print(f"stitched {len(occ)} occupied-cell placements over {len(laps)} laps")

    # 2-D occupancy histogram (1 m cells) → the map
    lo = ego_xy.min(0) - 40
    hi = ego_xy.max(0) + 40
    nx = int(hi[0] - lo[0]); ny = int(hi[1] - lo[1])
    H, xe, ye = np.histogram2d(occ[:, 0], occ[:, 1], bins=[nx, ny],
                               range=[[lo[0], hi[0]], [lo[1], hi[1]]])
    dens = np.clip(H.T, 0, np.percentile(H[H > 0], 96) if (H > 0).any() else 1)

    fig, ax = plt.subplots(figsize=(11, 11))
    ax.imshow(dens, origin="lower", extent=[lo[0], hi[0], lo[1], hi[1]],
              cmap="pink_r", interpolation="nearest")
    ax.plot(ego_xy[:, 0], ego_xy[:, 1], "-", color="#1565c0", lw=1.0, alpha=0.7, label="ego path")
    ax.set_aspect("equal")
    ax.set_title("held affordance field stitched across 4 laps → one global BEV map\n"
                 "(building mass accumulated by pose+heading — the route draws itself)", fontsize=12)
    ax.legend(loc="upper right")
    out = os.path.join(DATA, "held_global_map.png")
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"→ {os.path.relpath(out, _ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
