"""held_field_run — run the REAL affordance held-field on a continuous drive, and SEE it track structure
through a turn (the continuity that sidesteps the heading-fork). The foundation the lap-scale place-identity
layer will ride on (docs/affordance-field.md: «Not a map — the lap-scale allocentric organ still waits»).

Feeds carla_drive_route (driven, continuous, metric depth) through process.affordance_field.AffordanceField
with the CARLA sensor contract from process.carla_host (nearness = clip(1−d/60,0,1)·16; law linear,8,V_DESIGN).
ego_dx from _egomotion (the same signal that tracked yaw at r=0.98). ONE field instance across the lap so
`_held` persists and warps. Renders `_held` at frames spanning a corner → does the BEV structure ROTATE
coherently through the turn (continuity), rather than fork?

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/held_field_run.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from process.affordance_field import AffordanceField, NZ, NX, NB  # noqa: E402
from process.video import _egomotion  # noqa: E402
from process.carla_host import VIEW_M, V_DESIGN_U, _DEPTH_SCALE, _HW_PROFILE  # noqa: E402

DATA = os.path.join(_ROOT, "media", "carla_drive_route")
NZH = NZ + NB
LAW = ("linear", 8.0, V_DESIGN_U, _HW_PROFILE)
DT = 0.2                       # carla_drive_route: 4 ticks @ 20 Hz = 0.2 s between captured frames
DESIGN_MS = 8.3


def nearness(d_m):
    return np.clip(1.0 - np.asarray(d_m, float) / VIEW_M, 0.0, 1.0) * _DEPTH_SCALE


def run_lap(frames, depths, poses, lap_idx):
    sel = np.where(poses[:, 3].astype(int) == lap_idx)[0]
    fld = AffordanceField()
    prev = None
    held = []
    for i in sel:
        arr = np.asarray(frames[i], dtype=float)
        dx = 0.0
        if prev is not None:
            try:
                dx, _ = _egomotion(prev, arr)
            except Exception:
                dx = 0.0
        prev = arr
        speed = float(poses[i, 4]) if poses.shape[1] > 4 else 4.0
        sf = float(np.clip(speed / DESIGN_MS, 0.05, 1.0))
        try:
            fld.build(nearness(depths[i]), speed_frac=sf, law=LAW, ego_dx_px=float(dx), dt_s=DT)
        except Exception as e:
            held.append((i, None, poses[i, 2]))
            continue
        hs = None if fld._held is None else fld._held[0].copy()
        held.append((i, hs, float(poses[i, 2])))
    return sel, held


def main():
    fp, dpf, pp = (os.path.join(DATA, f) for f in ("frames.npy", "depths.npy", "poses.npy"))
    if not all(os.path.exists(f) for f in (fp, dpf, pp)):
        print("  [SKIP] needs media/carla_drive_route (frames+depths+poses)")
        return 1
    frames, depths, poses = (np.load(f, mmap_mode="r") for f in (fp, dpf, pp))
    poses = np.asarray(poses)
    sel, held = run_lap(frames, depths, poses, 0)
    ok = sum(1 for _, h, _ in held if h is not None)
    print(f"carla_drive_route lap 0 — {len(sel)} frames · {ok} held-field builds OK")

    # find a CORNER: the sharpest sustained yaw change in the lap
    yaw = np.array([y for _, _, y in held])
    dyaw = np.abs(((np.diff(yaw) + 180) % 360) - 180)
    dyaw = np.convolve(dyaw, np.ones(3) / 3, mode="same")
    c = int(np.argmax(dyaw))
    lo = max(0, c - 6)
    idxs = [lo + k * 2 for k in range(8) if lo + k * 2 < len(held)]
    print(f"corner near local frame {c} (Δyaw {dyaw[c]:.1f}°/frame); showing frames {idxs}")

    cmap = ListedColormap(["#888888", "#d4b106", "#c0392b", "#2e7d32"])   # unk·verge·occ·road
    fig, ax = plt.subplots(2, len(idxs), figsize=(2.1 * len(idxs), 6))
    for col, k in enumerate(idxs):
        i, hs, y = held[k]
        # camera POV (top)
        ax[0, col].imshow(np.asarray(frames[i], dtype=np.uint8))
        ax[0, col].set_title(f"f{i}\nyaw {y:.0f}°", fontsize=8)
        ax[0, col].axis("off")
        # held BEV (bottom) — forward = UP, so flip rows; tail (NB) is behind the bumper
        if hs is not None:
            ax[1, col].imshow(hs[::-1], cmap=cmap, vmin=0, vmax=3, aspect="auto",
                              interpolation="nearest")
            ax[1, col].axhline(NZ - 0.5, color="w", lw=0.6, ls=":")   # bumper line (tail below)
        ax[1, col].axis("off")
    fig.suptitle("held affordance field through a corner — does the BEV structure track (rotate) through "
                 "the turn?  top: POV · bottom: _held BEV (up=forward, gray=unknown/fog, red=mass, green=road)",
                 fontsize=10)
    out = os.path.join(DATA, "held_through_corner.png")
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"→ {os.path.relpath(out, _ROOT)}")

    # a number for continuity: frame-to-frame BEV change AFTER the field's own warp should be SMALL on
    # the persistent structure (it warped to align) vs a per-frame-fresh BEV. Report mean cell-change.
    chg = []
    for a in range(1, len(held)):
        h0, h1 = held[a - 1][1], held[a][1]
        if h0 is not None and h1 is not None and h0.shape == h1.shape:
            known = (h0 > 0) & (h1 > 0)
            if known.sum() > 20:
                chg.append(float((h0[known] != h1[known]).mean()))
    print(f"held continuity: {np.mean(chg):.0%} of KNOWN cells change frame-to-frame after the warp "
          f"(low = the picture is carried, not rebuilt)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
