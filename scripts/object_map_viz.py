"""object_map_viz — LOOK at the world-object map: do depth+gaze+ego place objects onto building facades
along the streets (coherent map), or smear them (noise)? The eye-test the clustering metric couldn't do.

Left: objects placed by REAL depth, coloured by the heading they were seen from — one building location
lit by many colours is «одно здание, много ракурсов». Right: the SAME with depth SCRAMBLED — if the left
shows street geometry the right does not, depth is carrying real position. Ego path drawn under both.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/object_map_viz.py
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

from scripts.object_map_probe import scan_obs, DATA  # noqa: E402

OUT = os.path.join(_HERE, "..", "media", "carla_wander", "object_map.png")


def main():
    frames = np.load(os.path.join(DATA, "frames.npy"), mmap_mode="r")
    depths = np.load(os.path.join(DATA, "depths.npy"), mmap_mode="r")
    poses = np.load(os.path.join(DATA, "poses.npy"))
    obs = scan_obs(frames, depths, poses)
    print(f"{len(obs)} near-object observations")

    ego = poses[:, :2]
    wx = np.array([o["world"][+1][0] for o in obs])
    wy = np.array([o["world"][+1][1] for o in obs])
    yaw = np.array([o["yaw"] for o in obs])
    # scrambled depth → world (keeps ego+heading, kills real distance)
    rng = np.random.default_rng(3)
    dsh = rng.permutation([o["depth"] for o in obs])
    import math
    sx = np.array([o["ego"][0] + d * math.cos(math.radians(o["yaw"]))
                   for o, d in zip(obs, dsh)])
    sy = np.array([o["ego"][1] + d * math.sin(math.radians(o["yaw"]))
                   for o, d in zip(obs, dsh)])

    fig, ax = plt.subplots(1, 2, figsize=(18, 9))
    for a, (px, py, title) in zip(ax, [(wx, wy, "REAL depth — objects by world position"),
                                       (sx, sy, "SCRAMBLED depth (control)")]):
        a.plot(ego[:, 0], ego[:, 1], "-", color="0.75", lw=0.6, alpha=0.7, zorder=1, label="ego path")
        sc = a.scatter(px, py, c=yaw, cmap="hsv", s=6, alpha=0.55, zorder=2)
        a.set_title(title, fontsize=12)
        a.set_aspect("equal")
        a.set_xlabel("world x (m)")
        a.set_ylabel("world y (m)")
        lim = 180
        cx, cy = np.median(ego[:, 0]), np.median(ego[:, 1])
        a.set_xlim(cx - lim, cx + lim)
        a.set_ylim(cy - lim, cy + lim)
    cb = fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("heading the object was seen from (°)")
    fig.suptitle("carla_wander — object world-map: depth+gaze+ego place each look; "
                 "colour = viewpoint. One place, many colours = one object from many sides.",
                 fontsize=13)
    fig.savefig(OUT, dpi=110, bbox_inches="tight")
    print(f"→ {os.path.relpath(OUT, _ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
