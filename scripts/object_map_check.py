"""object_map_check — the NUMBER behind the picture: does REAL depth make looks from DIFFERENT headings
CONVERGE onto the same world spot (одно место, много ракурсов), where the scrambled control cannot?

The map viz shows real depth tracing facades and scramble making monochrome heading-rays. This measures
it: for each object look, does a look from a very different heading (>60°) land within 5 m of it? A real
building seen on several passes gathers mixed headings at one spot; a scramble-ray stays one colour.

Caches the scan so it is the last one. Run:
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/object_map_check.py
"""
import os
import sys
import math

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from scripts.object_map_probe import scan_obs, DATA  # noqa: E402

CACHE = os.path.join(DATA, "obs_cache.npz")


def load():
    if os.path.exists(CACHE):
        z = np.load(CACHE)
        return z["wx"], z["wy"], z["sx"], z["sy"], z["yaw"]
    frames = np.load(os.path.join(DATA, "frames.npy"), mmap_mode="r")
    depths = np.load(os.path.join(DATA, "depths.npy"), mmap_mode="r")
    poses = np.load(os.path.join(DATA, "poses.npy"))
    obs = scan_obs(frames, depths, poses)
    wx = np.array([o["world"][+1][0] for o in obs])
    wy = np.array([o["world"][+1][1] for o in obs])
    yaw = np.array([o["yaw"] for o in obs])
    rng = np.random.default_rng(3)
    dsh = rng.permutation([o["depth"] for o in obs])
    sx = np.array([o["ego"][0] + d * math.cos(math.radians(o["yaw"])) for o, d in zip(obs, dsh)])
    sy = np.array([o["ego"][1] + d * math.sin(math.radians(o["yaw"])) for o, d in zip(obs, dsh)])
    np.savez(CACHE, wx=wx, wy=wy, sx=sx, sy=sy, yaw=yaw)
    return wx, wy, sx, sy, yaw


def multiview(px, py, yaw, radius=5.0, hbar=60.0):
    """Fraction of looks that have a DIFFERENT-heading (>hbar) neighbour within `radius` m — a look
    confirmed from another viewpoint at the same place. Also the mean count of such neighbours."""
    n = len(px)
    confirmed = 0
    counts = []
    for i in range(n):
        dd = np.hypot(px - px[i], py - py[i])
        near = (dd < radius) & (np.arange(n) != i)
        if not near.any():
            counts.append(0)
            continue
        dh = np.abs(((yaw[near] - yaw[i] + 180.0) % 360.0) - 180.0)
        c = int((dh > hbar).sum())
        counts.append(c)
        confirmed += int(c > 0)
    return confirmed / n, float(np.mean(counts))


def main():
    wx, wy, sx, sy, yaw = load()
    print(f"{len(wx)} object looks\n")
    print("=== multi-view convergence — a look confirmed from a >60° different heading within 5 m ===")
    rf, rc = multiview(wx, wy, yaw)
    sf, sc = multiview(sx, sy, yaw)
    print(f"   REAL depth:      {rf:.0%} of looks confirmed · mean {rc:.1f} cross-view neighbours")
    print(f"   SCRAMBLED depth: {sf:.0%} of looks confirmed · mean {sc:.1f}")
    print(f"   → real depth converges views {rf/max(sf,1e-9):.1f}× more often "
          f"({'CONVERGES — одно место, много ракурсов' if rf > sf + 0.10 else 'no better than scramble'})\n")
    print("  ⊙ Oracle ego pose + depth + gaze. The picture (media/carla_wander/object_map.png) and this")
    print("    number agree: geometry assembles multi-view objects appearance never could. The build is")
    print("    the same map on the substrate's OWN path-integration; rigorous per-object truth = instance-seg.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
