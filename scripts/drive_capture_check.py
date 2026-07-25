"""drive_capture_check — is the driven capture actually what it claims to be?

Before any attention hypothesis is tested on this data, the data has to have the thing the
hypotheses are about. Three claims about the capture itself, each of which could quietly be false:

  1 · SPEED VARIES, and varies WITH THE ROAD — the car brakes into corners rather than holding a
      constant pace with noise on it. Without this, «медленнее едешь — больше деталей» has no
      contrast to measure and a null result would mean nothing (exactly what the teleported route
      produced).
  2 · TIME-SAMPLING became SPACE-sampling — at a fixed frame interval, faster stretches spread the
      frames further apart. This is the mechanism by which speed reaches the eye at all.
  3 · A REVISIT IS A REVISIT — the same place is met again on a later lap at the same HEADING. A
      view is directional; the autopilot capture failed exactly here and was unusable by construction.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/drive_capture_check.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

DATA = os.path.join(_ROOT, "media", "carla_drive_route")


def main():
    pp = os.path.join(DATA, "poses.npy")
    if not os.path.exists(pp):
        print("  [SKIP] needs .venv-carla10/Scripts/python.exe scripts/carla_drive_route_capture.py")
        return 1
    poses = np.load(pp)
    x, y, yaw, lap, speed = (poses[:, i] for i in range(5))
    laps = sorted(set(lap.astype(int).tolist()))
    print(f"{len(poses)} frames · laps {laps}\n")

    # ═══ 1 · does the car brake INTO corners? ═══
    turn = np.zeros(len(poses))
    turn[1:] = np.abs(((np.diff(yaw) + 180.0) % 360.0) - 180.0)
    same = np.zeros(len(poses), dtype=bool)
    same[1:] = lap[1:] == lap[:-1]
    # turn rate per second, not per frame — frames are time-spaced, so this is a real rate
    rate = turn * 5.0
    ok = same & (rate < 200.0)
    r = float(np.corrcoef(rate[ok], speed[ok])[0, 1])
    slow, fast = speed[ok] < np.percentile(speed[ok], 33), speed[ok] > np.percentile(speed[ok], 67)
    print("=== 1 · speed follows the road ===")
    print(f"   speed {speed.min():.1f}–{speed.max():.1f} m/s · sd {speed.std():.2f}")
    print(f"   turn rate on the slowest third {rate[ok][slow].mean():6.1f} °/s")
    print(f"   turn rate on the fastest third {rate[ok][fast].mean():6.1f} °/s")
    print(f"   corr(turn rate, speed) = {r:+.2f}")
    s1 = r < -0.15 and rate[ok][slow].mean() > rate[ok][fast].mean()
    print(f"   {'PASS' if s1 else 'FAIL'} — the car is slow where the road bends, "
          f"fast where it opens\n")

    # ═══ 2 · did time-sampling become space-sampling? ═══
    step = np.zeros(len(poses))
    step[1:] = np.hypot(np.diff(x), np.diff(y))
    st = step[same]
    sp = speed[same]
    print("=== 2 · speed reaches the eye as frame SPACING ===")
    print(f"   distance between consecutive frames: {st.min():.2f}–{st.max():.2f} m "
          f"(median {np.median(st):.2f}, sd {st.std():.2f})")
    # ⚠ this correlation is ARITHMETIC, not evidence — spacing IS speed × the frame interval. It is
    # printed to confirm the sampling is time-based; the load-bearing number is the SPREAD above,
    # against the teleport's constant 1.5 m.
    print(f"   corr(spacing, speed) = {np.corrcoef(st, sp)[0, 1]:+.2f}  (definitional — see source)")
    s2 = st.std() > 0.15 and np.corrcoef(st, sp)[0, 1] > 0.5
    print(f"   {'PASS' if s2 else 'FAIL'} — the teleport's fixed 1.5 m step is gone; how far the "
          f"world moves between frames now depends on how fast I go\n")

    # ═══ 3 · is a revisit a real revisit — same place, same heading? ═══
    a = lap == laps[0]
    b = lap == laps[-1]
    xa, ya, wa = x[a], y[a], yaw[a]
    xb, yb, wb = x[b], y[b], yaw[b]
    d_near, d_head = [], []
    for i in range(len(xb)):
        d = np.hypot(xa - xb[i], ya - yb[i])
        j = int(np.argmin(d))
        d_near.append(float(d[j]))
        d_head.append(float(abs(((wa[j] - wb[i] + 180.0) % 360.0) - 180.0)))
    d_near, d_head = np.array(d_near), np.array(d_head)
    close = d_near < 3.0
    print("=== 3 · a revisit is a revisit ===")
    print(f"   nearest first-lap frame: median {np.median(d_near):.2f} m · "
          f"{close.mean():.0%} within 3 m")
    print(f"   heading difference where close: median {np.median(d_head[close]):.1f}° · "
          f"{(d_head[close] < 20).mean():.0%} within 20°")
    s3 = close.mean() > 0.8 and float(np.median(d_head[close])) < 20.0
    print(f"   {'PASS' if s3 else 'FAIL'} — the last lap retraces the first at the same heading, "
          f"so «я это видел» is answerable\n")

    print("=== verdict ===")
    print(f"  speed follows the road: {'PASS' if s1 else 'FAIL'} · spacing carries it: "
          f"{'PASS' if s2 else 'FAIL'} · revisits are real: {'PASS' if s3 else 'FAIL'}")
    return 0 if (s1 and s2 and s3) else 1


if __name__ == "__main__":
    sys.exit(main())
