"""forward_speed_probe — the EYE carries forward speed, not the throttle.

After the gyro closed the curved HEADING, the map's end-drift was left riding on SPEED: fullclose
integrates commanded throttle, and that is not speed at all. This probe measures every candidate
against GT speed on the autopilot loop, and finds the one biological answer.

  commanded throttle       — throttle is EFFORT, not speed: the autopilot gasses from a stop and
                             lifts at pace, so it ANTI-correlates. Integrating it (drivetrain model)
                             doesn't save it — the TM's braking/cornering is nothing like the model.
  egomotion dx             — lateral image shift; a turn signal, weak for forward pace.
  GROUND optic flow        — the road under the bumper streams DOWN ∝ forward speed. Not the global
                             zoom (parallax-blind, the handoff's «зум слаб»), but the near ground.
                             Instantaneously noisy (texture), but SMOOTHED it carries speed, and its
                             integral tracks the distance travelled far truer than commanded.

So the three driving senses split by organ: heading = vestibular canals (gyro), speed = VISION
(ground flow), discomfort = otoliths (linear force). Different quantities, different senses.

Reads media/carla_live/{live_log.npz (frames+samples), gt_pose.csv}. Run:
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/forward_speed_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

DATA = os.path.join(_ROOT, "media", "carla_live")
RESULTS: list = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"   [{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def ground_flow(frames):
    """Vertical shift of the near-ground bumper strip between consecutive frames — forward optic
    flow. The road texture streams downward as the body moves forward; the shift (px) rises with
    speed. Center-bottom strip so a turn's horizontal flow doesn't dominate."""
    g = frames[:, :, :, :3].astype(np.float32).mean(3)
    H, W = g.shape[1], g.shape[2]
    band = g[:, int(H * 0.82):, int(W * 0.30):int(W * 0.70)]
    flow = np.zeros(len(g))
    for k in range(1, len(g)):
        a, b = band[k - 1], band[k]
        best, bs = -2.0, 0
        for sh in range(0, 30):
            aa, bb = a[:a.shape[0] - sh], b[sh:]
            if aa.std() > 1e-3 and bb.std() > 1e-3:
                c = float(np.corrcoef(aa.ravel(), bb.ravel())[0, 1])
                if c > best:
                    best, bs = c, sh
        flow[k] = bs
    return flow


def main():
    z = np.load(os.path.join(DATA, "live_log.npz"))
    s, frames, hts = z["samples"], z["frames"], z["held_ts"]
    if frames.ndim != 4 or len(frames) < 10:
        print("no frames in live_log — re-capture (drive_ownpose_capture)")
        return 1
    gt = np.loadtxt(os.path.join(DATA, "gt_pose.csv"), delimiter=",")
    gsim, gx, gy = gt[:, 1], gt[:, 2], gt[:, 3]
    now, sim_s, thr = s[:, 0], s[:, 4], s[:, 1]

    def gat(st, a): return a[int(np.argmin(np.abs(gsim - st)))]
    def sat(ht, a): return a[int(np.argmin(np.abs(now - ht)))]
    simh = np.array([sat(ht, sim_s) for ht in hts])
    gxs = np.array([gat(st, gx) for st in simh]); gys = np.array([gat(st, gy) for st in simh])
    dth = np.diff(simh, prepend=simh[0])
    v_gt = np.hypot(np.diff(gxs, prepend=gxs[0]), np.diff(gys, prepend=gys[0])) / np.maximum(dth, 1e-6)
    thrh = thr[np.array([int(np.argmin(np.abs(now - ht))) for ht in hts])]
    cmd = (1.0 + thrh) * 0.5 * 8.3
    flow = ground_flow(frames)
    flow_sm = np.convolve(flow, np.ones(5) / 5, mode="same")

    m = (dth > 1e-3) & (dth < 1.0)

    def corr(a): return float(np.corrcoef(a[m], v_gt[m])[0, 1])

    gt_path = float((v_gt * dth).sum())

    def path_err(v):
        k = gt_path / max(1e-6, float((v * dth).sum()))
        return float(np.abs(np.cumsum(v * k * dth) - np.cumsum(v_gt * dth)).mean())

    c_cmd, c_flow, c_flowsm = corr(cmd), corr(flow), corr(flow_sm)
    print(f"   GT speed {v_gt[m].mean():.1f} m/s ({v_gt[m].min():.1f}..{v_gt[m].max():.1f}) · path {gt_path:.0f} m\n")
    print(f"   corr with GT speed:  commanded={c_cmd:+.2f}  ground-flow={c_flow:+.2f}  flow-smoothed={c_flowsm:+.2f}")
    print(f"   path-error (integrated distance): commanded={path_err(cmd):.0f}m  ground-flow={path_err(flow):.0f}m\n")

    check("commanded throttle does NOT carry speed (it's effort — anti/near-zero)", c_cmd < 0.2,
          f"corr={c_cmd:+.2f}")
    check("ground optic flow (smoothed) carries speed", c_flowsm > 0.6, f"corr={c_flowsm:+.2f}")
    check("flow integrates a truer distance than commanded", path_err(flow) < path_err(cmd) * 0.5,
          f"flow {path_err(flow):.0f}m < commanded {path_err(cmd):.0f}m")

    print("\n" + "=" * 64)
    print(f"FORWARD SPEED: {sum(RESULTS)}/{len(RESULTS)} green")
    print("=" * 64)
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
