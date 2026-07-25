"""vestibular_heading_probe — does the IMU give a cleaner heading than STEER on CURVES?

The map's loop-closure is only as good as its odometry heading. STEER efference is clean on straights
(corr 0.79 with GT yaw) but catches the WHEEL, not the road's curvature — on a curve you hold a small
wheel through a big turn, so steer reads ~0.2. The body's turn sense isn't in the eye or the wheel:
it's VESTIBULAR — the lateral specific force of a corner (otoliths, yaw-rate = G_lat / v) and the
gyro yaw-rate (semicircular canals). This probe asks whether either tracks GT yaw-rate better than
steer, and by how much on the curviest stretch — the segment where the map lost to 46%.

Reads media/carla_live/{gt_pose.csv (ctr,sim,x,y,yaw,ay,gz), live_log.npz (steer)}. Correlation is
sign-invariant (each proxy has its own calibration sign/gain); |corr| = «does it carry the turn».

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/vestibular_heading_probe.py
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


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def main():
    gt = np.loadtxt(os.path.join(DATA, "gt_pose.csv"), delimiter=",")
    if gt.shape[1] < 7:
        print(f"gt_pose.csv has {gt.shape[1]} cols — need 7 (ctr,sim,x,y,yaw,ay,gz). Re-capture with the "
              f"extended IMU (drive_ownpose_capture after the carla_host change).")
        return 1
    sim, x, y, yaw, ay, gz = gt[:, 1], gt[:, 2], gt[:, 3], gt[:, 4], gt[:, 5], gt[:, 6]
    z = np.load(os.path.join(DATA, "live_log.npz"))
    s = z["samples"]
    sim_s, steer = s[:, 4], s[:, 5]

    dt = np.diff(sim)
    ok = dt > 1e-3
    yaw_u = np.unwrap(np.radians(yaw))
    om_gt = np.diff(yaw_u)[ok] / dt[ok]                       # GT yaw-rate (rad/s) — the truth
    v_gt = np.hypot(np.diff(x), np.diff(y))[ok] / dt[ok]      # GT speed (for otolith yaw = G_lat/v)
    mid = sim[:-1][ok]

    steer_p = np.interp(mid, sim_s, steer)                    # STEER efference (current heading source)
    otolith = ay[:-1][ok] / np.maximum(v_gt, 0.5)            # ay / v — otolith centripetal yaw-rate
    gyro = gz[:-1][ok]                                        # gyroscope yaw-rate direct
    swept = float(np.degrees(np.abs(np.diff(yaw_u)).sum()))
    print(f"   {len(om_gt)} steps · {swept:.0f}° swept · GT speed {v_gt.mean():.1f} m/s\n")

    c_steer, c_oto, c_gyro = abs(corr(om_gt, steer_p)), abs(corr(om_gt, otolith)), abs(corr(om_gt, gyro))
    print(f"   |corr| with GT yaw-rate — ALL:   steer={c_steer:.2f}  otolith(ay/v)={c_oto:.2f}  gyro(gz)={c_gyro:.2f}")

    # curviest third — where steer loses the road's curvature
    thr = np.percentile(np.abs(om_gt), 66)
    m = np.abs(om_gt) >= thr
    cc_steer, cc_oto, cc_gyro = (abs(corr(om_gt[m], steer_p[m])), abs(corr(om_gt[m], otolith[m])),
                                 abs(corr(om_gt[m], gyro[m])))
    print(f"   |corr| with GT yaw-rate — CURVES: steer={cc_steer:.2f}  otolith(ay/v)={cc_oto:.2f}  gyro(gz)={cc_gyro:.2f}\n")

    # DEAD-RECKON drift — integrate each heading (calibrated to GT) with GT speed, so this isolates
    # the HEADING (speed noise removed); drift vs the GT-integrated path. A better heading → less drift.
    gth = yaw_u[:-1][ok]
    vdt = v_gt * dt[ok]
    gpx, gpy = np.cumsum(vdt * np.cos(gth)), np.cumsum(vdt * np.sin(gth))
    total = float(np.hypot(np.diff(gpx), np.diff(gpy)).sum())

    def drift(om):
        pc = np.cumsum(om * dt[ok])
        A = np.vstack([pc, np.ones_like(pc)]).T
        kk, bb = np.linalg.lstsq(A, gth - gth[0], rcond=None)[0]
        h = gth[0] + kk * pc + bb
        px, py = np.cumsum(vdt * np.cos(h)), np.cumsum(vdt * np.sin(h))
        return float(np.hypot(px[-1] - gpx[-1], py[-1] - gpy[-1]))

    d_steer, d_gyro = drift(steer_p), drift(gyro)
    print(f"   dead-reckon drift (GT speed): steer={d_steer:.0f}m ({100*d_steer/total:.0f}%)  "
          f"gyro={d_gyro:.0f}m ({100*d_gyro/total:.0f}%)  of {total:.0f}m path\n")

    best_vest = max(c_oto, c_gyro)
    best_vest_curve = max(cc_oto, cc_gyro)
    check("gyro dead-reckon drifts LESS than steer (cleaner heading integrates truer)",
          d_gyro < d_steer * 0.7, f"gyro={d_gyro:.0f}m vs steer={d_steer:.0f}m")
    check("vestibular carries the turn (|corr| with GT yaw-rate is high)", best_vest > 0.6,
          f"best vestibular={best_vest:.2f}")
    check("on CURVES the vestibular heading beats steer", best_vest_curve > cc_steer + 0.1,
          f"vestibular={best_vest_curve:.2f} vs steer={cc_steer:.2f}")

    print("\n" + "=" * 64)
    print(f"VESTIBULAR HEADING: {sum(RESULTS)}/{len(RESULTS)} green")
    print("=" * 64)
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
