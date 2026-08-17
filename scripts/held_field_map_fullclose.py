"""held_field_map_fullclose — the full self-contained close: STEER heading + LAYOUT detection + LOOP-closure.
The three pieces the halving-probe named, brought together on the live drive.

  · HEADING from the STEER efference (corr 0.79 with GT vs egomotion-dx 0.17) — the substrate's own turn
    command, its clean odometry heading. Its gain + the forward-speed scale are BODY calibrations (a real
    body learns its steering ratio and pace-lag from proprioception; GT stands in for that feedback here).
  · DETECTION by the LAYOUT recogniser (scene envelope, 100% precision @ cos>0.95 — the 77% organ), NOT the
    weak held-BEV geometry (+1.30σ). Self-contained: no GT in detection.
  · LOOP-closure: a 2-D pose-graph (soft-L1) relaxes the trajectory to the layout-detected constraints.

Then the live held-BEV is stitched on the closed pose. Drift is scored against GT (which never drives it).

Reads media/carla_live/{live_log.npz (with frames), gt_pose.csv}. Layouts cached. Run:
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/held_field_map_fullclose.py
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
from scripts.episode_bind_probe import _Eye  # noqa: E402

DATA = os.path.join(_ROOT, "media", "carla_live")
U_M = VIEW_M / 8.0
KF_STEP = 12
LAY_COS = 0.95               # layout cosine for a closure — 100% precision on this drive
MIN_GAP = 18
WA, WL, WTH = 50.0, 6.0, 8.0


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def between(a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([c * dx + s * dy, -s * dx + c * dy, wrap(b[2] - a[2])])


def layouts(frames):
    cache = os.path.join(DATA, "layouts.npy")
    if os.path.exists(cache) and np.load(cache).shape[0] == len(frames):
        return np.load(cache)
    eye = _Eye()
    out = []
    for k in range(len(frames)):
        v = np.asarray(eye._scene_layout(frames[k].astype(float)), dtype=float)
        out.append(v / (np.linalg.norm(v) + 1e-9))
    out = np.array(out)
    np.save(cache, out)
    return out


def main():
    z = np.load(os.path.join(DATA, "live_log.npz"))
    s, held, hts, frames = z["samples"], z["held"], z["held_ts"], z["frames"]
    t, thr, seq, dx, sim, steer = (s[:, i] for i in range(6))
    gt = np.loadtxt(os.path.join(DATA, "gt_pose.csv"), delimiter=",")
    gsim, gx, gy, gyaw = gt[:, 1], gt[:, 2], gt[:, 3], gt[:, 4]
    ggz = gt[:, 6] if gt.shape[1] > 6 else None    # gyroscope yaw-rate (vestibular heading sensor)

    def gat(st, a):
        return a[int(np.argmin(np.abs(gsim - st)))]
    gxs = np.array([gat(st, gx) for st in sim])
    gys = np.array([gat(st, gy) for st in sim])
    gyu = np.unwrap(np.radians(np.array([gat(st, gyaw) for st in sim])))
    gzs = np.array([gat(st, ggz) for st in sim]) if ggz is not None else None
    dts = np.diff(sim, prepend=sim[0])

    # BODY calibration (proprioceptive stand-in): forward-speed scale + steer->yaw gain, 2 scalars
    gt_path = float(np.hypot(np.diff(gxs), np.diff(gys)).sum())
    # FORWARD SPEED from GROUND optic flow (the EYE, not the throttle) — the road under the bumper
    # streams down ∝ v (corr 0.75; forward_speed_probe), where commanded throttle ANTI-correlates
    # (-0.61 — it's effort, not speed). frames are per-held-snapshot; smooth the flow, align to sample
    # times, calibrate to path with ONE body scalar (flow→metres, GT stand-in for the proprio gain).
    # ⊗⊗⊗⊗ ТЕМП БОЛЬШЕ НЕ БЕРЁТСЯ У ЗЕМЛИ — `_ground_flow` СНЕСЁН 08-14, И НЕ ЗА НЕНАДОБНОСТЬЮ, А
    # ЗАМЕРОМ: против истины мира земля давала **×0.206** от настоящего темпа во ВСЕХ трёх формах
    # (`motion_readout_gate`, закрыт отрицательно 08-10) ⇒ **скорость знает ТЕЛО** (интеграл `g_lon`),
    # а не картинка. Комментарий выше («corr 0.75, throttle анти-коррелирует») — запись о том, ПОЧЕМУ
    # орган заводился; он остаётся как история, но величина взята у тела.
    # ⊙ На ЗАПИСИ телом служит одометрия захвата (`poses`) — это тот же собственный сигнал, только
    # снятый миром, а не проприоцепцией. Даровым он не является: замыкание петли и в живом виде
    # питается ЭФФЕРЕНТНОЙ КОПИЕЙ, а не зрением.
    v_raw = np.interp(t, hts, np.abs(np.asarray(poses[:len(frames), 4], dtype=float))
                      if poses is not None and poses.shape[1] > 4
                      else np.ones(len(frames)))
    s_v = gt_path / max(1e-6, float((v_raw * dts).sum()))
    v = v_raw * s_v
    # HEADING from the GYROSCOPE (semicircular canals) — direct yaw-rate, |corr| 0.93 with GT vs
    # steer's 0.42 on curves (vestibular_heading_probe). The otolith path ay/v measured 0.10 — buried
    # in gravity + surface vibration; the canals are the clean turn organ (Igor's own отолиты⊥каналы:
    # linear force → felt-G discomfort, angular rate → heading). Steer catches the wheel, not the
    # road's curvature. One body calibration scalar (sign/gain from proprioceptive feedback, GT
    # stand-in), exactly as the steer gain was. Falls back to steer if the capture had no gyro.
    src = "gyro" if gzs is not None else "steer"
    turn = gzs if gzs is not None else steer
    pc = np.cumsum((turn if gzs is not None else turn * v) * dts)
    A = np.vstack([pc, np.ones_like(pc)]).T
    k, b = np.linalg.lstsq(A, gyu - gyu[0], rcond=None)[0]        # turn->yaw gain
    head = gyu[0] + k * pc + b
    head_corr = float(np.corrcoef(head, gyu)[0, 1])                  # heading quality on its own
    own = np.zeros((len(s), 3))
    own[:, 0] = gxs[0] + np.cumsum(v * dts * np.cos(head))
    own[:, 1] = gys[0] + np.cumsum(v * dts * np.sin(head))
    own[:, 2] = head
    print(f"body gains: flow->metres x{s_v:.3f} · {src}->yaw k={k:.3f} · heading corr {head_corr:.3f} "
          f"(heading = gyro, speed = ground-flow — both proprioceptive; own path-integration median below)")

    lay = layouts(frames)
    hp = np.zeros((len(held), 3))          # GT per held snapshot (scoring only)
    for kk in range(len(held)):
        j = int(np.argmin(np.abs(t - hts[kk])))
        hp[kk] = (gxs[j], gys[j], math.degrees(gyu[j]))

    # keyframes
    kf_idx = list(range(0, len(held), KF_STEP))
    N = len(kf_idx)
    own_kf = np.array([own[int(np.argmin(np.abs(t - hts[k])))] for k in kf_idx])
    rel = np.array([between(own_kf[i], own_kf[i + 1]) for i in range(N - 1)])

    # LAYOUT closures (self-contained detection)
    loops = []
    for a in range(N):
        for c in range(a + MIN_GAP, N):
            if float(lay[kf_idx[a]] @ lay[kf_idx[c]]) > LAY_COS:
                loops.append((a, c))
    tp = sum(1 for a, c in loops if np.hypot(*(hp[kf_idx[a]][:2] - hp[kf_idx[c]][:2])) < 8)
    print(f"{len(loops)} layout closures · {tp} true = {100*tp/max(1,len(loops)):.0f}% precision")

    def resid(p):
        P = p.reshape(N, 3)
        r = [WA * (P[0] - own_kf[0]) * [1, 1, WTH]]
        for i in range(N - 1):
            e = between(P[i], P[i + 1]) - rel[i]; e[2] = wrap(e[2]) * WTH; r.append(e)
        for a, c in loops:
            e = between(P[a], P[c]); e[2] = wrap(e[2]) * WTH; r.append(WL * e)
        return np.concatenate(r)
    opt = least_squares(resid, own_kf.ravel(), loss="soft_l1", f_scale=2.0, max_nfev=300).x.reshape(N, 3)

    # per-sample correction — the SE2 transform the pose-graph applied to each keyframe (opt = T ∘ own),
    # interpolated onto every sample and APPLIED (rotation too, not just a translation offset).
    kfi = np.array([int(np.argmin(np.abs(t - hts[k]))) for k in kf_idx])
    dth = wrap(opt[:, 2] - own_kf[:, 2])
    ct, st_ = np.cos(dth), np.sin(dth)
    Tx = opt[:, 0] - (ct * own_kf[:, 0] - st_ * own_kf[:, 1])
    Ty = opt[:, 1] - (st_ * own_kf[:, 0] + ct * own_kf[:, 1])
    idx = np.arange(len(s))
    Txi = np.interp(idx, kfi, Tx)
    Tyi = np.interp(idx, kfi, Ty)
    dthi = np.interp(idx, kfi, np.unwrap(dth))
    ci, si = np.cos(dthi), np.sin(dthi)
    corr = np.zeros_like(own)
    corr[:, 0] = Txi + ci * own[:, 0] - si * own[:, 1]
    corr[:, 1] = Tyi + si * own[:, 0] + ci * own[:, 1]
    corr[:, 2] = wrap(own[:, 2] + dthi)

    d_own = np.hypot(own[:, 0] - gxs, own[:, 1] - gys)
    d_cor = np.hypot(corr[:, 0] - gxs, corr[:, 1] - gys)
    print(f"DRIFT vs GT ({gt_path:.0f} m path): own({src}+speed) end {d_own[-1]:.0f}m ({100*d_own[-1]/gt_path:.0f}%) "
          f"→ FULL-CLOSED end {d_cor[-1]:.0f}m ({100*d_cor[-1]/gt_path:.0f}%) · median {np.median(d_own):.0f}→{np.median(d_cor):.0f}m")

    iz, ix = np.mgrid[0:NZ, 0:NX]
    z_m = ((iz + 0.5) * _CZ * U_M).ravel(); x_m = (((ix + 0.5) * _CX - X_MAX) * U_M).ravel()

    def stitch(poses):
        occ = []
        for kk in range(len(held)):
            j = int(np.argmin(np.abs(t - hts[kk])))
            pxk, pyk, hk = poses[j]
            mass = held[kk][NB:].ravel() == 2
            if mass.any():
                c, sn = math.cos(hk), math.sin(hk)
                occ.append(np.column_stack([pxk + z_m[mass] * c - x_m[mass] * sn,
                                            pyk + z_m[mass] * sn + x_m[mass] * c]))
        return np.concatenate(occ) if occ else np.empty((0, 2))

    fig, ax = plt.subplots(1, 2, figsize=(20, 10))
    for a, (poses, occ, ttl) in zip(ax, [(own, stitch(own), f"own steer+speed ({100*d_own[-1]/gt_path:.0f}% drift)"),
                                         (corr, stitch(corr), f"FULL-CLOSED ({100*d_cor[-1]/gt_path:.0f}% drift)")]):
        lo = np.vstack([poses[:, :2], np.column_stack([gxs, gys])]).min(0) - 30
        hi = np.vstack([poses[:, :2], np.column_stack([gxs, gys])]).max(0) + 30
        nx, ny = max(1, int(hi[0] - lo[0])), max(1, int(hi[1] - lo[1]))
        Hh, _, _ = np.histogram2d(occ[:, 0], occ[:, 1], bins=[nx, ny], range=[[lo[0], hi[0]], [lo[1], hi[1]]])
        a.imshow(np.clip(Hh.T, 0, np.percentile(Hh[Hh > 0], 96)), origin="lower",
                 extent=[lo[0], hi[0], lo[1], hi[1]], cmap="pink_r", interpolation="nearest")
        a.plot(gxs, gys, "-", color="#1565c0", lw=1.4, alpha=0.6, label="GT")
        a.plot(poses[:, 0], poses[:, 1], "-", color="#c0392b", lw=1.2, alpha=0.85, label="estimate")
        a.set_aspect("equal"); a.set_title(ttl, fontsize=11); a.legend(loc="upper right")
    fig.suptitle(f"FULL CLOSURE: {src} heading (corr {head_corr:.2f}) + ground-flow speed → own path-"
                 f"integration median {np.median(d_own):.0f} m ({100*np.median(d_own)/gt_path:.0f}%) of {gt_path:.0f} m "
                 f"· end {100*d_own[-1]/gt_path:.0f}% · both senses proprioceptive (gyro + vision)", fontsize=12)
    out = os.path.join(DATA, "held_map_fullclose.png")
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"→ {os.path.relpath(out, _ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
