"""held_field_map_ownpose — the SELF-CONTAINED map: stitch the held-field on the substrate's OWN
path-integration, not oracle poses. Heading from `_egomotion` dx (r=0.98); forward speed from DEPTH-FLOW
(the fall of static structure's depth once the turn is aligned out) — because vision-zoom can't carry
driving speed (parallax) and the capture has no motor efference.

⚠ CARLA depth is noisy at EDGES/silhouettes (Igor) — so the depth-flow uses ONLY smooth near pixels (low
depth-gradient) with a median, and the wrapped border of the rotation-align shift is dropped.

Reports: forward-speed vs truth · own-pose drift vs truth · then stitches the map on OWN pose. The heading
integrates near-perfectly per step but ACCUMULATES over a lap, so the honest expectation is a locally
coherent, globally drifting map — which is exactly what motivates loop-closure (the next piece).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/held_field_map_ownpose.py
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

from process.eye_field import EyeField  # noqa: E402
from measure_ops import phase_ego as _egomotion  # noqa: E402
from process.carla_host import (VIEW_M, V_DESIGN_H,  # noqa: E402
                                nearness)   # метры мира → канал субстрата, один закон

DATA = os.path.join(_ROOT, "media", "carla_drive_route")
W, H, FOV = 256, 144, 90.0
LAW = {"fov_deg": 90.0, "v_design": V_DESIGN_H}
DT, DESIGN_MS, U_M = 0.2, 8.3, VIEW_M / 8.0
KYAW = FOV / W                 # deg per px (the r=0.98 law)



def forward_step(Di, Di1, dx):
    """Metres advanced between frames = the fall of static structure's depth, after aligning the turn
    out (shift Di by the ego image shift). EDGE-ROBUST: only smooth near pixels, median."""
    sh = int(round(dx))
    Di_al = np.roll(Di, sh, axis=1)
    gy, gx = np.gradient(Di1)
    grad = np.hypot(gx, gy)
    m = (Di_al > 2.0) & (Di_al < 40.0) & (Di1 < 40.0) & (grad < 1.5)   # smooth near, not an edge
    if sh > 0:
        m[:, :sh] = False
    elif sh < 0:
        m[:, sh:] = False
    d = (Di_al - Di1)[m]
    return float(np.median(d)) if d.size > 40 else np.nan


def main():
    frames = np.load(os.path.join(DATA, "frames.npy"), mmap_mode="r")
    depths = np.load(os.path.join(DATA, "depths.npy"), mmap_mode="r")
    poses = np.asarray(np.load(os.path.join(DATA, "poses.npy")))
    laps = sorted(set(poses[:, 3].astype(int).tolist()))

    # ⊗⊗⊗⊗ СЕТКА БЕРЁТСЯ У ПОЛЯ, А НЕ ОБЪЯВЛЯЕТСЯ. Здесь стояли константы СТАРОЙ сетки
    # (`NZ`, `NX`, `_CZ`, `_CX`, `X_MAX`) — их пережил переезд поля в координаты глаза 08-04, и
    # проба продолжала считать мир по геометрии органа, которого в тике уже нет. Новое поле само
    # говорит, где лежит клетка (`world_zx()` — дальность и поперечное смещение в ВЫСОТАХ ГЛАЗА),
    # а `U_M` переводит их в метры, потому что позы записи в метрах. ⊙ Строится ПОСЛЕ первой сборки:
    # форма сетки зависит от кадра, и объявить её заранее значит снова объявить чужую геометрию.
    z_m = x_m = None

    fe_all, ft_all = [], []
    occ_own, ego_own, ego_true = [], [], []
    drifts = []
    for lap in laps:
        sel = np.where(poses[:, 3].astype(int) == lap)[0]
        fld = EyeField()
        prev = None
        prevD = None
        # own pose seeded at the lap's true start (a real drive knows its start / sets an origin)
        px, py = float(poses[sel[0], 0]), float(poses[sel[0], 1])
        head = math.radians(float(poses[sel[0], 2]))
        last_v = 3.0
        for i in sel:
            arr = np.asarray(frames[i], dtype=float)
            D = np.asarray(depths[i], dtype=float)
            dx = 0.0
            fstep = np.nan
            if prev is not None:
                try:
                    dx, _ = _egomotion(prev, arr)
                except Exception:
                    dx = 0.0
                fstep = forward_step(prevD, D, dx)
            prev, prevD = arr, D
            # forward speed: depth-flow if valid, else carry last
            if not np.isnan(fstep) and fstep >= 0:
                v = fstep / DT
                last_v = 0.5 * last_v + 0.5 * v
            v = last_v
            if i != sel[0]:
                fe_all.append(v * DT)
                ft_all.append(float(np.hypot(*(poses[i, :2] - poses[i - 1, :2]))))
            # integrate OWN pose: heading from dx, step from depth-flow
            head += math.radians(dx * KYAW)
            px += (v * DT) * math.cos(head)
            py += (v * DT) * math.sin(head)
            ego_own.append((px, py))
            ego_true.append(tuple(poses[i, :2]))
            drifts.append(math.hypot(px - poses[i, 0], py - poses[i, 1]))
            # field build (for the held-BEV structure) + stitch on OWN pose
            sf = float(np.clip(v / DESIGN_MS, 0.05, 1.0))
            try:
                fld.build(nearness(D), speed_frac=sf, law=LAW, ego_dx_px=float(dx), dt_s=DT)
            except Exception:
                continue
            if fld._held is None:
                continue
            if z_m is None:
                _Z, _X = fld.world_zx()
                _Zb, _Xb = np.broadcast_arrays(_Z, _X)
                z_m, x_m = (_Zb * U_M).ravel(), (_Xb * U_M).ravel()
            fwd = fld._held[0].ravel()      # ⊙ у поля глаза «вперёд» — вся сетка, смещения NB нет
            mass = fwd == 2
            if mass.any():
                c, s = math.cos(head), math.sin(head)
                gx = px + z_m[mass] * c - x_m[mass] * s
                gy = py + z_m[mass] * s + x_m[mass] * c
                occ_own.append(np.column_stack([gx, gy]))
        print(f"  lap {lap}: {len(sel)} frames · own-pose drift end {drifts[-1]:.0f} m", flush=True)

    fe, ft = np.array(fe_all), np.array(ft_all)
    good = np.isfinite(fe) & np.isfinite(ft)
    rB = float(np.corrcoef(fe[good], ft[good])[0, 1]) if good.sum() > 5 else 0.0
    print(f"\nforward speed (depth-flow) vs truth: corr {rB:+.2f} · "
          f"est median {np.median(fe[good]):.2f} m/step · true {np.median(ft[good]):.2f} m/step")
    dr = np.array(drifts)
    print(f"own-pose drift: median {np.median(dr):.0f} m · max {dr.max():.0f} m "
          f"(heading r=0.98 per step still ACCUMULATES → needs loop-closure)")

    occ = np.concatenate(occ_own) if occ_own else np.empty((0, 2))
    et = np.array(ego_true)
    eo = np.array(ego_own)
    lo = et.min(0) - 40
    hi = et.max(0) + 40
    Hh, _, _ = np.histogram2d(occ[:, 0], occ[:, 1], bins=[int(hi[0] - lo[0]), int(hi[1] - lo[1])],
                              range=[[lo[0], hi[0]], [lo[1], hi[1]]])
    dens = np.clip(Hh.T, 0, np.percentile(Hh[Hh > 0], 96) if (Hh > 0).any() else 1)
    fig, ax = plt.subplots(figsize=(11, 11))
    ax.imshow(dens, origin="lower", extent=[lo[0], hi[0], lo[1], hi[1]], cmap="pink_r",
              interpolation="nearest")
    ax.plot(et[:, 0], et[:, 1], "-", color="#1565c0", lw=1.0, alpha=0.6, label="true path")
    ax.plot(eo[:, 0], eo[:, 1], "-", color="#c0392b", lw=1.0, alpha=0.7, label="OWN path-integration")
    ax.set_aspect("equal")
    ax.legend(loc="upper right")
    ax.set_title(f"held map on the substrate's OWN pose (heading dx + depth-flow speed)\n"
                 f"forward corr {rB:+.2f} · drift median {np.median(dr):.0f} m — locally coherent, globally drifts",
                 fontsize=11)
    out = os.path.join(DATA, "held_map_ownpose.png")
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"→ {os.path.relpath(out, _ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
