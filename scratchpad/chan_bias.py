"""ОСТАТОК КАНАЛА, РАЗВЕДЁННЫЙ ПО РОДУ — обе ветки на ОДНИХ кадрах и одном пулировании.

Подгоняется `q_канала = A·q_истины + C` в МЕТРИЧЕСКОЙ обратной дальности (единицы дома не
участвуют, контракт тоже: истина берётся у метрической глубины мира, углы — у сетчатки).

    A ≠ 1   мультипликативный сдвиг — врёт ОДИН масштаб (диспаритет / частота / база)
    C ≠ 0   аддитивный — постоянный сдвиг ДИСПАРИТЕТА либо смещённый нуль углов

⊙ Смещение горизонта входит в `q` АДДИТИВНО ⇒ зажим обязан двигать C и не трогать A.
  Сдвинется A — модель неверна.
"""
import os, sys, math, inspect as _insp
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
from utils.determinism import pin
from api.runtime import Runtime
from process.metadrive_world import MetaDriveWorld
import process.video as _V

DELTA = float(os.environ.get("HC_DELTA", "0.0180"))
N = int(os.environ.get("N", 24))
_orig_law = MetaDriveWorld.depth_law


def run(K):
    def _patched(self):
        law = dict(_orig_law(self))
        f_px = 0.5 * float(self.w) / max(math.tan(math.radians(law["fov_deg"]) * 0.5), 1e-9)
        law["horizon_frac"] = float(law["horizon_frac"]) - K * DELTA * f_px / float(self.h)
        return law
    MetaDriveWorld.depth_law = _patched
    pin()
    rt = Runtime(auto_load=False)
    w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
    acc = set(_insp.signature(rt.feed_video_frame).parameters)
    st = th = 0.0
    QT, QC, ZT = [], [], []
    for i in range(N):
        w.step(0.06, steer=st, throttle=th); fr = w.render()
        c, cs, kk = w.take_hits(); thin = (i % 3 != 0)
        kw = dict(semantic=w.semantic, nav=float(w.nav_hint()), depth_law=w.depth_law(), crashed=c,
                  crash_speed=cs, crash_kinds=kk, g_lat=float(w.g_lat), g_lon=float(w.g_lon),
                  offroad=bool(w.offroad), skip_recall=True, dt=0.06, thin=thin)
        if not thin: kw["frame_right"] = w.render_right()
        rt.feed_video_frame(fr, **{k2: v for k2, v in kw.items() if k2 in acc})
        w.sway(0.0); st = 0.0; th = 0.3
        vs = getattr(rt, "_video_stream", None); sc = getattr(vs, "_scene", None)
        if sc is None or sc.z is None or i < 10:
            continue
        law = w.depth_law()
        zt = _V._sample_angles(np.asarray(w._depth_m(), float), law, sc.th_y, sc.th_x)
        sem = _V._sample_angles(np.asarray(w.semantic, float), law, sc.th_y, sc.th_x, order=0)
        drv = float(np.median(w.semantic[-4:, w.semantic.shape[1]//2-8:w.semantic.shape[1]//2+8]))
        road = np.isfinite(sem) & (np.abs(sem - drv) < 0.5) & np.isfinite(zt) & (zt > 3) & (zt < 40)
        z_h = np.asarray(sc.z, float)
        m = road & np.isfinite(z_h) & (z_h > 0)
        if m.sum() < 200:
            continue
        QT.append(1.0 / zt[m]); QC.append(1.0 / (z_h[m] * float(law["eye_h"]))); ZT.append(zt[m])
    try:
        w.close()
    except Exception:
        pass
    MetaDriveWorld.depth_law = _orig_law
    return np.concatenate(QT), np.concatenate(QC), np.concatenate(ZT)


BD = [(3, 8), (8, 15), (15, 25), (25, 40)]
out = {}
for K in (0.0, 1.0):
    qt, qc, zt = run(K)
    A, C = np.linalg.lstsq(np.stack([qt, np.ones(qt.size)], axis=1), qc, rcond=None)[0]
    bands = []
    for lo, hi in BD:
        s = (zt >= lo) & (zt < hi)
        bands.append((np.median(qt[s] / qc[s]) - 1.0, int(s.sum())) if s.sum() > 100 else (np.nan, 0))
    out[K] = (A, C, np.median(qt / qc) - 1.0, qt.size, bands)

print(f"\nсмещение мерено {DELTA*1e3:+.1f} мрад · кадров {N} · обе ветки на одних кадрах\n")
print("  зажим      A (масштаб)    C (1/м)     завышение целиком   клеток")
for K in (0.0, 1.0):
    A, C, ov, n, _ = out[K]
    print(f"  k={K:.0f}       {A:8.4f}    {C:+9.5f}      {ov:+8.1%}        {n:8d}")
print("\n  завышение ПО ПОЛОСАМ (клеток)")
print("  зажим   " + "".join(f"{lo}-{hi} м".rjust(18) for lo, hi in BD))
for K in (0.0, 1.0):
    _, _, _, _, b = out[K]
    print(f"  k={K:.0f}     " + "".join(f"{v:+7.1%} ({c//1000}k)".rjust(18) for v, c in b))
A0, C0 = out[0.0][0], out[0.0][1]
A1, C1 = out[1.0][0], out[1.0][1]
print(f"\n  ⇒ зажим сдвинул A на {A1-A0:+.4f} ({(A1-A0)/A0:+.1%}) · C на {C1-C0:+.5f}"
      f" ({(C1-C0)/abs(C0):+.0%})")
print(f"  ⊙ C в единицах дома: {C1*2.043:+.5f} на высоту ⇒ диспаритет "
      f"{C1*2.043*0.064/2.043*(0.5*1024/math.tan(math.radians(60)*0.5)):+.3f} px постоянного сдвига")
