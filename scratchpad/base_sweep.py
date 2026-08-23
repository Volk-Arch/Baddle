"""ОТКУДА МУЛЬТИПЛИКАТИВНЫЕ 10%: ПЕРЕВОД ИЛИ УСАДКА — развёртка по РАЗНОСУ ГЛАЗ.

Правый глаз рендерится на разных базах, база объявляется в контракте ТОЙ ЖЕ. Истина мира не
меняется, а физический диспаритет меняется втрое ⇒

    A постоянен  ⇒ врёт ПЕРЕВОД: одна константа (фокус · база · плотность выборки)
    A → 1 с базой ⇒ УСАДКА оценки: усреднение по ориентациям / завёртывание фазы

⊙ Горизонт зажат (k=1), чтобы аддитивный член не мешал читать наклон.
"""
import os, sys, math, inspect as _insp
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
from utils.determinism import pin
from api.runtime import Runtime
from process.metadrive_world import MetaDriveWorld
import process.video as _V

DELTA, K, N = 0.0180, 1.0, int(os.environ.get("N", 24))
BASES = [float(x) for x in os.environ.get("BS", "0.032,0.064,0.128").split(",")]
_orig_law = MetaDriveWorld.depth_law


def run(B):
    def _patched(self):
        law = dict(_orig_law(self))
        f_px = 0.5 * float(self.w) / max(math.tan(math.radians(law["fov_deg"]) * 0.5), 1e-9)
        law["horizon_frac"] = float(law["horizon_frac"]) - K * DELTA * f_px / float(self.h)
        law["baseline"] = B
        return law
    MetaDriveWorld.depth_law = _patched
    pin()
    rt = Runtime(auto_load=False)
    w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
    acc = set(_insp.signature(rt.feed_video_frame).parameters)
    st = th = 0.0
    QT, QC = [], []
    for i in range(N):
        w.step(0.06, steer=st, throttle=th); fr = w.render()
        c, cs, kk = w.take_hits(); thin = (i % 3 != 0)
        kw = dict(semantic=w.semantic, nav=float(w.nav_hint()), depth_law=w.depth_law(), crashed=c,
                  crash_speed=cs, crash_kinds=kk, g_lat=float(w.g_lat), g_lon=float(w.g_lon),
                  offroad=bool(w.offroad), skip_recall=True, dt=0.06, thin=thin)
        if not thin: kw["frame_right"] = w.render_right(baseline=B)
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
        QT.append(1.0 / zt[m]); QC.append(1.0 / (z_h[m] * float(law["eye_h"])))
    try:
        w.close()
    except Exception:
        pass
    MetaDriveWorld.depth_law = _orig_law
    return np.concatenate(QT), np.concatenate(QC)


print(f"\nгоризонт зажат k={K} · кадров {N}\n")
print("  база, мм   диспаритет×   A (масштаб)     C (1/м)    завышение   клеток")
for B in BASES:
    qt, qc = run(B)
    A, C = np.linalg.lstsq(np.stack([qt, np.ones(qt.size)], axis=1), qc, rcond=None)[0]
    print(f"   {B*1000:5.0f}     {B/0.064:5.2f}×    {A:8.4f}   {C:+9.5f}   "
          f"{np.median(qt/qc)-1:+7.1%}   {qt.size:8d}")
