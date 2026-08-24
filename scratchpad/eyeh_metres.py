"""КАКАЯ ВЫСОТА ГЛАЗА ВЕРНА — спрошено В МЕТРАХ, где контракт не участвует.
Субстрат отдаёт `z` в ВЫСОТАХ. Умножив на объявленную высоту, получаем метры и сравниваем с
метрической глубиной мира на клетках ПОЛА. Верна та высота, при которой сходится."""
import os, sys, inspect as _insp
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
from utils.determinism import pin
pin()
from api.runtime import Runtime
from process.metadrive_world import MetaDriveWorld
import process.video as _V
rt = Runtime(auto_load=False); w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
acc = set(_insp.signature(rt.feed_video_frame).parameters); st = th = 0.0
R = []
for i in range(int(os.environ.get("N", 24))):
    w.step(0.06, steer=st, throttle=th); fr = w.render()
    c, cs, k = w.take_hits(); thin = (i % 3 != 0)
    kw = dict(semantic=w.semantic, nav=float(w.nav_hint()), depth_law=w.depth_law(), crashed=c,
              crash_speed=cs, crash_kinds=k, g_lat=float(w.g_lat), g_lon=float(w.g_lon),
              offroad=bool(w.offroad), skip_recall=True, dt=0.06, thin=thin)
    if not thin: kw["frame_right"] = w.render_right()
    rt.feed_video_frame(fr, **{k2: v for k2, v in kw.items() if k2 in acc})
    w.sway(0.0); st = 0.0; th = 0.3
    vs = getattr(rt, "_video_stream", None); sc = getattr(vs, "_scene", None)
    if sc is None or sc.z is None or i < 10:
        continue
    law = w.depth_law(); law = dict(law) if not isinstance(law, dict) else law
    zm = w._depth_m()                      # МЕТРЫ, прямо у мира
    zt = _V._sample_angles(np.asarray(zm, float), law, sc.th_y, sc.th_x)
    sem = _V._sample_angles(np.asarray(w.semantic, float), law, sc.th_y, sc.th_x, order=0)
    drv = float(np.median(w.semantic[-4:, w.semantic.shape[1]//2-8:w.semantic.shape[1]//2+8]))
    road = np.isfinite(sem) & (np.abs(sem - drv) < 0.5) & np.isfinite(zt) & (zt > 3) & (zt < 40)
    z_h = np.asarray(sc.z, float)
    m = road & np.isfinite(z_h) & (z_h > 0)
    if m.sum() < 200:
        continue
    # ⭐ ЧИСТАЯ ГЕОМЕТРИЯ: у точки ПОЛА `h = Z·tanθ`. Канал сюда не входит вовсе — только
    #   метрическая глубина МИРА и углы СЕТЧАТКИ. Это и есть настоящая высота глаза над дорогой.
    ty = np.tan(np.asarray(sc.th_y, float))[:, None] * np.ones((1, z_h.shape[1]))
    mg = m & (ty > 0.02)
    # ⊙ И В ЧЁМ ВЫРАЖЕНА ИСТИНА СУДЬИ: `tru = Z_MAX·(1 − nearness/scale)`. Отношение к МЕТРАМ
    #   говорит, какой высотой она живёт — прибор обязан объявить свою единицу.
    from process.scene import Z_MAX, Z_MIN
    from process.carla_host import _DEPTH_SCALE as _SC
    _tru = Z_MAX * (1.0 - np.clip(np.asarray(w.depth, float), 0.0, _SC) / _SC)
    _tra = _V._sample_angles(_tru, law, sc.th_y, sc.th_x)
    _mm = m & np.isfinite(_tra) & (_tra > 1)
    # ⭐⭐ СОВМЕСТНАЯ ПОДГОНКА, РАЗВОДЯЩАЯ ВЫСОТУ И ГОРИЗОНТ: у точки пола `1/Z = (tanθ + δ)/h`,
    #   то есть прямая `y = x/h + δ/h`. Наклон даёт ВЫСОТУ, свободный член — смещение ГОРИЗОНТА.
    #   Ни канала, ни контракта: только метрическая глубина мира и углы сетчатки.
    _x, _y = ty[mg], 1.0 / np.maximum(zt[mg], 1e-6)
    _A2 = np.stack([_x, np.ones(_x.size)], axis=1)
    _c2, *_ = np.linalg.lstsq(_A2, _y, rcond=None)
    _h_joint = 1.0 / max(float(_c2[0]), 1e-9)
    _d_joint = float(_c2[1]) * _h_joint
    R.append((float(np.median(zt[m] / z_h[m])), float(np.median(zt[mg] * ty[mg])),
              float(np.median(zt[_mm] / _tra[_mm])), _h_joint, _d_joint))
a = np.asarray(R)
print(f"кадров {len(a)}")
print(f"  ОБЪЯВЛЕНО контрактом: {law.get('eye_h'):.3f} м")
print(f"  через КАНАЛ (метров на «высоту» субстрата): медиана {np.median(a[:,0]):.3f}"
      f" · p10 {np.quantile(a[:,0],0.1):.3f} · p90 {np.quantile(a[:,0],0.9):.3f}")
print(f"  ЧИСТАЯ ГЕОМЕТРИЯ `h = Z·tanθ` (канала нет): медиана **{np.median(a[:,1]):.3f} м**"
      f" · p10 {np.quantile(a[:,1],0.1):.3f} · p90 {np.quantile(a[:,1],0.9):.3f}")
print(f"  ЕДИНИЦА ИСТИНЫ СУДЬИ (метров мира на одну её «высоту»): {np.median(a[:,2]):.3f} м")
print(f"  ⭐ СОВМЕСТНО (высота и горизонт врозь): h = **{np.median(a[:,3]):.3f} м**"
      f" (p10 {np.quantile(a[:,3],0.1):.3f} · p90 {np.quantile(a[:,3],0.9):.3f})"
      f" · смещение горизонта {np.median(a[:,4])*1e3:+.1f} мрад")
