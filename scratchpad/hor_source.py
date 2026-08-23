"""ОТКУДА ГОРИЗОНТ ЧЕСТНЕЕ: ДЕТЕКТОР, ПОСАДКА ИЛИ ОТВЕС — все трое против ОДНОЙ истины.

Истина — совместная подгонка `1/Z = (tanθ + δ)/h` по МЕТРИЧЕСКОЙ глубине мира и углам сетчатки
на клетках ДОРОГИ: это точка схода той поверхности, по которой я еду, и приору пола нужна она.
Кандидаты, каждый со своим датчиком:
    ДЕТЕКТОР      первая строка с ненулевой близостью, мерена ОДИН раз   (стои́т сегодня)
    ПОСАДКА       тангаж кузова ⊕ вынос глаза — проприоцепция            (кандидат)
    ОТВЕС         наклон из удельной силы — отолиты                      (кандидат)
"""
import os, sys, math, inspect as _insp
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
from utils.determinism import pin
from api.runtime import Runtime
from process.metadrive_world import MetaDriveWorld, _SENSOR_HPR
import process.video as _V
pin()
rt = Runtime(auto_load=False)
w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
acc = set(_insp.signature(rt.feed_video_frame).parameters)
st = th = 0.0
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
    law = w.depth_law()
    zt = _V._sample_angles(np.asarray(w._depth_m(), float), law, sc.th_y, sc.th_x)
    sem = _V._sample_angles(np.asarray(w.semantic, float), law, sc.th_y, sc.th_x, order=0)
    drv = float(np.median(w.semantic[-4:, w.semantic.shape[1]//2-8:w.semantic.shape[1]//2+8]))
    road = np.isfinite(sem) & (np.abs(sem - drv) < 0.5) & np.isfinite(zt) & (zt > 3) & (zt < 40)
    z_h = np.asarray(sc.z, float)
    m = road & np.isfinite(z_h) & (z_h > 0)
    ty = np.tan(np.asarray(sc.th_y, float))[:, None] * np.ones((1, z_h.shape[1]))
    mg = m & (ty > 0.02)
    if mg.sum() < 200:
        continue
    _c2 = np.linalg.lstsq(np.stack([ty[mg], np.ones(int(mg.sum()))], axis=1),
                          1.0 / np.maximum(zt[mg], 1e-6), rcond=None)[0]
    _h = 1.0 / max(float(_c2[0]), 1e-9)
    d_true = float(_c2[1]) * _h                      # промах ДЕТЕКТОРА, в тангенсах
    # ⊙ ПОСАДКА: тангаж кузова ⊕ вынос глаза. Оба — факты ТЕЛА, а не утверждения о мире.
    bp = float(w.env.agent.origin.getHpr()[1])
    tan_seat = math.tan(math.radians(-(_SENSOR_HPR[1] + bp)))
    # ⊙ ОТВЕС: наклон из удельной силы (отолиты), со всей своей неоднозначностью
    fx, fy, fz = w.spec_force()
    tan_plumb = -fy / fz
    # детектор в тангенсах — из объявленной им доли
    f_px = 0.5 * float(w.w) / math.tan(math.radians(law["fov_deg"]) * 0.5)
    tan_det = (0.5 - float(law["horizon_frac"])) * float(w.h) / f_px
    R.append((d_true, tan_det, tan_seat, tan_plumb, float(w.g_lon)))
a = np.asarray(R)
tan_truth = a[:, 1] + a[:, 0]        # истина = где стои́т детектор ПЛЮС его промах
print(f"\nкадров {len(a)} · истина = точка схода ДОРОГИ (совместная подгонка)\n")
print("  кандидат      промах, мрад (медиана)   разброс, мрад   датчик")
for nm, col, src in (("ДЕТЕКТОР", a[:, 1], "первая строка с глубиной, мерен ОДИН раз"),
                     ("ПОСАДКА ", a[:, 2], "тангаж кузова ⊕ вынос — проприоцепция"),
                     ("ОТВЕС   ", a[:, 3], "удельная сила — отолиты")):
    e = (col - tan_truth) * 1e3
    print(f"  {nm}        {np.median(e):+8.1f}            {e.std():7.1f}      {src}")
print(f"\n  ⊙ истина сама гуляет по кадрам на {tan_truth.std()*1e3:.1f} мрад"
      f" · corr(промах ОТВЕСА, g_lon) {np.corrcoef(a[:,3]-tan_truth, a[:,4])[0,1]:+.3f}")
