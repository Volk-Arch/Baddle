"""ЗАЖИМ ГОРИЗОНТА: сколько из завышения дальности рождено СМЕЩЁННЫМ НУЛЁМ УГЛОВ.

Горизонт объявлен детектором (`_measure_horizon` — первая строка с ненулевой близостью) и мерен
совместной подгонкой как смещённый на +18 мрад. Он задаёт нуль `th_y`, на котором строится
приор пола `_z_floor = 1/tan(th_y)`, а фаза меряет ОСТАТОК ОТ ПРИОРА ⇒ смещение обязано ехать
в дальность. Проверяется ЗАЖИМОМ: объявить горизонт сдвинутым и спросить канал.

⊙ Ничего в дереве не трогается: `depth_law` подменяется на время прогона.
⊙ Самопроверка: при верном сдвиге подгонянное смещение обязано пойти к НУЛЮ, а `h` остаться 2.043.
"""
import os, sys, math, inspect as _insp
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
from utils.determinism import pin
from api.runtime import Runtime
from process.metadrive_world import MetaDriveWorld
import process.video as _V

DELTA = float(os.environ.get("HC_DELTA", "0.0180"))     # мерено вчера, рад (в тангенсах)
KS = [float(x) for x in os.environ.get("HC_KS", "0,0.5,1,1.5").split(",")]
N = int(os.environ.get("N", 24))
_orig_law = MetaDriveWorld.depth_law


def run(k: float):
    """k — доля измеренного смещения, на которую ПОДНИМАЕТСЯ объявленный горизонт."""
    shift = {"frac": 0.0}

    def _patched(self):
        law = dict(_orig_law(self))
        f_px = 0.5 * float(self.w) / max(math.tan(math.radians(law["fov_deg"]) * 0.5), 1e-9)
        # ⊙ горизонт ВЫШЕ по кадру ⇒ доля МЕНЬШЕ ⇒ `tan θ` у той же клетки БОЛЬШЕ на `k·DELTA`
        shift["frac"] = k * DELTA * f_px / float(self.h)
        law["horizon_frac"] = float(law["horizon_frac"]) - shift["frac"]
        return law

    MetaDriveWorld.depth_law = _patched
    pin()
    rt = Runtime(auto_load=False)
    w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
    acc = set(_insp.signature(rt.feed_video_frame).parameters)
    st = th = 0.0
    R = []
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
        ty = np.tan(np.asarray(sc.th_y, float))[:, None] * np.ones((1, z_h.shape[1]))
        mg = m & (ty > 0.02)
        _x, _y = ty[mg], 1.0 / np.maximum(zt[mg], 1e-6)
        _c2, *_ = np.linalg.lstsq(np.stack([_x, np.ones(_x.size)], axis=1), _y, rcond=None)
        _h = 1.0 / max(float(_c2[0]), 1e-9)
        R.append((float(np.median(zt[m] / z_h[m])), _h, float(_c2[1]) * _h, int(m.sum())))
    try:
        w.close()
    except Exception:
        pass
    MetaDriveWorld.depth_law = _orig_law
    a = np.asarray(R, dtype=float)
    return shift["frac"], a


print(f"смещение мерено {DELTA*1e3:+.1f} мрад · кадров {N}\n")
print("  k    горизонт   канал м/выс   ЗАВЫШЕНИЕ    h подгон   остаток гориз   клеток")
for k in KS:
    fr, a = run(k)
    if not len(a):
        print(f"{k:5.2f}   —  пусто"); continue
    ch, hj, dj, cnt = (np.median(a[:, 0]), np.median(a[:, 1]),
                       np.median(a[:, 2]), np.median(a[:, 3]))
    print(f"{k:5.2f}  −{fr*576:5.1f} стр  {ch:8.3f}   {hj/ch-1.0:+8.1%}   {hj:7.3f}"
          f"   {dj*1e3:+8.1f} мрад  {int(cnt):7d}")
