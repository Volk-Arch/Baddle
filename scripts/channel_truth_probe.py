"""СУДЬЯ КАНАЛА ГЛУБИНЫ — ТАМ, ГДЕ ПЛОСКОСТЬ МОЛЧИТ.

⚠⚠ ДОРОГОЙ КАНАЛ СУДИТЬ НЕЛЬЗЯ, И ЭТО МЕРЕНО (08-24): на клетках пола ответ принадлежит
ПЛОСКОСТИ — расхождение с ней **2.7%** ещё до всяких правок, — а вне пола у плоскости вес РОВНО
НОЛЬ (`p_pl = where(floor, ..., 0)`). Значит дорожный прибор НАГРАЖДАЕТ МОЛЧАНИЕ стерео:
«дальность на дороге улучшилась» может означать «канал замолчал». Пять итераций подряд 08-24 были
судимы именно так. ⇒ здесь маска ОБРАТНАЯ: всё, что НЕ дорога.

Что печатает: подгонку `q_канала = A·q_истины + C` по полосам ИСТИННОЙ дальности.
    A ≠ 1   мультипликативный сдвиг — врёт масштаб (диспаритет · частота · база)
    C ≠ 0   аддитивный — постоянный сдвиг диспаритета либо смещённый нуль углов
⊙ Прибор ВОСПРОИЗВОДИМ БИТ В БИТ: 22 кадра от холодного старта с фиксированным газом.
⊙ Ручка: `BADDLE_SPATIAL_FREQS` — развернуть по составу банка октав.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/channel_truth_probe.py
"""

import os, sys, math, inspect as _insp
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np

DELTA, N = 0.0180, int(os.environ.get("N", 22))
BANDS = [(3, 8), (8, 15), (15, 30)]
COV = {b: [0, 0] for b in BANDS}


def run():
    from utils.determinism import pin
    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld
    import process.video as _V
    _orig = MetaDriveWorld.depth_law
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
        st = th = 0.3 if i else 0.0
        sc = getattr(getattr(rt, "_video_stream", None), "_scene", None)
        if sc is None or sc.z is None or i < 10:
            continue
        law = w.depth_law()
        zt = _V._sample_angles(np.asarray(w._depth_m(), float), law, sc.th_y, sc.th_x)
        sem = _V._sample_angles(np.asarray(w.semantic, float), law, sc.th_y, sc.th_x, order=0)
        drv = float(np.median(w.semantic[-4:, w.semantic.shape[1]//2-8:w.semantic.shape[1]//2+8]))
        # ⊙ НЕ ДОРОГА: там, где плоскость молчит и канал отвечает один.
        road = (np.isfinite(sem) & (np.abs(sem - drv) >= 0.5)
                & np.isfinite(zt) & (zt > 3) & (zt < 40))
        zh = np.asarray(sc.z, float)
        m = road & np.isfinite(zh) & (zh > 0)
        if m.sum() < 200:
            continue
        QT.append(1.0 / zt[m]); QC.append(1.0 / (zh[m] * float(law["eye_h"]))); ZT.append(zt[m])
        _rd = road & np.isfinite(zt)
        for _lo, _hi in BANDS:
            _b = _rd & (zt >= _lo) & (zt < _hi)
            COV[(_lo, _hi)][0] += int(_b.sum())
            COV[(_lo, _hi)][1] += int((_b & m).sum())
    return np.concatenate(QT), np.concatenate(QC), np.concatenate(ZT)


qt, qc, zt = run()
name = os.environ.get("BADDLE_SPATIAL_FREQS", "0.05,0.10,0.25")

print(f"\n  октавы {name:18s} клеток {qt.size}")
for lo, hi in BANDS:
    s = (zt >= lo) & (zt < hi)
    if s.sum() < 200:
        print(f"    {lo:2d}-{hi:2d} м   — мало клеток ({int(s.sum())})"); continue
    A, C = np.linalg.lstsq(np.stack([qt[s], np.ones(int(s.sum()))], axis=1), qc[s], rcond=None)[0]
    print(f"    {lo:2d}-{hi:2d} м   A = {A:.4f}   C = {C:+.5f}   завышение {np.median(qt[s]/qc[s])-1:+7.1%}"
          f"   ОХВАТ {COV[(lo,hi)][1]}/{COV[(lo,hi)][0]} = {COV[(lo,hi)][1]/max(COV[(lo,hi)][0],1):.1%}")
