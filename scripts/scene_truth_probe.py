"""scene_truth — СУДЬЯ ЗРЕНИЯ, А НЕ ЕЗДЫ. Что сцена знает о мире против того, что в мире есть.

⚠⚠⚠⚠ ПОВОД (рамка Игоря 08-16): «мерять надо то, что будет использоваться для вождения, а не
вождение через зрение мерять». Весь день зрение судилось ЭТАЛОНОМ ЕЗДЫ — 700 кадров × 10 сидов,
где в цепь входят руль, педаль, вигор, разведка и сцепление мира. Такой судья отвечает шумом
больше эффекта: два прогона ОДНОГО кода дали corr +0.175 и −0.524. Здесь судится сам орган.

## ЧТО МЕРЯЕТСЯ

Относительная ошибка дальности `|z − истина| / истина` по НАПРАВЛЕНИЯМ, и она разложена по двум
базам одной операции, потому что складываются они по уверенности и спорить с ними надо порознь:

    ПАРА   — два глаза, один миг, база постоянна   ⇒ ошибка обязана РАСТИ с дальностью
    ХОД    — один глаз, два мига, база = проезд    ⇒ ошибка обязана ПАДАТЬ с проездом

⊙ Истина берётся у мира и ТОЛЬКО как судья: во вход субстрата она не идёт ни на одном шаге
(даровая глубина переворачивает вердикты — правило дома).
⚠ Дальние направления (`истина ≥ 0.95·Z_MAX`) исключены: там истина упирается в потолок канала
и мерилась бы граница, а не орган.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/scene_truth_probe.py
     ST_FRAMES (60) · ST_SEED (0)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from process.scene import Scene, Z_MAX, Z_MIN  # noqa: E402
from utils.determinism import pin  # noqa: E402

pin()
FRAMES = int(os.environ.get("ST_FRAMES", 60))
SEED = int(os.environ.get("ST_SEED", 0))


def _band(err, tru, lo, hi):
    m = (tru >= lo) & (tru < hi)
    return (float(np.median(err[m])) if m.sum() > 30 else float("nan"), int(m.sum()))


def main():
    """⚠⚠ СУДЬЯ ГОНЯЕТ ЖИВОЙ ТРАКТ, А НЕ СВОЮ КОПИЮ СЦЕНЫ. Первая редакция строила `Scene` рядом и
    кормила её собственной выборкой — то есть судила ПУТЬ, КОТОРОГО В ПРОДАКШЕНЕ НЕТ. Сцена в тракте
    принимает углы сетчатки и уже выбранные карты (`feed_sampled`), и мерить надо ровно её."""
    import inspect as _insp
    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld
    from process.carla_host import _DEPTH_SCALE as _SC
    rt = Runtime(auto_load=False)
    acc = set(_insp.signature(rt.feed_video_frame).parameters)
    w = MetaDriveWorld(lights=[], city=True, seed=SEED, traffic=0.4)
    st = th = 0.0
    E, T, P, A = [], [], [], []
    for i in range(FRAMES):
        w.step(0.06, steer=st, throttle=th)
        fr = w.render()
        crashed, cspeed, kinds = w.take_hits()
        thin = (i % 3 != 0)
        kw = dict(depth=None, semantic=w.semantic, nav=float(w.nav_hint()),
                  depth_law=w.depth_law(), crashed=crashed, crash_speed=cspeed,
                  crash_kinds=kinds, g_lat=float(w.g_lat), g_lon=float(w.g_lon),
                  offroad=bool(w.offroad), skip_recall=True, dt=0.06, thin=thin)
        if not thin:
            kw["frame_right"] = w.render_right()
        tr = rt.feed_video_frame(fr, **{k: v for k, v in kw.items() if k in acc})
        m = tr.get("motor") or {}
        st, th = float(m.get("steer", 0.0)), float(m.get("throttle", 0.0))
        vs = getattr(rt, "_video_stream", None)
        sc = getattr(vs, "_scene", None)
        if sc is None or sc.z is None or i < 8:
            continue
        law = dict(w.depth_law())
        law.setdefault("fov_deg", 60.0)
        import process.video as _V
        tru_frame = Z_MAX * (1.0 - np.clip(np.asarray(w.depth, float), 0.0, _SC) / _SC)
        tru = _V._sample_angles(tru_frame, law, sc.th_y, sc.th_x)
        ok = np.isfinite(sc.z) & np.isfinite(tru) & (tru < 0.95 * Z_MAX) & (tru > Z_MIN)
        if ok.sum() < 20:
            continue
        E.append(np.abs(sc.z[ok] - tru[ok]) / np.maximum(tru[ok], 1e-6))
        T.append(tru[ok])
        P.append(float(np.mean(sc.conf[ok])))
        # ⊙ ЧИТАЮТСЯ ВСЕ ВЕЛИЧИНЫ СЦЕНЫ, А НЕ ТОЛЬКО ДАЛЬНОСТЬ: публикация без читателя есть
        # обещание, которого никто не исполняет, и гейт провода считает её мёртвой по праву.
        A.append((float(getattr(sc, "_age", 0.0)),
                  float(np.mean(sc.edge)) if getattr(sc, "edge", None) is not None else np.nan,
                  float(np.nanmean(np.abs(sc.chroma))) if getattr(sc, "chroma", None) is not None
                  else np.nan,
                  float(np.isfinite(sc.tau).mean()) if getattr(sc, "tau", None) is not None
                  else np.nan))
    if not E:
        print("кадров не набралось — читать нечего")
        return
    err = np.concatenate(E)
    tru = np.concatenate(T)
    print(f"scene_truth · сид {SEED} · кадров {len(E)} · направлений {err.size}")
    print(f"\n  ОТНОСИТЕЛЬНАЯ ОШИБКА ДАЛЬНОСТИ: медиана {np.median(err) * 100:.1f}% · "
          f"уверенность органа {np.mean(P):.2f}")
    print("\n  ПО ДАЛЬНОСТИ — у пары ошибка обязана РАСТИ, у хода падать:")
    for lo, hi in ((Z_MIN, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 20.0), (20.0, 0.95 * Z_MAX)):
        v, n = _band(err, tru, lo, hi)
        print(f"    {lo:5.1f}…{hi:5.1f} высот: {'—' if v != v else f'{v * 100:5.1f}%'} "
              f"({n} направлений)")
    if A:
        _a = np.asarray(A, float)
        print(f"\n  ВЕЛИЧИНЫ СЦЕНЫ: возраст {np.nanmean(_a[:, 0]):.3f} · "
              f"грань {np.nanmean(_a[:, 1]):.4f} · |цвет| {np.nanmean(_a[:, 2]):.4f} · "
              f"tau конечна {np.nanmean(_a[:, 3]):.2f}")
    print("\n  ⊙ Судья ЗРЕНИЯ: секунды на прогон против десятков минут у эталона езды,")
    print("    и он судит ОРГАН, а не всю цепь до колёс.")


if __name__ == "__main__":
    main()
