"""gaze_truth — ХОДИТ ЛИ ВЗГЛЯД И ОБХОДИТ ЛИ ОН ДОСЯГАЕМОЕ.

⊗⊗ ТРЕТЬЕ ЧИСЛО — ПРИЦЕЛ («туда ли, где субстрат не знает») — УШЛО С Ψ 08-27. Незнание клетки
бралось у `Psi.sigma`, а Ψ снесена; у честного глаза «незнания на карте» нет — есть моды при
взгляде. Вопрос вернётся, когда встанет поле проходимости, и мерить его будет ЕГО собственная
величина, а не воскрешённая чужая. Осталось то, что не зависело от Ψ ни одним числом: ХОД и ОБХОД.

## ⊙⊙⊙⊙ ПОВОД (рамка Игоря 08-28, он как эталон)

«При неподвижной голове я вижу с большой развёрткой, периферия и чётко где фовея; глазами не двигая
головой могу навести фовею примерно на ПОЛОВИНУ расстояния до конца периферии. Получается большой
прямоугольник, внутри него поменьше — до куда дотягиваются глаза, и сама фовея чёткая в небольшой
зоне. Периферию сдвигает ТОЛЬКО поворот головы. И в крайних положениях глаз я не вижу чётко, потому
что упираюсь в край области видимости левого глаза, а правый туда не дотягивается — получается ещё
и ТРЕТИЙ прямоугольник, куда дотягиваются ОБА.»

    ПЕРИФЕРИЯ      конус широкой камеры          двигает ТОЛЬКО голова
    ДОСЯГАЕМОСТЬ   конус острой пары без фовеи   двигает глаз, и новых пикселей это не приносит
    БИНОКУЛЯРНОЕ   куда достают ОБА              только там рождается ДАЛЬНОСТЬ

⊙ Фовея, связанная с движением глаза, есть АКТ субстрата: познавание неизвестного понемногу. Значит
у взгляда есть закон, и он проверяем.

## ⊙ ВЕЛИЧИНА, В КОТОРОЙ ЖИВЁТ ПОТРЕБИТЕЛЬ

Взгляд не приносит пикселей: острая пара снимает ВЕСЬ свой конус каждый кадр, куда бы глаз ни
смотрел. Он решает лишь, ГДЕ СЕТКА ГУСТА. Поэтому вопрос не «сколько увидел», а **тратится ли
острота там, где субстрат знает хуже всего** — и **обходит ли фовея досягаемое** вместо того, чтобы
стоять. Отсюда три числа:

    ХОД        размах позы за прогон, в градусах и в долях досягаемости
    ОБХОД      доля досягаемого, побывавшая под фовеей хоть раз

⊙ ГОЛОВА судится отдельно и ДРУГИМ: она ЕДИНСТВЕННАЯ приносит новые направления, поэтому её мера —
размах азимута, накрытого периферией за прогон.

## ⊙ ПРЕ-РЕГИСТРАЦИЯ (написана ДО прогона)

  ⓪ САМОПРОВЕРКА. У ЗАЖАТОГО глаза (`BADDLE_EYE_POSE=0`) ход обязан быть РОВНО НОЛЬ, обход — одной
    клеткой, прицел — около 0.5 (фовея стои́т на курсе и незнания не выбирает). Прибор, показавший
    иное на зажатом глазе, сломан, и остальным его числам верить нельзя.
  ① СОПЕРНИКИ, КОТОРЫЕ ВЫИГРЫВАТЬ НЕ ДОЛЖНЫ — `BADDLE_EYE_POSE=0` (стои́т) и `=random` (ходит, но
    вслепую). Случайный обязан бить стоячего по ОБХОДУ и НЕ бить орган по ПРИЦЕЛУ: обход даётся
    даром, прицел — нет. Орган, не побивший случайного по прицелу, бита не несёт.
  ② ЕСЛИ ЗАКОН ВЕРЕН, обход растёт со временем и выходит на плато, а прицел держится выше 0.5.
    Ход, упирающийся в предел досягаемости, — не победа: см. `roadmap` ①б.

## ⚠ ЧЕГО ЭТОТ ПРИБОР НЕ ВИДИТ

  · **верна ли сама дальность** — это `honesty` ⊕ `channel_truth`;
  · **добра ли густота сетки** — это `grid_truth`;
  · **живой мир** — числа сняты на MetaDrive; на ЗАПИСИ вопрос головы не задаётся по построению
    (камера в записи уже стои́т, повернуть её нечем).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/gaze_truth_probe.py
     N=60             сколько кадров прогнать
     BADDLE_EYE_POSE  не задана — ОРГАН · `0` — зажат · `random` — случайный соперник
"""
from __future__ import annotations

import inspect
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np

N = int(os.environ.get("N", 60))
MODE = os.environ.get("BADDLE_EYE_POSE", "")


def _run():
    """Прогнать ТРАКТ продакшенным путём. Собираются позы, повороты головы и карта побывавшего."""
    from adapters.eye import gaze_px
    from utils.determinism import pin
    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    pin()
    rt = Runtime(auto_load=False)
    w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
    ok = set(inspect.signature(rt.feed_video_frame).parameters)
    st = th = 0.0
    poses, heads = [], []
    for i in range(N):
        w.step(0.06, steer=st, throttle=th)
        fr = w.render()
        crash, cs, kinds = w.take_hits()
        kw = dict(semantic=w.semantic, nav=float(w.nav_hint()), depth_law=w.depth_law(),
                  crashed=crash, crash_speed=cs, crash_kinds=kinds, offroad=bool(w.offroad),
                  skip_recall=True, dt=0.06, frame_right=w.render_right())
        if w.wide_deg > 0.0:
            kw["frame_wide"], _ = w.render_wide()
            kw["wide_law"] = w.wide_law()
        rt.feed_video_frame(fr, **{k: v for k, v in kw.items() if k in ok})
        st = th = 0.3 if i else 0.0
        vs = getattr(rt, "_video_stream", None)
        # ⊙ ПОЗА ЕСТЬ ДОЛЯ КАДРА (с 08-27 углового крюка нет), и в угол она переводится ТЕМ ЖЕ
        #   телом закона, каким глаз ставит свои клетки. Зажим замера действует на неё же.
        g = None if vs is None else getattr(vs, "_gaze", None)
        heads.append(float(getattr(w, "_eye_hpr", (0.0,))[0]))
        if g is None:
            continue
        _h, _w = fr.shape[0], fr.shape[1]
        poses.append(gaze_px((float(g[0]) - 0.5) * _w, (0.5 - float(g[1])) * _h, (_h, _w),
                             float(w.depth_law()["fov_deg"]))[::-1])
        _lk = getattr(vs, "_head_look", None)   # ⊙ АКТ ГОЛОВЫ — тем же порядком, что в проде
        if _lk is not None:
            w.look(float(_lk), 0.0)
    return rt, w, poses, heads


def main() -> int:
    from adapters.eye import fovea_deg, gaze_px

    print(__doc__.split("Run:")[0].rstrip())
    who = {"": "ОРГАН", "0": "ЗАЖАТ (соперник: стои́т)", "random": "СЛУЧАЙНЫЙ (соперник: вслепую)"}
    print(f"\n  режим взгляда: {who.get(MODE, MODE)}   кадров {N}")
    rt, w, psi, poses, heads, ranks = _run()
    if psi is None or not poses:
        print("\n  [SKIP] Ψ не построилась либо поза не публиковалась")
        return 1
    # ⊙ ДОСЯГАЕМОСТЬ — ТА ЖЕ ОРБИТА, ЧТО У ОРГАНА, и она пиксельная: фовея целиком внутри
    #   источника. Прежде читалась `vs._orbit()` в углах ОТ ТОЧКИ СХОДА — второй ноль той же
    #   величины (мерено −5.30° по тангажу при фовее 1.44°), снят вместе с угловым крюком.
    from process.saccade import fovea_radius as _fov_r
    _fr0 = w.render()
    _h0, _w0 = _fr0.shape[0], _fr0.shape[1]
    _fovd = float(w.depth_law()["fov_deg"])
    _rad = max(6, int(_fov_r((_h0, _w0), w.depth_law())))
    lf = rt_ = math.degrees(gaze_px(0.5 * _w0 - _rad, 0.0, (_h0, _w0), _fovd)[0])
    up = dn = math.degrees(gaze_px(0.0, 0.5 * _h0 - _rad, (_h0, _w0), _fovd)[1])
    p = np.degrees(np.asarray(poses, float))
    hd = np.asarray(heads, float)

    print(f"\n  ТРИ ПРЯМОУГОЛЬНИКА (в углах тела, градусы)")
    print(f"      ПЕРИФЕРИЯ      ±{w.wide_deg / 2:.0f}° по курсу        двигает только голова")
    print(f"      ДОСЯГАЕМОСТЬ   влево {lf:.1f}° вправо {rt_:.1f}° вверх {up:.1f}° вниз {dn:.1f}°")
    print(f"      ФОВЕЯ          радиус {fovea_deg():.2f}°")

    span_x, span_y = float(np.ptp(p[:, 1])), float(np.ptp(p[:, 0]))
    reach_x, reach_y = max(lf + rt_, 1e-9), max(up + dn, 1e-9)
    # ОБХОД — сколько ячеек досягаемого (стороной в фовею) побывало под фовеей хоть раз.
    cell = max(2.0 * fovea_deg(), 1e-6)
    seen = {(int(round(a / cell)), int(round(b / cell))) for b, a in p}
    total = max(int(round(reach_x / cell)) * int(round(reach_y / cell)), 1)

    print(f"\n  ⊙ ТРИ ЧИСЛА")
    print(f"      ХОД      поворот {span_x:6.2f}°  ({span_x / reach_x * 100:4.1f}% досягаемости)"
          f"   наклон {span_y:5.2f}°  ({span_y / reach_y * 100:4.1f}%)")
    print(f"      ОБХОД    {len(seen):4d} мест из ~{total} возможных   = {len(seen) / total * 100:4.1f}%")
    print(f"\n      ГОЛОВА   размах азимута {float(np.ptp(hd)):.2f}°"
          f"   {'— СТОИ́Т' if float(np.ptp(hd)) < 1e-6 else ''}")

    print("\n  ⓪ САМОПРОВЕРКА")
    if MODE == "0":
        okz = span_x == 0.0 and span_y == 0.0 and len(seen) == 1
        print(f"      {'[ОК]' if okz else '[СЛОМАН]'} зажатый глаз: ход {span_x:.3f}°/{span_y:.3f}°,"
              f" мест {len(seen)} — обязано быть 0/0 и 1")
    else:
        print(f"      ⊘ проверяется прогоном с `BADDLE_EYE_POSE=0`: там ход обязан быть РОВНО ноль")

    print("\n  ГЕЙТ — сравнительный, и сравнивать надо с ТЕМ ЖЕ прогоном у соперников")
    print(f"   ⊗ ПРИЦЕЛ ушёл с Ψ: незнание бралось у `Psi.sigma`, а карты незнания у глаза нет.")
    print(f"   ⊙ ОБХОД органа обязан бить СТОЯЧЕГО, иначе фовея не ходит вовсе.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
