"""gaze_truth — ХОДИТ ЛИ ВЗГЛЯД, И ТУДА ЛИ, ГДЕ СУБСТРАТ НЕ ЗНАЕТ.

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
    ПРИЦЕЛ     ранг незнания под фовеей против всего поля (0.5 = смотрит куда попало)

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
    from utils.determinism import pin
    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    pin()
    rt = Runtime(auto_load=False)
    w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
    ok = set(inspect.signature(rt.feed_video_frame).parameters)
    st = th = 0.0
    poses, heads, unknown_rank, psi = [], [], [], None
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
        # ⊗⊗⊗⊗ НЕЗНАНИЕ БЕРЁТСЯ ДО КОРМЛЕНИЯ, И ЭТО НЕ ПЕДАНТИЗМ. Взгляд выбирается ДО измерения
        # (`_select_gaze` стои́т раньше `_perceive_step`), значит орган решает по ПРОШЛОЙ Ψ. А
        # ранжировать по НЫНЕШНЕЙ — значит спрашивать «густо ли там, куда глаз только что сделал
        # густо»: фовея по построению даёт лучший `res_view`, и первая редакция этой пробы честно
        # напечатала ПРИЦЕЛ 0.000, то есть свою собственную тавтологию наизнанку.
        was = _snap(psi)
        rt.feed_video_frame(fr, **{k: v for k, v in kw.items() if k in ok})
        st = th = 0.3 if i else 0.0
        vs = getattr(rt, "_video_stream", None)
        psi = getattr(vs, "_scene", None)
        # ⊗⊗ ПОЗА БЕРЁТСЯ ТА, КОТОРОЙ ЖИВЁТ СЕТЧАТКА (`_pose()`), А НЕ `_gaze`. Зажим замера
        # действует именно на неё, и первая редакция пробы читала `_gaze` — а он у зажатого глаза
        # продолжает выбираться органом. Самопроверка это и напечатала: «ход 40.59°, обязано 0».
        g = None if vs is None else vs._pose()
        heads.append(float(getattr(w, "_eye_hpr", (0.0,))[0]))
        if g is None or psi is None or psi.th_y is None:
            continue
        poses.append((float(g[0]), float(g[1])))
        unknown_rank.append(_aim_rank(was, g))
        # ⊙ АКТ ГОЛОВЫ идёт тем же порядком, что в проде: ДО шага мира.
        _lk = getattr(vs, "_head_look", None)
        if _lk is not None:
            w.look(float(_lk), 0.0)
    return rt, w, psi, poses, heads, [r for r in unknown_rank if r == r]


def _unknowing(psi):
    """НЕЗНАНИЕ КЛЕТКИ — её собственная σ; «нет ответа» есть незнание полное.

    ⊗⊗⊗⊗ ПЕРВАЯ РЕДАКЦИЯ БРАЛА `res_view`, И ЭТО БЫЛА ТАВТОЛОГИЯ. Он говорит разрешение
    ИСТОЧНИКА, а не густоту сетки, и внутри острого конуса — там, где глаз только и ходит, —
    ПОСТОЯНЕН: мерено, ТРИ уникальных значения на всю Ψ (4.73′ пара · 6.71′ один · 50.11′
    периферия). Прицел выходил 0.000 у любого взгляда. σ различает: 25 358 уникальных, разброс
    внутри острого конуса ×4.0."""
    sg = np.asarray(psi.sigma, float)
    fin = np.isfinite(sg)
    if not fin.any():
        return np.zeros_like(sg)
    return np.where(fin, sg, float(np.nanmax(sg[fin])))


def _snap(psi):
    """Снимок незнания ПРОШЛОЙ Ψ — то, по чему орган и решает. Углы держатся вместе с величиной:
    сетка едет вслед за взглядом, и ранжировать по чужим углам нельзя."""
    if psi is None or psi.th_y is None or psi.sigma is None:
        return None
    return (np.asarray(psi.th_y, float).copy(), np.asarray(psi.th_x, float).copy(),
            _unknowing(psi))


def _aim_rank(was, gaze):
    """ПРИЦЕЛ — ранг незнания под фовеей среди всего поля, снятый ДО выбора. 0.5 = смотрит куда
    попало, 1 = точно в самое неизвестное. Ранг, а не значение: прогоны иначе не сравнить."""
    from process.retina_ops import fovea_deg
    if was is None:
        return float("nan")
    ty, tx, u = was
    ecc = np.hypot(ty[:, None] - gaze[0], tx[None, :] - gaze[1])
    m = ecc <= math.radians(fovea_deg())
    if not m.any() or not np.isfinite(u).any():
        return float("nan")
    return float((u < np.nanmedian(u[m])).mean())


def main() -> int:
    from process.retina_ops import fovea_deg

    print(__doc__.split("Run:")[0].rstrip())
    who = {"": "ОРГАН", "0": "ЗАЖАТ (соперник: стои́т)", "random": "СЛУЧАЙНЫЙ (соперник: вслепую)"}
    print(f"\n  режим взгляда: {who.get(MODE, MODE)}   кадров {N}")
    rt, w, psi, poses, heads, ranks = _run()
    if psi is None or not poses:
        print("\n  [SKIP] Ψ не построилась либо поза не публиковалась")
        return 1
    vs = rt._video_stream
    up, dn, lf, rt_ = (math.degrees(v) for v in vs._orbit(np.shape(w.render())[:2]))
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
    print(f"      ПРИЦЕЛ   {np.median(ranks):.3f}   (0.5 = смотрит куда попало, выше = в незнание)")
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
    print(f"   ⊙ ПРИЦЕЛ органа обязан бить СЛУЧАЙНОГО: обход даётся даром, прицел — нет.")
    print(f"   ⊙ ОБХОД органа обязан бить СТОЯЧЕГО, иначе фовея не ходит вовсе.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
