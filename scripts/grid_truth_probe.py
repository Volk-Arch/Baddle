"""grid_truth — ОБЕЩАЕТ ЛИ СЕТКА ДЕТАЛЬНОСТЬ, КОТОРОЙ ИСТОЧНИК НЕ ДАЁТ.

## ⊙⊙⊙⊙ ПОВОД (рамка Игоря 08-27)

«Почему не считать всё сразу на всей карте — потому что биологически сделано верно, и мы не раз
наталкивались, что невозможно посчитать физически всё верно на огромном детальном поле, физика не
позволяет». Неоднородная сетчатка есть ровно этот ответ: густо там, где есть чем мерить, редко там,
где нечем. Значит у поля есть закон, и он проверяем: **густота клетки обязана следовать разрешению
того источника, который эту клетку кормит.**

Сегодня закон нарушен по построению: шаг сетки берётся у САМОГО ОСТРОГО источника (`Psi.grid`:
`step = atan(1/act.sharp.focal)`), а протяжённости — у СОЮЗА конусов. За краем острого конуса
клетки остаются фовейно-мелкими, а отвечает там периферия, которая в 7.5 раза грубее.

## ⊙ ЧТО ЭТОТ ПРИБОР МЕРИТ, И В КАКОЙ ВЕЛИЧИНЕ ЖИВЁТ ЕГО ПОТРЕБИТЕЛЬ

Потребитель — всякий этаж, спрашивающий у Ψ карту. Ломает его клетка, ПРИТЯЗАЮЩАЯ на отсчёт,
которого у неё нет. Поэтому величина — не «сколько клеток», а **отношение шага клетки к шагу
пикселя того источника, что её накрывает**:

    шаг клетки  >  шаг пикселя   клетке есть что интегрировать — СВОЙ ОТСЧЁТ
    шаг клетки  <  шаг пикселя   ПУСТОЕ ОБЕЩАНИЕ: детальности нет и взяться ей неоткуда

⊗ И это не теория: у `footprint_edges` при мелкой сетке пиксель достаётся ПЕРВОЙ клетке пробега, а
остальные получают след нулевой ширины и отвечают `nan`. Пустое обещание выходит наружу ДЫРОЙ.

## ⊙ ПРЕ-РЕГИСТРАЦИЯ (написана ДО прогона)

  ⓪ САМОПРОВЕРКА. В фовее кормит острая камера, её пиксель 6.71', шаг сетки там ~10' ⇒ пустого
    обещания в фовее быть НЕ ДОЛЖНО. Прибор, нашедший его там, сломан, и остальным его числам
    верить нельзя. Печатается отдельной строкой, а не подразумевается.
  ① ЕСЛИ ГИПОТЕЗА ВЕРНА, пустое обещание РАСТЁТ наружу и живёт там, где кормит периферия; дыры идут
    КРЕСТОМ через фовею — фовейно-мелкая строка и фовейно-мелкий столбец, вытянутые за острый
    конус. Если оно ровное по эксцентриситету — гипотеза неверна, причина в другом.
  ② СОПЕРНИК, КОТОРЫЙ ВЫИГРЫВАТЬ НЕ ДОЛЖЕН — сетка, огрублённая до периферийного шага целиком. Она
    обнуляет пустое обещание и дыры даром, и ловится ТОЛЬКО парой: рядом печатается ОСТРОТА В ФОВЕЕ
    и СЧЁТ КЛЕТОК. Три числа тянут в разные стороны, и выиграть все три сразу нельзя.

## ⚠ ЧЕГО ЭТОТ ПРИБОР НЕ ВИДИТ

  · **верен ли сам вид** — только было ли клетке из чего его считать. Клетка со своим следом держит
    что угодно, и это судит `honesty`, а не этот прибор;
  · **дальность** — она рождается из ОСТРОЙ пары, и её судят `channel_truth` ⊕ `honesty`.
    ⚠⚠ Оба слепы к периферии ПО ПОСТРОЕНИЮ: судят `q`, а у 87.4% периферийных клеток `q` нет
    (мерено 08-27). Это и есть причина, по которой прибор понадобился;
  · **живой мир** — числа сняты на MetaDrive; записи широкого потока не содержат вовсе.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/grid_truth_probe.py
     WIDE=0 — снять периферию и увидеть тракт таким, каким его видят прочие судьи
     N=8    — сколько кадров прогнать до замера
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

N = int(os.environ.get("N", 8))
WIDE = os.environ.get("WIDE", "1") == "1"
ZONES = ((0, 5), (5, 15), (15, 30), (30, 45), (45, 60), (60, 90))
WHO = {1: "острая", 2: "периферия"}


def _feed():
    """Прогнать тракт ПРОДАКШЕННЫМ путём и вернуть Ψ. Не `evidence()` напрямую: судится ТРАКТ, а
    прибор, строящий свою копию органа, есть четвёртое лицо самообмана."""
    from utils.determinism import pin
    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    pin()
    rt = Runtime(auto_load=False)
    w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
    ok = set(inspect.signature(rt.feed_video_frame).parameters)
    st = th = 0.0
    for i in range(N):
        w.step(0.06, steer=st, throttle=th)
        fr = w.render()
        crash, cs, kinds = w.take_hits()
        kw = dict(semantic=w.semantic, nav=float(w.nav_hint()), depth_law=w.depth_law(),
                  crashed=crash, crash_speed=cs, crash_kinds=kinds, offroad=bool(w.offroad),
                  skip_recall=True, dt=0.06, frame_right=w.render_right())
        if WIDE and w.wide_deg > 0.0:
            kw["frame_wide"], _ = w.render_wide()
            kw["wide_law"] = w.wide_law()
        rt.feed_video_frame(fr, **{k: v for k, v in kw.items() if k in ok})
        st = th = 0.3 if i else 0.0
    return getattr(getattr(rt, "_video_stream", None), "_scene", None)


def _steps(th):
    """ШАГ СЕТКИ У КАЖДОГО УЗЛА — половина расстояния до соседей. Не разность вперёд: у краёв она
    врёт на целый шаг, а края здесь и есть предмет."""
    d = np.diff(np.asarray(th, float))
    return np.concatenate([d[:1], 0.5 * (d[1:] + d[:-1]), d[-1:]])


def main() -> int:
    from process.retina_ops import optic_frame
    from process.vision_core import VIEW_NONE, VIEW_SHARP, VIEW_WIDE

    print(__doc__.split("Run:")[0].rstrip())
    psi = _feed()
    if psi is None or psi.th_y is None:
        print("\n  [SKIP] Ψ не построилась")
        return 1
    act = psi.act
    ty, tx = np.asarray(psi.th_y, float), np.asarray(psi.th_x, float)
    sv = np.asarray(psi.src_view, np.uint8)
    rv = np.asarray(psi.res_view, float)
    ny, nx = len(ty), len(tx)

    srcs = [(VIEW_SHARP, act.sharp)] + ([(VIEW_WIDE, act.wide)] if act.wide is not None else [])
    print(f"\nΨ {ny}×{nx} = {ny * nx} клеток   охват "
          f"{math.degrees(tx.max() - tx.min()):.0f}°×{math.degrees(ty.max() - ty.min()):.0f}°"
          f"   поза глаза {math.degrees(act.pose[0]):+.1f}° {math.degrees(act.pose[1]):+.1f}°")
    for code, op in srcs:
        print(f"    {WHO[code]:10s} fov {op.fov_deg:5.1f}°  кадр {op.hw[1]}×{op.hw[0]}  "
              f"пиксель {math.degrees(math.atan(1.0 / op.focal)) * 60:6.2f}'")

    # ⊙ ШАГ КЛЕТКИ ДВУМЕРЕН, и берётся МЕНЬШИЙ из двух: след пуст, если выродилась ЛЮБАЯ из осей,
    #   а не обе. Сетка раздельна по осям — оттого фовейно-мелкая СТРОКА тянется через все столбцы.
    sy, sx = _steps(ty)[:, None], _steps(tx)[None, :]
    cell = np.minimum(np.broadcast_to(sy, (ny, nx)), np.broadcast_to(sx, (ny, nx)))

    # НАКРЫВАЕТ ЛИ ИСТОЧНИК ЭТОТ УГОЛ — центр клетки внутри кадра. Не «есть ли ответ»: ответа
    # может не быть ИМЕННО от пустого обещания, и путать причину со следствием нельзя.
    covers, pix = {}, {}
    for code, op in srcs:
        f, cx, cy = optic_frame(op.law, op.hw)
        iny = (f * np.tan(ty) + cy >= 0) & (f * np.tan(ty) + cy <= op.hw[0])
        inx = (f * np.tan(tx) + cx >= 0) & (f * np.tan(tx) + cx <= op.hw[1])
        covers[code] = iny[:, None] & inx[None, :]
        pix[code] = math.atan(1.0 / op.focal)
    # ЧЕЙ ЭТО УГОЛ: кормит самый ОСТРЫЙ из накрывающих — тот же закон, что у `_view_on_angles`
    # (`take = w > best`, `w = 1/step²`). Второе тело закона было бы своей копией органа.
    feeder = np.zeros((ny, nx), np.uint8)
    best = np.full((ny, nx), np.inf)
    for code, _ in srcs:
        take = covers[code] & (pix[code] < best)
        feeder = np.where(take, np.uint8(code), feeder)
        best = np.where(take, pix[code], best)
    fed = feeder != VIEW_NONE
    empty_promise = fed & (cell < best)          # ПУСТОЕ ОБЕЩАНИЕ
    hole = fed & (sv == VIEW_NONE)               # ДЫРА: есть кому кормить, а вида нет

    ecc = np.degrees(np.hypot(np.broadcast_to(ty[:, None] - act.pose[0], (ny, nx)),
                              np.broadcast_to(tx[None, :] - act.pose[1], (ny, nx))))
    print("\n  ЭКСЦЕНТРИСИТЕТ   клеток   шаг клетки   кормит                ПУСТОЕ ОБЕЩАНИЕ   ДЫРЫ")
    for lo, hi in ZONES:
        m = (ecc >= lo) & (ecc < hi) & fed
        if not m.any():
            continue
        mix = " ".join(f"{WHO[c]} {int((feeder[m] == c).sum()) * 100 // int(m.sum())}%"
                       for c in sorted({int(v) for v in feeder[m]}))
        print(f"    {lo:2d}-{hi:2d}°       {int(m.sum()):6d}   "
              f"{np.degrees(np.median(cell[m])) * 60:7.2f}'   {mix:26s}"
              f"{empty_promise[m].mean() * 100:6.1f}%     {hole[m].mean() * 100:6.1f}%")

    from process.retina_ops import fovea_deg
    fov_m = ecc <= fovea_deg()
    fin = fov_m & np.isfinite(rv)
    acuity = np.degrees(np.nanmedian(rv[fin])) * 60 if fin.any() else float("nan")
    print("\n  ⊙ ЧЕТЫРЕ ЧИСЛА, КОТОРЫЕ НЕЛЬЗЯ ВЫИГРАТЬ РАЗОМ")
    print(f"      ПУСТОЕ ОБЕЩАНИЕ  {empty_promise[fed].mean() * 100:6.1f}%  "
          f"({int(empty_promise.sum())} клеток)   ← огрубление сетки его гасит")
    print(f"      ДЫРЫ             {hole[fed].mean() * 100:6.1f}%  "
          f"({int(hole.sum())} клеток)   ← и их тоже")
    print(f"      ОСТРОТА В ФОВЕЕ  {acuity:6.2f}'                 ← а её огрубление ПОРТИТ")
    print(f"      СЧЁТ КЛЕТОК      {ny * nx:6d}                   ← измельчение портит его")

    print("\n  ⓪ САМОПРОВЕРКА — в фовее кормит острая, её пиксель мельче шага сетки:")
    f0 = fov_m & fed
    if not f0.any():
        print("      [СЛОМАН] в фовее нет ни одной клетки с кормильцем")
    else:
        bad = float(empty_promise[f0].mean())
        print(f"      {'[ОК]' if bad == 0.0 else '[СЛОМАН]'} пустое обещание в фовее "
              f"{bad * 100:.1f}%   (кормит острая у "
              f"{float((feeder[f0] == VIEW_SHARP).mean()) * 100:.0f}% клеток)")

    print("\n  ГЕЙТ")
    print(f"   [{'PASS' if not hole.any() else 'FAIL'}] ДЫРЫ = 0 — клетку, которую есть кому "
          f"кормить, кормят (сейчас {int(hole.sum())})")
    print(f"   [{'PASS' if not empty_promise.any() else 'FAIL'}] ПУСТОЕ ОБЕЩАНИЕ = 0 — густота "
          f"следует источнику (сейчас {int(empty_promise.sum())})")
    print("   ⊙ Прочие два числа судятся СРАВНЕНИЕМ с HEAD, а не баром: острота в фовее не хуже,")
    print("     счёт клеток не больше. Обнулить первые два огрублением значит проиграть эти.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
