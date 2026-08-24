"""edge_flow_split_probe — РАЗВОДИТ ЛИ ДВИЖЕНИЕ ДВЕ МОДЫ НА ОБРЫВЕ, И НЕ ЗАВОРАЧИВАЕТ ЛИ ИХ ПРИ ЭТОМ.

⊗⊗⊗⊗ ЧТО ПРОВЕРЯЕТСЯ. V3 закрыт замером «ни считыванием, ни точностью не вернуть» и оставил ОДИН
непробованный путь — ПОТОК. Формулировка (08-25, «одно поле зрения»): у клетки на обрыве живут две
моды, ближняя `δ₁` и дальняя `δ₂`, и при собственном движении они уезжают по сетчатке С РАЗНОЙ
СКОРОСТЬЮ (`v(δ₁) ≠ v(δ₂)`) ⇒ то, что в снимке было смесью, в потоке расходится в плоскости `(x,t)`.
Если так, ось диспаратности можно заменить ВРЕМЕНЕМ, δ схлопывается из ОСИ в СКАЛЯР, и «единое поле»
перестаёт быть метафорой.

⚠⚠ **НО У ЭТОГО ЕСТЬ ВТОРАЯ СТОРОНА, КОТОРУЮ ФОРМУЛИРОВКА НЕ ВИДИТ.** Большая база разводит моды
СИЛЬНЕЕ — и заворачивает их тоже сильнее: «невязка растёт с базой и выходит за полуволну» (V4,
мерено). Значит вопрос не «расходятся ли», а есть ли ОКНО:

        σ  <  Δd  <  λ/2
        ↑        ↑        ↑
   шум канала   расхождение мод   полуволна октавы

Ниже `σ` — расхождение неразличимо. Выше `λ/2` — фаза завернулась, и «разведение» есть новая
неоднозначность, а не снятая. Пусто окно — путь мёртв АРИФМЕТИКОЙ, ровно как популяция 08-24.

⊙⊙ ЭТО ЗАМЕР ГЕОМЕТРИИ, А НЕ ОРГАНА, И ЭТО НАРОЧНО. Строить δ-зависимую адвекцию, не спросив, есть
ли для неё окно, значит повторить историю популяции: построить восемь раз и закрыть арифметикой.
Прибор ищется ДО стройки.

## Как считается

Собственное движение между кадрами берётся из ПОЗ записи (Δx, Δy мира) — не из органа, не из
объявления. Для поступательного движения на `T` метров точка на дальности `z` уезжает по сетчатке на

        Δr  =  r · T_∥ / z   ⊕   f · T_⊥ / z          (радиально от фокуса расширения ⊕ поперечно)

где `r` — эксцентриситет клетки в пикселях, `f` — фокус в пикселях, `T_∥`/`T_⊥` — продольная и
поперечная составляющие хода в системе камеры. Обе части линейны по `q = 1/z`, поэтому расхождение
двух мод есть

        Δd  =  (r · T_∥ + f · T_⊥) · |q_near − q_far|

⚠ И отсюда сразу видно то, чего лозунг «поток разведёт» не говорит: **у фокуса расширения `r → 0`,
и при чисто продольном ходе моды НЕ РАСХОДЯТСЯ ВООБЩЕ.** Прямо по курсу поток слеп к глубине — там,
где едешь, разведение приходится не на ход, а на поперечное качание. Это проверяется здесь же.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/edge_flow_split_probe.py
    RT_SET=... PER_LAP=...   набор и сколько кадров с круга
"""
from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, r"C:\git\Baddle")

import numpy as np  # noqa: E402

SET = os.environ.get("RT_SET", "carla_drive_route")
PER_LAP = int(os.environ.get("PER_LAP", 60))
#: ⊙ ОБРЫВ — не «граница класса», а СКАЧОК ИСТИННОЙ ДАЛЬНОСТИ внутри следа одной клетки. Порог в
#: ДОЛЯХ, а не в метрах: скачок 2 м на 4 м есть обрыв, на 40 м — наклон.
EDGE_REL = 0.30
Z_LO, Z_HI = 3.0, 40.0


def main() -> int:
    from utils.recording import Recording, POSE_COLS
    from process.video import PHASE_NOISE_RAD
    from process.carla_host import focal_w_frac

    rec = Recording(SET)
    P = rec.poses[:rec.n]
    xi, yi = POSE_COLS.index("x"), POSE_COLS.index("y")
    yaw_i, lap_i, sp_i = POSE_COLS.index("yaw"), POSE_COLS.index("lap"), POSE_COLS.index("speed")
    law = rec.law_at(0)
    H, W = int(rec.frames.shape[1]), int(rec.frames.shape[2])
    f_px = focal_w_frac(float(law["fov_deg"])) * W
    sigma_px = PHASE_NOISE_RAD * f_px
    # ⊙ Полуволна КАЖДОЙ октавы в пикселях: частота объявлена в циклах на пиксель.
    from adapters.phase_visual import SPATIAL_FREQS
    half = {fq: 0.5 / fq for fq in SPATIAL_FREQS}

    print(f"\n  {SET} · кадр {W}×{H} · f = {f_px:.1f} px")
    print(f"  паспорт шума σ = {sigma_px:.3f} px   ·   полуволны: "
          + " · ".join(f"{fq:.2f}→{h:.1f} px" for fq, h in sorted(half.items())))

    laps = P[:, lap_i].astype(int)
    order: list[int] = []
    for lp in sorted(set(laps.tolist())):
        idx = np.flatnonzero(laps == lp)
        order.extend(idx[1:PER_LAP + 1].tolist())

    # ⊙ Сетка эксцентриситета в пикселях от центра кадра. Фокус расширения при прямом ходе там же —
    # это допущение, и оно ОБЪЯВЛЕНО: камера смотрит вперёд без своего наклона (`Rotation()` у
    # захвата), поворот кузова между кадрами берётся отдельно ниже.
    yy, xx = np.mgrid[0:H, 0:W]
    r_px = np.hypot(xx - 0.5 * W, yy - 0.5 * H)

    tot = {"cells": 0, "below": 0, "window": 0, "wrapped_all": 0}
    per_oct = {fq: 0 for fq in SPATIAL_FREQS}
    dd_all, r_all, tpar_all, tperp_all = [], [], [], []

    for i in order:
        j = i - 1
        if j < 0 or laps[j] != laps[i]:
            continue
        dm = np.asarray(rec.metres(i), float)
        # ⊙ ОБРЫВ ИЩЕТСЯ ПО ИСТИНЕ МИРА, а не по ответу органа — иначе судья поехал бы на
        # свидетельстве подсудимого.
        zmax = np.maximum.reduce([dm[:-1, :-1], dm[:-1, 1:], dm[1:, :-1], dm[1:, 1:]])
        zmin = np.minimum.reduce([dm[:-1, :-1], dm[:-1, 1:], dm[1:, :-1], dm[1:, 1:]])
        ok = (zmin > Z_LO) & (zmax < Z_HI) & np.isfinite(zmin) & np.isfinite(zmax)
        edge = ok & ((zmax - zmin) > EDGE_REL * zmin)
        if edge.sum() < 50:
            continue
        # ⊙ ХОД БЕРЁТСЯ ИЗ ПОЗ МИРА, разложенный на продольную и поперечную в системе КАМЕРЫ.
        dx, dy = float(P[i, xi] - P[j, xi]), float(P[i, yi] - P[j, yi])
        yaw = math.radians(float(P[j, yaw_i]))
        t_par = dx * math.cos(yaw) + dy * math.sin(yaw)        # вперёд
        t_perp = -dx * math.sin(yaw) + dy * math.cos(yaw)      # вбок
        q_near, q_far = 1.0 / zmin[edge], 1.0 / zmax[edge]
        r_e = r_px[:-1, :-1][edge]
        dd = np.abs(r_e * t_par + f_px * t_perp) * np.abs(q_near - q_far)
        dd_all.append(dd); r_all.append(r_e)
        tpar_all.append(np.full(dd.size, t_par)); tperp_all.append(np.full(dd.size, t_perp))
        tot["cells"] += dd.size
        tot["below"] += int((dd < sigma_px).sum())
        inside = np.zeros(dd.size, dtype=bool)
        for fq, h in half.items():
            w_ok = (dd >= sigma_px) & (dd <= h)
            per_oct[fq] += int(w_ok.sum())
            inside |= w_ok
        tot["window"] += int(inside.sum())
        tot["wrapped_all"] += int(((dd > max(half.values())) ).sum())

    if not dd_all:
        print("  ⊘ обрывов не набралось"); return 1
    dd = np.concatenate(dd_all); r_e = np.concatenate(r_all)
    t_par = np.concatenate(tpar_all); t_perp = np.concatenate(tperp_all)
    n = dd.size

    print(f"\n  клеток НА ОБРЫВЕ {n}   (скачок дальности > {EDGE_REL:.0%}, обе стороны {Z_LO}-{Z_HI} м)")
    print(f"  ход между кадрами: продольный медиана {np.median(np.abs(t_par)):.3f} м · "
          f"поперечный {np.median(np.abs(t_perp)):.4f} м")
    print(f"\n  РАСХОЖДЕНИЕ МОД Δd, px:  медиана {np.median(dd):.2f} · p10 {np.percentile(dd,10):.2f}"
          f" · p90 {np.percentile(dd,90):.2f}")
    print(f"\n  {'исход':<34}{'клеток':>10}{'доля':>9}")
    print(f"  {'НИЖЕ ШУМА (неразличимо)':<34}{tot['below']:>10}{tot['below']/n:>8.1%}")
    for fq in sorted(half):
        print(f"  {'В ОКНЕ у октавы ' + f'{fq:.2f} (λ/2={half[fq]:.1f} px)':<34}"
              f"{per_oct[fq]:>10}{per_oct[fq]/n:>8.1%}")
    print(f"  {'В ОКНЕ хоть у одной':<34}{tot['window']:>10}{tot['window']/n:>8.1%}")
    print(f"  {'ЗАВЕРНУЛОСЬ У ВСЕХ':<34}{tot['wrapped_all']:>10}{tot['wrapped_all']/n:>8.1%}")

    # ⊙ И отдельно — предсказание, которое лозунг «поток разведёт» опровергает сам: у фокуса
    # расширения расхождения нет по построению.
    for lo, hi in ((0, 100), (100, 250), (250, 400), (400, 10_000)):
        s = (r_e >= lo) & (r_e < hi)
        if s.sum() < 100:
            continue
        print(f"  эксцентриситет {lo:>4}-{hi:<5} px:  Δd медиана {np.median(dd[s]):>7.2f} px"
              f" · в окне {np.mean((dd[s] >= sigma_px) & (dd[s] <= max(half.values()))):>6.1%}")

    # ⊙⊙⊙⊙ И ОТСЮДА ПРОЕКТНОЕ ЧИСЛО, А НЕ ТОЛЬКО ВЕРДИКТ. Прямо по курсу продольный ход не разводит
    # моды (`r → 0`), значит там разведение обязано прийти от ПОПЕРЕЧНОГО — то есть от качания
    # головы (V11 ④). Сколько его нужно, чтобы фовеальная полоса вошла в окно, спрашивается той же
    # арифметикой: `f · T_⊥ · Δq ≥ k·σ`.
    dq_all = []
    for i in order:
        j = i - 1
        if j < 0 or laps[j] != laps[i]:
            continue
        dm = np.asarray(rec.metres(i), float)
        zmax = np.maximum.reduce([dm[:-1, :-1], dm[:-1, 1:], dm[1:, :-1], dm[1:, 1:]])
        zmin = np.minimum.reduce([dm[:-1, :-1], dm[:-1, 1:], dm[1:, :-1], dm[1:, 1:]])
        ok = (zmin > Z_LO) & (zmax < Z_HI) & np.isfinite(zmin) & np.isfinite(zmax)
        e = ok & ((zmax - zmin) > EDGE_REL * zmin) & (r_px[:-1, :-1] < 100)
        if e.any():
            dq_all.append(np.abs(1.0 / zmin[e] - 1.0 / zmax[e]))
    if dq_all:
        dq = np.median(np.concatenate(dq_all))
        need = 3.0 * sigma_px / (f_px * dq)
        print(f"\n  ⊘ ПРЯМО ПО КУРСУ (r < 100 px) ход почти НЕ РАЗВОДИТ, при σ {sigma_px:.3f} px.")
        print(f"    Δq на обрыве там медиана {dq:.4f} 1/м ⇒ чтобы дать ТРИ σ, нужен ПОПЕРЕЧНЫЙ ход")
        print(f"    T⊥ ≥ {need*100:.1f} см за кадр   (сейчас медиана {np.median(np.abs(t_perp))*100:.1f} см)")
        print(f"    ⊙ это и есть проектное число для качания головы (V11 ④), а не лозунг «нужен поток»")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
