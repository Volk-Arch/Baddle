"""cue_correlation_probe — КОРРЕЛИРОВАНЫ ЛИ ОШИБКИ ПАРЫ ГЛАЗ И ХОДА, и насколько от этого
переуверено сложение по точности.

⊗⊗⊗⊗ ЗАЧЕМ. Складывание долей точности `1/σ²` оптимально **только для НЕЗАВИСИМЫХ** оценок. А пара
глаз и ход читают ОДНИ И ТЕ ЖЕ пиксели, ОДНУ фактуру и ОДИН банк: аномалия текстуры в левом кадре
портит обе, артефакт фильтра общий. Если ошибки коррелированы с коэффициентом ρ, то сложение двух
равноточных оценок даёт дисперсию `σ²(1+ρ)/2`, а объявляет `σ²/2`:

        выигрыш ОБЪЯВЛЕННЫЙ  ×2 по точности
        выигрыш НАСТОЯЩИЙ    ×2/(1+ρ)        ⇒ при ρ = 1 выигрыша НЕТ ВОВСЕ

⚠ И это не локальная погрешность: σ есть ВАЛЮТА всего дома (сшивка свидетелей · бар `figure` · вес
поглощения), значит переуверенность искажает каждое взвешивание ниже по тракту.

## Как меряется, и почему именно так

⊙⊙ ОБЕ РУКИ — ОДИН И ТОТ ЖЕ ОЦЕНЩИК С РАЗНЫМ СЕМЕЙСТВОМ ПРЕОБРАЗОВАНИЙ. Это не удобство, а условие
честности: возьми для хода другой алгоритм — и померишь разницу ПРИБОРОВ, а не корреляцию ошибок.
Оценщик здесь — домашний примитив (`vision-primitive.ru.md` §2): перебрать семейство, вернуть
параметр наилучшего согласия, где согласие есть нормированная корреляция в окне.

    рука S (пара глаз)   семейство: сдвинуть ПРАВЫЙ кадр на `f·B·q`        база ПОПЕРЕЧНАЯ
    рука M (ход)         семейство: перенести ПРОШЛЫЙ кадр ходом при `q`   база ПРОДОЛЬНАЯ

⚠ Сетка кандидатов ОБЩАЯ у обеих, и после пика ставится параболическое уточнение — иначе руки
разделили бы КВАНТОВАНИЕ, и корреляция вышла бы завышенной по построению.
⊙ Пол вырезан геометрией (на нём отвечает плоскость, а не канал), сравнение — против ИСТИНЫ мира.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/cue_correlation_probe.py
"""
from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, r"C:\git\Baddle")

import numpy as np  # noqa: E402
from scipy.ndimage import map_coordinates, uniform_filter  # noqa: E402

SET = os.environ.get("RT_SET", "carla_drive_route")
PER_LAP = int(os.environ.get("PER_LAP", 12))
Z_LO, Z_HI = 3.0, 40.0
PATCH = 21
N_CAND = int(os.environ.get("N_CAND", 40))


def _agree(a: np.ndarray, b: np.ndarray, win: int = PATCH) -> np.ndarray:
    ma, mb = uniform_filter(a, win), uniform_filter(b, win)
    va = np.maximum(uniform_filter(a * a, win) - ma * ma, 0.0)
    vb = np.maximum(uniform_filter(b * b, win) - mb * mb, 0.0)
    return (uniform_filter(a * b, win) - ma * mb) / np.maximum(np.sqrt(va * vb), 1e-6)


def _peak(stack: np.ndarray, grid: np.ndarray):
    """Пик по сетке кандидатов ⊕ ПАРАБОЛИЧЕСКОЕ уточнение — чтобы руки не делили квантование."""
    k = np.argmax(stack, axis=0)
    n = stack.shape[0]
    ki = np.clip(k, 1, n - 2)
    y0 = np.take_along_axis(stack, (ki - 1)[None], 0)[0]
    y1 = np.take_along_axis(stack, ki[None], 0)[0]
    y2 = np.take_along_axis(stack, (ki + 1)[None], 0)[0]
    den = (y0 - 2 * y1 + y2)
    frac = np.where(np.abs(den) > 1e-9, 0.5 * (y0 - y2) / np.where(np.abs(den) > 1e-9, den, 1.0), 0.0)
    frac = np.clip(frac, -1.0, 1.0)
    step = grid[1] - grid[0]
    return grid[ki] + frac * step, y1


def main() -> int:
    from utils.recording import Recording, POSE_COLS
    from process.video import PHASE_NOISE_RAD
    from process.carla_host import focal_w_frac, CARLA_BASELINE_M

    rec = Recording(SET)
    P = rec.poses[:rec.n]
    xi, yi = POSE_COLS.index("x"), POSE_COLS.index("y")
    yaw_i, lap_i = POSE_COLS.index("yaw"), POSE_COLS.index("lap")
    law = rec.law_at(0)
    H, W = int(rec.frames.shape[1]), int(rec.frames.shape[2])
    f_px = focal_w_frac(float(law["fov_deg"])) * W
    B = float(law.get("baseline", CARLA_BASELINE_M))
    sigma = PHASE_NOISE_RAD * f_px
    cx, cy = 0.5 * W, 0.5 * H
    uu, vv = np.meshgrid(np.arange(W) - cx, np.arange(H) - cy)
    # ⊗⊗ СЕТКА ШИРЕ СУДИМОГО ДИАПАЗОНА, И ЭТО НЕ ЗАПАС, А ЗАЩИТА ОТ СОБСТВЕННОГО СМЕЩЕНИЯ.
    # Первая редакция брала сетку РОВНО по полосе истины (3-40 м), и полоса 25-40 м, где лежит 94%
    # клеток, оказывалась НА КРАЮ: пик у края смещается внутрь, обе руки делят сетку — и совпадение
    # их полосных смещений (+0.980) читалось бы как корреляция МИРА, будучи артефактом ПРИБОРА.
    G_LO = float(os.environ.get("G_Z_LO", 2.0))
    G_HI = float(os.environ.get("G_Z_HI", 120.0))
    q_grid = np.linspace(1.0 / G_HI, 1.0 / G_LO, N_CAND)

    laps = P[:, lap_i].astype(int)
    order: list[int] = []
    for lp in sorted(set(laps.tolist())):
        order.extend(np.flatnonzero(laps == lp)[1:PER_LAP + 1].tolist())

    eS, eM, zt, fr, held = [], [], [], [], 0
    for i in order:
        j = i - 1
        if j < 0 or laps[j] != laps[i]:
            continue
        L1 = np.asarray(rec.frames[i], float).mean(axis=2)
        R1 = np.asarray(rec.right(i), float).mean(axis=2) if rec.has_right else None
        L0 = np.asarray(rec.frames[j], float).mean(axis=2)
        if R1 is None:
            continue
        z1 = np.asarray(rec.metres(i), float)
        eh = float(rec.law_at(i)["eye_h"])
        th_y = np.arctan(vv / f_px)
        with np.errstate(divide="ignore", invalid="ignore"):
            z_floor = eh / np.maximum(np.tan(np.maximum(th_y, 1e-6)), 1e-6)
        ok = (np.isfinite(z1) & (z1 > Z_LO) & (z1 < Z_HI)
              & ~(np.isfinite(z_floor) & (np.abs(z1 - z_floor) < 0.15 * z_floor)))
        if ok.sum() < 5000:
            continue
        dx, dy = float(P[i, xi] - P[j, xi]), float(P[i, yi] - P[j, yi])
        yaw0 = math.radians(float(P[j, yaw_i]))
        yaw1 = math.radians(float(P[i, yaw_i]))
        Tz = dx * math.cos(yaw0) + dy * math.sin(yaw0)
        Tx = -dx * math.sin(yaw0) + dy * math.cos(yaw0)
        dpsi = math.atan2(math.sin(yaw1 - yaw0), math.cos(yaw1 - yaw0))
        c, s = math.cos(dpsi), math.sin(dpsi)

        stS = np.empty((N_CAND, H, W), np.float32)
        stM = np.empty((N_CAND, H, W), np.float32)
        for k, q in enumerate(q_grid):
            # рука S: правый кадр сдвинут на диспаритет, отвечающий q
            d = f_px * B * q
            stS[k] = _agree(map_coordinates(R1, np.stack([
                np.clip(vv + cy, 0, H - 1), np.clip(uu + cx + d, 0, W - 1)]), order=1,
                mode="nearest"), L1)
            # рука M: прошлый кадр перенесён ходом при том же q
            zc = 1.0 / max(q, 1e-6)
            X0 = c * (uu * zc / f_px) + s * zc + Tx
            Z0 = -s * (uu * zc / f_px) + c * zc + Tz
            Y0 = vv * zc / f_px
            u0 = f_px * X0 / max(abs(Z0), 1e-6) * np.sign(Z0) + cx if np.isscalar(Z0) else \
                f_px * X0 / np.maximum(Z0, 1e-6) + cx
            v0 = f_px * Y0 / np.maximum(Z0, 1e-6) + cy
            stM[k] = _agree(map_coordinates(L0, np.stack([
                np.clip(v0, 0, H - 1), np.clip(u0, 0, W - 1)]), order=1, mode="nearest"), L1)

        qS, aS = _peak(stS, q_grid)
        qM, aM = _peak(stM, q_grid)
        qT = 1.0 / z1
        m = ok & np.isfinite(qS) & np.isfinite(qM) & (aS > 0.2) & (aM > 0.2)
        if m.sum() < 2000:
            continue
        # ⊙ ошибка В ЕДИНИЦЕ КАНАЛА: диспаритет, а не метры
        _a = (f_px * B * (qS - qT))[m]
        _b = (f_px * B * (qM - qT))[m]
        eS.append(_a); eM.append(_b)
        zt.append(z1[m]); fr.append(np.full(_a.size, held))
        held += 1

    if not eS:
        print("  ⊘ кадров не набралось"); return 1
    a, b = np.concatenate(eS), np.concatenate(eM)
    zz, ff = np.concatenate(zt), np.concatenate(fr)
    rho = float(np.corrcoef(a, b)[0, 1])
    print(f"\n  {SET} · кадров {held} · клеток {a.size} · σ канала {sigma:.3f} px · сетка {N_CAND} кандидатов")
    print(f"\n  ошибка руки S (пара глаз)  медиана |e| {np.median(np.abs(a)):6.3f} px · СКО {a.std():6.3f}")
    print(f"  ошибка руки M (ход)        медиана |e| {np.median(np.abs(b)):6.3f} px · СКО {b.std():6.3f}")
    print(f"\n  ⭐ КОРРЕЛЯЦИЯ ОШИБОК  ρ = {rho:+.4f}")
    g_claim, g_real = 2.0, 2.0 / (1.0 + max(rho, -0.99))
    print(f"\n  выигрыш точности от сложения:  ОБЪЯВЛЕННЫЙ ×{g_claim:.2f}"
          f"   НАСТОЯЩИЙ ×{g_real:.2f}   ⇒ переуверенность ×{g_claim/g_real:.2f}")
    print(f"  (в σ это {math.sqrt(g_claim/g_real):.2f}× — объявленная σ меньше прожитой во столько раз)")
    # ⊗⊗ ПЕРВАЯ РЕДАКЦИЯ ПРОВЕРЯЛА ЗДЕСЬ «ρ после снятия смещения», и это был СОПЕРНИК, КОТОРЫЙ НЕ
    # МОЖЕТ ВЫИГРАТЬ: Пирсон инвариантен к сдвигу, значит число обязано было совпасть ВСЕГДА.
    # ⇒ опасная для сложения корреляция живёт не в поклеточном шуме, а в СИСТЕМАТИКЕ: если обе руки
    #   врут В ОДНУ СТОРОНУ и сдвиг ходит вместе (с дальностью, с кадром), сложение по `1/σ²`
    #   складывает две копии ОДНОГО смещения и объявляет их независимыми свидетелями.
    _same = "  — обе в ОДНУ сторону" if np.sign(np.median(a)) == np.sign(np.median(b)) else ""
    print(f"\n  ⚠ СМЕЩЕНИЕ (медиана СО ЗНАКОМ): S {np.median(a):+.3f} px"
          f" · M {np.median(b):+.3f} px{_same}")
    keep = (np.abs(a) < 3.0) & (np.abs(b) < 3.0)
    print(f"\n  ① В РАБОЧЕМ РЕЖИМЕ (обе |e| < 3 px, {keep.mean():.1%} клеток)  ρ = "
          f"{float(np.corrcoef(a[keep], b[keep])[0,1]):+.4f}")
    both_bad = (np.abs(a) >= 3.0) & (np.abs(b) >= 3.0)
    exp_bad = float(np.mean(np.abs(a) >= 3.0) * np.mean(np.abs(b) >= 3.0))
    print(f"     обе провалились разом {both_bad.mean():.2%} при независимых {exp_bad:.2%}"
          f"  ⇒ лифт ×{both_bad.mean()/max(exp_bad,1e-9):.2f}")
    print("\n  ② СИСТЕМАТИКА ПО ДАЛЬНОСТИ (средняя ошибка СО ЗНАКОМ, px)")
    mA, mB = [], []
    for lo, hi in ((3, 8), (8, 15), (15, 25), (25, 40)):
        sb = (zz >= lo) & (zz < hi)
        if sb.sum() < 500:
            continue
        mA.append(a[sb].mean()); mB.append(b[sb].mean())
        print(f"     {lo:2d}-{hi:2d} м   S {a[sb].mean():+7.3f}   M {b[sb].mean():+7.3f}   клеток {int(sb.sum())}")
    if len(mA) >= 3:
        print(f"     ⇒ ρ ПОЛОСНЫХ СМЕЩЕНИЙ {float(np.corrcoef(mA, mB)[0,1]):+.3f}   ← вот это опасно для 1/σ²")
    fa = np.array([a[ff == k].mean() for k in range(held) if (ff == k).sum() > 500])
    fb = np.array([b[ff == k].mean() for k in range(held) if (ff == k).sum() > 500])
    if fa.size >= 4:
        print(f"\n  ③ ρ ПОКАДРОВЫХ СМЕЩЕНИЙ ({fa.size} кадров)"
              f" {float(np.corrcoef(fa, fb)[0,1]):+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
