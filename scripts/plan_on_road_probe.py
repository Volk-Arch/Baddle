"""ЧТО ЧИТАЕТ РУЛЬ — `escape_dir` при коротком плане и при длинном.

⊗⊗⊗⊗ ПОВОД. Правка «шаг спуска = такт пути» (08-06) дотянула план с 0.6 м до 77 м и покрасила
ездовой эталон: вне дороги 0.0% → 32.7%. Причину искали ТРЕМЯ зажимами и не нашли: смесь `intent`
(24.7%), боковой размах (59.2%, то есть ХУЖЕ), прицел руля по времени вместо счёта шагов (35.6% —
внутри разброса сидов). Ни один не объяснил.

⊙⊙⊙⊙ И ВСЕ ТРИ ИСКАЛИ НЕ ТУ ВЕЛИЧИНУ. Руль не живёт ни в клетках, ни в метрах, ни в длине плана:
он живёт в ОДНОМ числе — `escape_dir`, которое прибавляется к команде с весом 0.55. Значит
спрашивать надо про НЕГО, а не про план. Правило прямо записано в `principles.md` («назови
величину, которой живёт потребитель»), и три зажима подряд его нарушили.

⊗ Первая редакция этой пробы меряла «долю клеток плана вне дороги» и была СЛОМАНА: слой
`EyeField.road` есть `semantic == 1`, и он покрывает 86.3% кадра — это ЗЕМЛЯ, а не полотно.
Её «0.0% против 0.0%» — отрицательный результат на сломанном органе, то есть не результат.
⊙ Что из неё уцелело и записано: `road` пишется и НЕ ЧИТАЕТСЯ НИКЕМ · `mu` бинарна и сидит на полу
(1.000 на земле против 0.500 вне) · цель эйконала на 77% не земля (верхние две строки = небо и
фасады) · длинный план идёт почти прямо (0.21 высоты вбок на 18.76 вперёд).

## ПРЕ-РЕГИСТРАЦИЯ (объявлено ДО прогона)

  ① **САМОПРОВЕРКА ПРИБОРА.** На поле с постоянным φ спуск идёт прямо ⇒ `escape_dir` обязан быть
     нулём. Не будет — прибор мерит собственный артефакт, и ②-④ читать нельзя.
  ② **УРОВЕНЬ.** |escape_dir| при длинном плане против короткого. Руль прибавляет `0.55·esc`;
     если модуль вырос в разы, это ДРУГАЯ команда при той же формуле.
  ③ **МЕРЦАНИЕ — главное.** Разброс `escape_dir` между СОСЕДНИМИ тиками. Руль правит по нему
     каждый толстый тик; если длинный план дрожит, руль получает шум с весом 0.55, и никакая
     точка прицела этого не лечит. Величина названа в хэндоффе («разброс между тиками») и ни разу
     не была мерена.
  ④ **ЗНАК.** Доля тиков, где `escape_dir` меняет знак. Смена знака подряд есть рысканье по
     построению — и это то, что видно на эталоне как «уехала и вернулась».

⚠ Все числа снимаются на ОДНОМ и том же поле: короткий и длинный спуск отличаются ТОЛЬКО законом
шага (`_dt_s` зажимается, и шаг вырождается в строку сетки — ровно «как было»). Одна переменная.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/plan_on_road_probe.py
     PR_FRAMES — кадров (40) · PR_SEED — сид (0)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(os.environ.get("PR_FRAMES", 40))
SEED = int(os.environ.get("PR_SEED", 0))

from utils.determinism import pin  # noqa: E402

pin()
OK = []


def check(name, cond, detail=""):
    OK.append(bool(cond))
    print(f"   [{'PASS' if cond else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def stats(v):
    """(среднее |·| · разброс СОСЕДНИХ тиков · доля смен знака)"""
    a = np.asarray(v, dtype=float)
    a = a[np.isfinite(a)]
    if a.size < 3:
        return (float("nan"),) * 3
    d = np.abs(np.diff(a))
    sg = np.sign(a)
    flips = float((sg[1:] * sg[:-1] < 0).mean())
    return (float(np.abs(a).mean()), float(d.mean()), flips)


def main():
    import process.eye_field as EF
    from process.metadrive_world import MetaDriveWorld

    print(f"кадров {FRAMES} · сид {SEED}\n")
    world = MetaDriveWorld(lights=[], city=True, seed=SEED)
    e_long, e_short, e_flat = [], [], []
    road_share, goal_road, mu_on, mu_off = [], [], [], []
    z_long, z_short = [], []
    try:
        for _ in range(FRAMES):
            world.step(0.06, steer=0.0, throttle=0.4)
            world.render()
            f = EF.EyeField()
            f.build(world.depth, image=world.frame_hi, speed_frac=0.4,
                    semantic=world.semantic, law=world.depth_law(), dt_s=0.06)
            if f.phi is None:
                continue
            if f.road is not None:
                road_share.append(float(f.road.mean()))
                # ⊙ ЦЕЛЬ ЧИТАЕТСЯ У ОРГАНА, а не приближается первым из пяти правил. Стояло
                # `f.road[:2, :]` — стенд вместо величины: он не знал ни бокового выхода на
                # повороте, ни отсечки занятого, ни двух откатов. Цель опубликована 08-10.
                if f.goal is not None:
                    goal_road.append(float(f.road[f.goal].mean()) if f.goal.any() else 0.0)
                mu = getattr(f, "mu", None)
                if mu is not None and mu.shape == f.road.shape:
                    on, offm = mu[f.road], mu[~f.road]
                    if on.size and offm.size:
                        mu_on.append(float(np.median(on)))
                        mu_off.append(float(np.median(offm)))
            # ── величина, которой живёт РУЛЬ. Время прицела — то же, что в продакшене.
            e_long.append(f.escape_dir(from_time_s=0.29, aim_s=0.87))
            z_long.append(len(f.trajectory(max_steps=64)))
            dt_keep = f._dt_s
            f._dt_s = 1e-3                       # шаг вырождается в строку — «как было»
            e_short.append(f.escape_dir(from_time_s=0.29, aim_s=0.87))
            z_short.append(len(f.trajectory(max_steps=64)))
            f._dt_s = dt_keep
            # ── ① самопроверка: постоянное φ ⇒ спуск прям ⇒ ноль
            phi_keep = f.phi
            f.phi = np.zeros_like(phi_keep)
            e_flat.append(f.escape_dir(from_time_s=0.29, aim_s=0.87))
            f.phi = phi_keep
    finally:
        world.close()

    L, S, F = stats(e_long), stats(e_short), stats(e_flat)
    m = lambda v: float(np.mean(v)) if v else float("nan")   # noqa: E731
    print(f"{'план':>10} {'|escape_dir|':>14} {'разброс тик-к-тику':>20} {'смен знака':>12} {'шагов':>8}")
    print(f"{'ДЛИННЫЙ':>10} {L[0]:14.4f} {L[1]:20.4f} {L[2]:11.1%} {m(z_long):8.1f}   ← продакшен")
    print(f"{'короткий':>10} {S[0]:14.4f} {S[1]:20.4f} {S[2]:11.1%} {m(z_short):8.1f}   ← «как было»")
    print(f"{'ПЛОСКОЕ φ':>10} {F[0]:14.4f} {F[1]:20.4f} {F[2]:11.1%}        —   ← самопроверка")
    print()
    print(f"  контекст: доля «земли» в кадре {m(road_share):.1%} (⚠ это НЕ полотно) · "
          f"в цели {m(goal_road):.1%}")
    if mu_on:
        print(f"  цена: mu на земле {m(mu_on):.3f} · вне {m(mu_off):.3f} (пол MU_LOW={EF.MU_LOW})")
    print()

    check("① на плоском φ спуск прям ⇒ escape_dir ноль", F[0] < 1e-6, f"|esc| {F[0]:.2e}")
    check("② уровень: длинный план НЕ даёт рулю кратно больший вход",
          L[0] < 2.0 * S[0] + 1e-6, f"{L[0]:.4f} против {S[0]:.4f}")
    check("③ мерцание: длинный план не дрожит сильнее короткого",
          L[1] < 2.0 * S[1] + 1e-6, f"{L[1]:.4f} против {S[1]:.4f}")
    check("④ знак не скачет чаще, чем у короткого",
          L[2] < S[2] + 0.15, f"{L[2]:.1%} против {S[2]:.1%}")

    print(f"\n  {'PASS' if all(OK) else 'FAIL'} — {sum(OK)}/{len(OK)}")
    return 0 if all(OK) else 1


if __name__ == "__main__":
    sys.exit(main())
