"""figure_ground_probe — КАРТИНКА ИГОРЯ КАК ЗАЛОЖЕННЫЙ ОТВЕТ.

Сцена строится ровно так, как он её нарисовал: монотонный градиент пола ⊕ два прямоугольника
ПОСТОЯННОЙ глубины. У каждого близость равна близости ПОЛА В СТРОКЕ ЕГО КАСАНИЯ — то есть внизу
он сливается с фоном по построению, а вверх расходится тем сильнее, чем выше стои́т.

## ПРЕ-РЕГИСТРАЦИЯ (написана ДО прогона)

  ⓪ ПОЛ обязан дать `фигура ≈ 0` — иначе величина считает полом что угодно, и ① не читается.
  ① ОБА ПРЯМОУГОЛЬНИКА обязаны дать `фигура ≈ 1` в своей верхней части.
  ② **ВЫСОКИЙ ОБЯЗАН БЫТЬ РАЗЛИЧИМ ЛУЧШЕ НИЗКОГО** — это и есть утверждение картинки, и оно
    проверяется не на глаз: доля клеток тела, попавших в область, у высокого больше.
  ③ У САМОГО СЛЕДА обязана быть слепота: строки у касания глубиной не берутся НИКОГДА (там разность
    ноль по построению). Если берутся — прибор мерит не то.
  ④ ДАЛЬ обязана дать `NaN`: там ход пола не поднимается над шумом канала, и честный ответ —
    «не знаю», а не «объект». Это ровно то место, где `vert` лгал.
  ⑤ ВИД ДОСТРАИВАЕТ НИЗ: после `extend_by_look` доля покрытого тела обязана ВЫРАСТИ у обоих, и
    сильнее — у низкого, которому глубина отдала меньше.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/figure_ground_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from process.affordance_field import Z_MAX  # noqa: E402
from process.carla_host import _DEPTH_SCALE as SC  # noqa: E402
from process.figure_ground import extend_by_look, figure, regions  # noqa: E402

H, W = 144, 256
HF, FOV = 0.5, 90.0
F_PX = 0.5 * W / np.tan(np.radians(FOV) * 0.5)
NOISE = 0.05                       # шум канала в единицах близости
#: (имя, строка КАСАНИЯ, столбцы, строка ВЕРХА) — низкий широкий и высокий узкий, как на картинке
BOXES = (("низкий",  126, slice(26, 80),   96),
         ("высокий",  92, slice(184, 206), 50))


def scene():
    dy = np.arange(H, dtype=float) - HF * H
    z_fl = np.where(dy > 1e-6, F_PX / np.maximum(dy, 1e-6), np.inf)
    fl = SC * (1.0 - np.clip(z_fl, 0.0, Z_MAX) / Z_MAX)          # близость ПОЛА в каждой строке
    near = np.repeat(fl[:, None], W, axis=1)
    look = np.zeros((H, W, 2))                                    # оппонентный вид: пол один, вещи свои
    truth = np.zeros((H, W), np.int32)
    for i, (_nm, r_base, cols, r_top) in enumerate(BOXES, 1):
        near[r_top:r_base + 1, cols] = fl[r_base]                 # ⊙ ВСЯ вещь на дальности своего следа
        look[r_top:r_base + 1, cols] = (0.6, -0.4) if i == 1 else (-0.5, 0.5)
        truth[r_top:r_base + 1, cols] = i
    return near, look, truth


def main():
    near, look, truth = scene()
    fig = figure(near, near[:, 0], NOISE)
    lab, n = regions(fig, near)
    lab2 = extend_by_look(lab, look)

    print("=" * 92)
    print("ФИГУРА И ФОН — КАРТИНКА ИГОРЯ КАК ЗАЛОЖЕННЫЙ ОТВЕТ")
    print(f"кадр {H}×{W} · шум канала {NOISE} · найдено областей {n}\n")

    floor = (truth == 0) & np.isfinite(fig)
    f_med = float(np.median(fig[floor]))
    print(f"⓪ ПОЛ: фигура {f_med:+.3f}   ⇒ {'ЧИСТО' if abs(f_med) < 0.2 else '⚠⚠ ПОЛ ЧИТАЕТСЯ ФИГУРОЙ'}")

    print(f"\n{'вещь':>10}{'фигура медиана':>17}{'взято ГЛУБИНОЙ':>17}{'после ВИДА':>13}"
          f"{'слепо у следа':>16}")
    got = {}
    for i, (nm, r_base, cols, r_top) in enumerate(BOXES, 1):
        body = truth == i
        fm = float(np.nanmedian(fig[body])) if np.isfinite(fig[body]).any() else float("nan")
        d1 = float((lab[body] == i).mean() if (lab[body] == i).any() else
                   np.mean(lab[body] > 0))
        d2 = float(np.mean(lab2[body] > 0))
        base = body.copy(); base[:r_base - 4, :] = False           # четыре строки у самого следа
        blind = float(np.mean(~np.isfinite(fig[base]) | (fig[base] < 0.5)))
        got[nm] = (d1, d2)
        print(f"{nm:>10}{fm:>17.3f}{100 * d1:>16.1f}%{100 * d2:>12.1f}%{100 * blind:>15.1f}%")

    hi, lo = got["высокий"][0], got["низкий"][0]
    print(f"  ⇒ ② {'ВЫСОКИЙ РАЗЛИЧИМ ЛУЧШЕ' if hi > lo else '⚠ картинка НЕ подтвердилась'}"
          f" ({100 * hi:.1f}% против {100 * lo:.1f}%)")
    print(f"  ⇒ ⑤ вид достроил: низкий {100 * got['низкий'][0]:.1f} → {100 * got['низкий'][1]:.1f}% · "
          f"высокий {100 * got['высокий'][0]:.1f} → {100 * got['высокий'][1]:.1f}%")

    far = np.zeros((H, W), bool); far[:int(HF * H) + 8, :] = True
    print(f"\n④ ДАЛЬ (ход пола под шумом): `NaN` в {100 * np.mean(~np.isfinite(fig[far])):.1f}% клеток"
          f"   ⇒ {'ЧЕСТНОЕ НЕ ЗНАЮ' if np.mean(~np.isfinite(fig[far])) > 0.9 else '⚠⚠ ВЫДАЁТ ЧИСЛО'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
