"""landing_probe — КУДА САДИТСЯ САККАДА: В ТОЧКУ ВЕЩИ ИЛИ КУДА ПОПАЛО ВНУТРИ НЕЁ.

⭐ ЗАЧЕМ. Личность живёт на `env` ПРИ ВЗГЛЯДЕ, и мерено (08-27), что взгляд точно на вещь даёт
100%, а промах в 1.1° роняет до 20-40%. Значит всё узнавание висит на том, куда сел глаз. А выбирает
взгляд САККАДНЫЙ ЛАНДШАФТ — остаток стоячего поля, то есть «где мир не объяснён». Он ищет вещи
ВООБЩЕ и не знает, какая это вещь: он их НАХОДИТ, но не УЗНАЁТ.

⇒ отсюда развилка, от которой зависит вся форма этажа вещи, и она решается замером:

  ① посадка ВОСПРОИЗВОДИМА (одна и та же точка вещи при каждой встрече)
     ⇒ личность может на неё опереться, и не хватает КОЛЬЦА: узнанная вещь наводит следующий взгляд;
  ② посадка СЛУЧАЙНА ВНУТРИ вещи
     ⇒ опираться не на что, и личность ОБЯЗАНА быть инвариантна к точке посадки — а она не
       инвариантна (те самые 100% → 20-40%). Тогда дыра не в кольце, а в самом коде личности.

Три чтения, и у каждого честный соперник:

  ⓐ НАХОДИТ ЛИ ВЕЩИ ВООБЩЕ   доля фиксаций ВНУТРИ вещи против доли площади вещи в кадре
                             (соперник — случайная точка кадра: столько бы дала слепая посадка).
  ⓑ В ТОЧКУ ИЛИ КУДА ПОПАЛО  разброс посадки В ЕДИНИЦАХ ВЕЩИ против случайной точки ВНУТРИ вещи.
                             Соперник силён нарочно: он уже знает, где вещь.
  ⓒ ОДНА И ТА ЖЕ ЛИ ТОЧКА    расходится ли посадка У ОДНОЙ вещи через встречи меньше, чем у РАЗНЫХ.
                             Если нет — точка принадлежит не вещи, а случаю.

⚠ Мир предъявляется так, как он себя предъявляет: вещь занимает 4…12° поля и лежит на своей
фактуре, а не на пустом листе (иначе у ландшафта один максимум и скан вырождается).
⚠ Нулевая фиксация ВЫБРОШЕНА: это унаследованный взгляд, глаз смотрит оттуда, где стоял, выбора в
ней нет — мерено, она стои́т в центре кадра у всех вещей и всех поз.

Запуск: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/landing_probe.py
        LP_SEEDS=5 — сколько сидов фактуры
"""
from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
os.environ.setdefault("BADDLE_VISION_DEVICE", "cpu")

import numpy as np                                                        # noqa: E402,F811
from object_chunk_probe import FOCAL, FONT, H, POSES, THINGS, W, _nop, scene   # noqa: E402
from process.saccade import saccade                                        # noqa: E402

N_FIX = 6


def extent(ch: str, deg: float, cx: float, cy: float) -> tuple:
    """ГДЕ ВЕЩЬ НА САМОМ ДЕЛЕ — рамка глифа тем же шрифтом и якорем, каким её рисует стимул.
    Не «примерно по размеру»: у буквы рамка у́же кегля, и на этом легко купить себе процент."""
    f = ImageFont.truetype(FONT, int(round(FOCAL * np.tan(np.radians(deg)))))
    d = ImageDraw.Draw(Image.new("L", (W, H)))
    x0, y0, x1, y1 = d.textbbox((W * 0.5 + cx * W * 0.5, H * 0.5 + cy * H * 0.5), ch,
                                font=f, anchor="mm")
    return float(x0), float(y0), float(x1), float(y1)


def main() -> int:
    n_seeds = int(os.environ.get("LP_SEEDS", "5"))
    rng = np.random.default_rng(3)
    inside, area, off, rnd_off, per_thing = [], [], [], [], {}
    for sd in range(n_seeds):
        for ch in THINGS:
            for p, (deg, cx, cy) in enumerate(POSES):
                img = scene(ch, deg, cx, cy, seed=sd * 17 + 7 * p)
                x0, y0, x1, y1 = extent(ch, deg, cx, cy)
                mx, my = (x0 + x1) * 0.5, (y0 + y1) * 0.5
                hw, hh = max(1.0, (x1 - x0) * 0.5), max(1.0, (y1 - y0) * 0.5)
                area.append((x1 - x0) * (y1 - y0) / float(W * H))
                fx = saccade(np.asarray(img), _nop, n_fixations=N_FIX)
                for k, f in enumerate(fx):
                    if k == 0:
                        continue                     # унаследованный взгляд — выбора в нём нет
                    px, py = float(f["pos"][0]), float(f["pos"][1])
                    u, v = (px - mx) / hw, (py - my) / hh     # В ЕДИНИЦАХ ВЕЩИ: ±1 = её край
                    inside.append(int(abs(u) <= 1.0 and abs(v) <= 1.0))
                    if abs(u) <= 1.0 and abs(v) <= 1.0:
                        off.append((u, v))
                        per_thing.setdefault(ch, []).append((u, v))
                        # ⊙ СОПЕРНИК: случайная точка ВНУТРИ вещи — он уже знает, где она.
                        rnd_off.append((rng.uniform(-1, 1), rng.uniform(-1, 1)))

    inside = np.asarray(inside, dtype=float)
    off = np.asarray(off, dtype=float)
    rnd = np.asarray(rnd_off, dtype=float)
    print("=" * 78)
    print(f"ПОСАДКА САККАДЫ — {n_seeds} сидов × {len(THINGS)} вещей × {len(POSES)} поз, "
          f"{N_FIX - 1} выбранных фиксаций")
    print("-" * 78)
    print(f"ⓐ фиксаций ВНУТРИ вещи            {100 * inside.mean():.1f}%")
    print(f"   доля площади вещи в кадре      {100 * float(np.mean(area)):.1f}%   ⇐ слепая посадка")
    print(f"   ⇒ вещи находит: "
          f"{'ДА' if inside.mean() > 3 * np.mean(area) else '⊗ НЕТ'}"
          f"  (×{inside.mean() / max(float(np.mean(area)), 1e-9):.1f})")
    print()
    print(f"ⓑ разброс посадки В ЕДИНИЦАХ ВЕЩИ  σ = {off.std(0)[0]:.3f} · {off.std(0)[1]:.3f}"
          f"   медиана |смещения| {np.median(np.hypot(*off.T)):.3f}")
    print(f"   случайная точка ВНУТРИ вещи     σ = {rnd.std(0)[0]:.3f} · {rnd.std(0)[1]:.3f}"
          f"   медиана {np.median(np.hypot(*rnd.T)):.3f}   ⇐ соперник")
    _tight = float(np.hypot(*off.T).std()) < 0.7 * float(np.hypot(*rnd.T).std())
    print(f"   ⇒ садится В ТОЧКУ: {'ДА' if _tight else '⊗ НЕТ — куда попало внутри вещи'}")
    print()
    if len(per_thing) >= 3:
        within = [np.median(np.hypot(*(np.asarray(v) - np.median(np.asarray(v), 0)).T))
                  for v in per_thing.values() if len(v) >= 5]
        allv = np.concatenate([np.asarray(v) for v in per_thing.values()])
        across = float(np.median(np.hypot(*(allv - np.median(allv, 0)).T)))
        print(f"ⓒ разброс посадки У ОДНОЙ вещи    {float(np.median(within)):.3f}")
        print(f"   разброс по ВСЕМ вещам          {across:.3f}   ⇐ соперник")
        print(f"   ⇒ точка принадлежит ВЕЩИ: "
              f"{'ДА' if float(np.median(within)) < 0.8 * across else '⊗ НЕТ — случаю'}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
