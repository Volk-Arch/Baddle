"""contour_carry_probe — ПЕРЕЖИВАЮТ ЛИ КОНТУРЫ САККАДУ, И НА КАКОМ ЭТАЖЕ.

⭐ ЗАМЕЧАНИЕ ИГОРЯ, ИЗ КОТОРОГО ВЫШЕЛ ПУНКТ ①: «при движении на большие расстояния фовея видит не
совсем уж новое — контуры я УЖЕ ВИЖУ ПЕРИФЕРИЕЙ, фовейное скорее ДОУТОЧНЯЕТ».

⊗⊗ В МОДАХ ЭТО НЕ ВОСПРОИЗВОДИТСЯ И НЕ МОЖЕТ, и это мерено: фовеальная клетка есть габор σ≈2 px,
периферийная σ≈100 px — РАЗНЫЕ ЧАСТОТНЫЕ ПОЛОСЫ, их произведение почти нулевое, и вычитание одного
из другого остатка не уменьшит НИ ПРИ КАКОМ весе (собирание без веса 4.23, с весом 1.001).
⇒ значит «контуры уже не сюрприз» есть утверждение о ВЕЩИ, и держать его обязан её этаж.

Три чтения, и второе есть сам вопрос:

  ⓐ ПОТОЛОК       фовеальный вид узнаёт свою вещь. Если нет — мерить нечего.
  ⓑ ЧЕРЕЗ САККАДУ ПЕРИФЕРИЙНЫЙ вид узнаёт ТУ ЖЕ вещь, чей бассейн вырыт ПОСАДКАМИ СКАНА.
                  Это и есть «контуры уже видны периферией»: если да, вещь переживает перевод
                  взгляда БЕЗ повторного осмотра.
                  ⊗⊗ ОТВЕТ ИЗМЕРЕН И ОН ОГРАНИЧЕН РАЗМЕРОМ САМОЙ ВЕЩИ: 43% в центр · **60% на 2°**
                  · 20% на 5° · 17% на 10° · 10% (случайное) на 20°, при вещи ростом 6°. То есть
                  контур переживает перевод взгляда, ПОКА взгляд ещё НА ВЕЩИ, и теряется, едва
                  сошёл с неё. «Большие расстояния» из замечания Игоря этим НЕ покрываются.
                  ⊙ И 2° БЬЁТ 0°: посадки скана разбросаны внутри вещи, значит типичный вопрос —
                  смещённый, а точный центр для такого бассейна атипичен. Случайность посадки есть
                  ВЫБОРКА, и здесь она видна прямо.
  ⓒ И НЕ СЮРПРИЗ  осевший бассейн ПРЕДСКАЗЫВАЕТ фовеальный вид лучше, чем предсказывает вид ЧУЖОЙ
                  вещи. Соперник честен: та же мера, другая вещь.

⚠ МИР ПРЕДЪЯВЛЯЕТСЯ ТАК, КАК ОН СЕБЯ ПРЕДЪЯВЛЯЕТ: вещь занимает 4…12° поля и лежит на своей
фактуре — стимул тот же, что у `object_chunk_probe`, и берётся оттуда, а не сочиняется второй раз.
⚠ ЭКСЦЕНТРИСИТЕТ ОБЪЯВЛЕН ЯВНО: периферийный взгляд ставится на заданный угол ОТ вещи, и таблица
идёт по углам — «на сколько далеко контур ещё узнаётся» есть величина, а не да/нет.

Запуск: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/contour_carry_probe.py
        CCP_SEEDS=5 — сколько сидов фактуры
"""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np                                                        # noqa: E402

from adapters.eye import default_eye                                      # noqa: E402
from core.belief_core import BeliefCore                                   # noqa: E402
from object_chunk_probe import FOCAL, H, POSES, THINGS, W, _nop, scene    # noqa: E402
from process.saccade import saccade                                       # noqa: E402

N_SEEDS = int(os.environ.get("CCP_SEEDS", "5"))
ECC_DEG = (0.0, 2.0, 5.0, 10.0, 20.0)


def main():
    eye = default_eye()
    print("=" * 86)
    print(f"ПЕРЕЖИВАЮТ ЛИ КОНТУРЫ САККАДУ — {len(THINGS)} вещей, {N_SEEDS} сидов фактуры, "
          f"бассейн вырыт ПОСАДКАМИ СКАНА, как в тракте")
    print(f"{'взгляд от вещи':>16}{'узнано':>10}{'случайное':>12}"
          f"{'предсказание СВОЕЙ':>21}{'ЧУЖОЙ':>10}")
    for ecc in ECC_DEG:
        hit = tot = 0
        own, other = [], []
        for sd in range(N_SEEDS):
            bc = BeliefCore(n_units=256, seed=11 + sd)
            names, codes = {}, {}
            # ⊙⊙ БАССЕЙН РОЕТСЯ ТАК, КАК ЕГО РОЕТ ТРАКТ — ПОСАДКАМИ СКАНА, а не идеально фовеально.
            #    Первая редакция сажала взгляд ТОЧНО в центр вещи и получала случайное уже на 2°;
            #    но вещь занимает 4…12°, посадки скана разбросаны внутри неё (0.600·0.707 в единицах
            #    вещи), и бассейн, вырытый одной точкой, до другой точки той же вещи не достаёт по
            #    построению. Судился мой стенд, а не орган.
            for ch in THINGS:
                for p in range(3):
                    deg, cx, cy = POSES[p]
                    img = scene(ch, deg, cx, cy, seed=sd * 17 + 7 * p)
                    fr = eye.frames(np.asarray(img))
                    for f_ in saccade(np.asarray(img), _nop, n_fixations=6, frames_obj=fr)[1:]:
                        s = eye.look(fr, gaze=tuple(f_["act"]))
                        q = bc._project(np.concatenate([s.env, s.colour]))
                        k = f"{ch}@{p}@{sd}@{len(names)}"
                        bc.plant_node(k, q, weight=1.0)
                        names[k] = ch
                        codes.setdefault(ch, []).append(q)
            # ⊙ ВОПРОС — ЧЕТВЁРТАЯ ПОЗА, ВЗГЛЯД СМЕЩЁН ОТ ВЕЩИ НА `ecc`
            for ch in THINGS:
                deg, cx, cy = POSES[3]
                img = scene(ch, deg, cx, cy, seed=sd * 17 + 21 + 1000)
                g = (np.arctan(cx * W * 0.5 / FOCAL) + np.radians(ecc),
                     -np.arctan(cy * H * 0.5 / FOCAL))
                s = eye.look(np.asarray(img), gaze=g)
                q = bc._project(np.concatenate([s.env, s.colour]))
                got, _o = bc.recognize(q)
                hit += int(names.get(got) == ch)
                tot += 1
                # ⓒ насколько бассейн ПРЕДСКАЗЫВАЕТ этот вид — свой против чужого
                settled = q % (2 * np.pi)                      # ⊗ 09-16: спуска нет — читается сам вид
                own.append(max(float(np.cos(settled - c).mean()) for c in codes[ch]))
                _alien = [c for k2 in THINGS if k2 != ch for c in codes[k2]]
                other.append(max(float(np.cos(settled - c).mean()) for c in _alien))
        print(f"{ecc:>14.0f}°{hit / max(1, tot):>10.0%}{1.0 / len(THINGS):>12.0%}"
              f"{np.mean(own):>21.4f}{np.mean(other):>10.4f}")
    print("-" * 86)
    print("⇒ ⓑ есть ответ на ①: до какого угла периферийный взгляд ещё находит свой бассейн.")
    print("=" * 86)


if __name__ == "__main__":
    main()
