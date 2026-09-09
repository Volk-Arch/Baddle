"""standstill_probe — ЧТО ДЕЛАЕТ ГЛАЗ, КОГДА ТЕЛО СТОИ́Т (план 09-09, шаг 3: «микросаккады не дают полю затухнуть»).

Мир не едет — двигателя зрения (хода мира) нет. Кадр записи подаётся N тиков подряд с датчиковым
шумом (σ = 2 уровня, как в `inner_eye_probe` ⓒ); скан живого пути (`feed_visual_field`, 3 фиксации).
Отдельного акта микросаккады в тракте НЕТ — и это проверяется, а не строится: взгляд ДЕРЖИТСЯ
(`saccade.hold_gaze`) и досаживается сам (`_land`), фовея каждый тик видит заново, а стоячее поле
кормит только прямой взгляд — оно гаснет (Трокслер), и это честно: мир не менялся.

⚠ ПРЕ-РЕГИСТРАЦИЯ. Три чтения, у каждого соперник — то, чего мы боимся:
  ⓐ ПОЛЕ ГАСНЕТ, ФОВЕЯ ВИДИТ: неожиданность шага мира падает вдвое и больше, а виды продолжают
     копиться в яму вещи (число видов растёт с тиками). Соперник: поле не гаснет, либо виды не идут.
  ⓑ ГЛАЗ НЕ УХОДИТ В ТЕМНОТУ: энергия ФОВЕАЛЬНОЙ полосы в посадках последней трети не ниже той же
     полосы при случайных взглядах по тому же кадру (одна полоса — одна единица). Соперник: осмотрев
     яркое, скан уходит на пустое.
  ⓒ ГЛАЗ ХОДИТ, А НЕ СТОИ́Т КОЛОМ: между тиками взгляд смещается (медиана хода первой фиксации тика
     от последней прошлого) и возвращается в фовеальную полосу прежних посадок; число РАЗЛИЧНЫХ
     мест посадки (кластеры шириной фовеи) больше одного. Соперник: ход 0 (кол) или возвратов 0.
  ⚠ Ход между тиками, а не от оси кадра: первая фиксация тика идёт с удержанного взгляда, и мерить её
     от центра значило бы считать одну и ту же посадку саккадой каждый тик (мой ляп 09-09, снят).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/standstill_probe.py   SS_TICKS=40
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
os.environ.setdefault("BADDLE_VISION_DEVICE", "cpu")

import numpy as np                                                        # noqa: E402

from adapters.eye import default_eye, _BAND_EDGES                         # noqa: E402
from utils.recording import Recording                                     # noqa: E402

TICKS = int(os.environ.get("SS_TICKS", 40))
FRAME = 300


def main():
    from api.runtime import Runtime
    rec, rt = Recording("carla_full"), Runtime()
    rng = np.random.default_rng(3)
    base = np.asarray(rec.frame(FRAME), dtype=np.float32)
    kw = rec.feed_kwargs(FRAME)
    right = np.asarray(kw["frame_right"], dtype=np.uint8)
    eye = default_eye()
    fov = float(eye._ang[1][_BAND_EDGES[1]])          # фовеальная полоса, рад
    surprise, hops, e_land, views, acts = [], [], [], [], []
    e_rand = None
    last = None
    for t in range(TICKS):
        noisy = np.clip(base + rng.normal(0.0, 2.0, base.shape), 0, 255).astype(np.uint8)
        res = rt.feed_visual_field(noisy, n_fixations=3, frame_right=right, turn=(0.0, 0.0), pos=(0.0, 0.0, 0.0))
        surprise.append(float(res["world"]["surprise"]))
        fx = res["fixations"]
        fr = eye.frames(noisy, right, fov_deg=90.0)
        if e_rand is None:                                       # та же полоса при случайных взглядах
            e_rand = float(np.median([np.abs(eye.look(fr, gaze=(rng.uniform(-0.6, 0.6), rng.uniform(-0.3, 0.3))).z[:_BAND_EDGES[1]]).sum(2).mean()
                                      for _ in range(24)]))
        for k, f in enumerate(fx):
            a = tuple(f["act"])
            if k == 0 and last is not None:
                hops.append(float(np.hypot(a[0] - last[0], a[1] - last[1])))   # ход между тиками
            elif k > 0:
                hops.append(float(np.hypot(a[0] - acts[-1][0], a[1] - acts[-1][1])))
            s = eye.look(fr, gaze=a)
            e_land.append(float(np.abs(s.z[:_BAND_EDGES[1]]).sum(2).mean()))
            acts.append(a)
        last = acts[-1]
        tf = rt._things
        views.append(int(tf.n))
    third = max(1, len(acts) // 3)
    # различные места посадки — кластеры шириной фовеи
    spots = []
    for a in acts:
        if not any(np.hypot(a[0] - b[0], a[1] - b[1]) <= fov for b in spots):
            spots.append(a)
    returns = [int(any(np.hypot(a[0] - b[0], a[1] - b[1]) <= fov for b in acts[:i - 3]))
               for i, a in enumerate(acts) if i >= len(acts) - third and i > 3]
    e_last, hop_med = float(np.median(e_land[-third:])), float(np.median(hops)) if hops else 0.0
    print("=" * 88)
    print(f"ТЕЛО СТОИ́Т — кадр {FRAME} записи {TICKS} тиков подряд, шум датчика σ=2, скан 3 фиксации")
    print(f"  ⓐ неожиданность шага мира {surprise[0]:.3f} → {np.median(surprise[TICKS // 2:]):.3f} · "
          f"видов в ямах вещей {views[0]} → {views[-1]} (ям {rt._things.n_wells})")
    print(f"  ⓑ энергия фовеи в посадках последней трети {e_last:.4f} против случайных взглядов {e_rand:.4f}"
          f"   ⇒ {'НЕ УХОДИТ В ТЕМНОТУ' if e_last >= e_rand else '⊗ уходит в темноту'}")
    print(f"  ⓒ ход между фиксациями, медиана {np.degrees(hop_med):.2f}° · различных мест посадки {len(spots)} · "
          f"возвраты {100 * np.mean(returns) if returns else 0:.0f}%")
    ok_a = np.median(surprise[TICKS // 2:]) < 0.5 * surprise[0] and views[-1] > views[0]
    ok_c = hop_med > 0.0 and returns and np.mean(returns) > 0 and len(spots) > 1
    print(f"  ⇒ {'ПОЛЕ ГАСНЕТ, ФОВЕЯ ВИДИТ' if ok_a else '⊗ поле не гаснет или виды не идут'} · "
          f"{'ГЛАЗ ХОДИТ И ВОЗВРАЩАЕТСЯ' if ok_c else '⊗ глаз стои́т колом или не возвращается'}")
    print("=" * 88)


if __name__ == "__main__":
    main()
