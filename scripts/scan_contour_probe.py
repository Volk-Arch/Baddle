"""ОБХОДИТ ЛИ СКАН ВЕЩЬ ПО КОНТУРАМ — интроспекция Игоря, спрошенная у органа.

⚠ ПРЕ-РЕГИСТРАЦИЯ. Игорь 08-29: «объекты обходишь по КОНТУРАМ, смотришь поверхности — и становится
неинтересно». Это ПРЕДСКАЗАНИЕ, а не описание: ландшафт есть остаток стоячего поля, габор отвечает
на перепад, значит невыясненное копится на границах, а ровная поверхность объясняется с первого
взгляда. Если рамка верна, фиксации обязаны садиться на градиент КАРТИНКИ чаще случайного.

СОПЕРНИК ЧЕСТЕН: те же точки, взятые СЛУЧАЙНО в кадре (и отдельно — случайно ВНУТРИ вещи, чтобы
«попал в вещь» не покупало победу даром).

БАР ЗАДОМ НАПЕРЁД: градиент под фиксациями ВЫШЕ, чем под случайными точками вещи. Если равен —
контуров скан не предпочитает, и наблюдение нашим устройством не объясняется.

Запуск: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/scan_contour_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
os.environ.setdefault("BADDLE_VISION_DEVICE", "cpu")

import numpy as np                                                        # noqa: E402

from adapters.eye import Eye                                              # noqa: E402
from adapters.inner_eye import InnerEye                                   # noqa: E402
from eye_probe import ALPHA, FONT_A, FOV, card, key_height                # noqa: E402
from process.saccade import saccade                                       # noqa: E402

N_FIX = 6


def main():
    eye = Eye()
    h = key_height(eye) * 6                       # вещь КРУПНАЯ: одной фиксацией не осматривается
    rng = np.random.default_rng(4)
    on_scan, on_rand, on_thing = [], [], []
    for ch in ALPHA[:16]:
        img = card(ch, FONT_A, h)
        gy, gx = np.gradient(img.astype(float))
        grad = np.hypot(gx, gy)
        ink = img < 200                            # где вещь вообще есть
        fld = InnerEye(eye)
        fr = eye.frames(img, fov_deg=FOV)

        def foveate(_a, g):
            from adapters.eye import gaze_px
            s = eye.look(fr, gaze=gaze_px(g[0] * img.shape[1] * 0.5,
                                          g[1] * img.shape[0] * 0.5, img.shape))
            fld.step(s)
            return (None, 0.0, None)

        fx = saccade(img, foveate, n_fixations=N_FIX, sight=eye.look(fr, gaze=(0.0, 0.0)),
                     fov_deg=FOV, field=fld, frames_obj=fr)
        H, W = img.shape[:2]
        # ⚠ ГЛАЗ БЕРЁТ ОБЛАСТЬ, А НЕ ПИКСЕЛЬ. Первая редакция спрашивала градиент в ОДНОЙ точке, и
        #   медиана вышла 0.00 у всех: внутренность буквы плоская, и один пиксель об этом молчит.
        #   Радиус берётся у самого органа (`fovea_radius`), а не назначается.
        from process.saccade import fovea_radius
        _rad = int(round(fovea_radius(img.shape, None)))

        def around(y, x):
            y0, y1 = max(0, y - _rad), min(H, y + _rad + 1)
            x0, x1 = max(0, x - _rad), min(W, x + _rad + 1)
            return float(grad[y0:y1, x0:x1].mean())

        for f in fx:
            x, y = int(np.clip(f["pos"][0], 0, W - 1)), int(np.clip(f["pos"][1], 0, H - 1))
            on_scan.append(around(y, x))
        for _ in range(len(fx)):
            on_rand.append(around(int(rng.integers(0, H)), int(rng.integers(0, W))))
        ys, xs = np.nonzero(ink)
        if len(ys):
            k = rng.integers(0, len(ys), len(fx))
            on_thing.extend([around(int(ys[i]), int(xs[i])) for i in k])

    s_, r_, t_ = map(np.asarray, (on_scan, on_rand, on_thing))
    print(f"букв {16}, фиксаций в скане {N_FIX}, вещь ростом {h} px\n")
    print(f"{'где взята точка':<34} {'градиент, медиана':>18} {'доля областей с границей':>25}")
    for tag, v in (("ФИКСАЦИИ СКАНА", s_), ("случайно В ВЕЩИ", t_), ("случайно в кадре", r_)):
        print(f"{tag:<34} {np.median(v):>18.2f} {np.mean(v > 1.0) * 100:>22.1f}%")
    print()
    win = np.median(s_) > np.median(t_)
    print(f"⇒ {'СКАН ИДЁТ ПО КОНТУРАМ' if win else '⊗ контуров скан не предпочитает'} — "
          f"градиент под фиксациями {np.median(s_):.2f} против {np.median(t_):.2f} у случайных точек вещи")


if __name__ == "__main__":
    main()
