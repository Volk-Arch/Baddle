"""ОБХОДИТ ЛИ СКАН ВЕЩЬ ПО КОНТУРАМ — интроспекция Игоря, спрошенная у органа.

⚠ ПРЕ-РЕГИСТРАЦИЯ. Игорь 08-29: «объекты обходишь по КОНТУРАМ, смотришь поверхности — и становится
неинтересно». Это ПРЕДСКАЗАНИЕ, а не описание: ландшафт есть остаток стоячего поля, габор отвечает
на перепад, значит невыясненное копится на границах, а ровная поверхность объясняется с первого
взгляда. Если рамка верна, фиксации обязаны садиться на градиент КАРТИНКИ чаще случайного.

СОПЕРНИК ЧЕСТЕН: те же точки, взятые СЛУЧАЙНО в кадре (и отдельно — случайно ВНУТРИ вещи, чтобы
«попал в вещь» не покупало победу даром).

⚠⚠ И ВЕЩЬ ОБЯЗАНА ИМЕТЬ ПОВЕРХНОСТЬ. Первая редакция брала БУКВУ — а у глифа толщиной в штрих
внутренность И ЕСТЬ граница, то есть «случайно в вещи» попадает на контур почти всегда: соперник,
который не может проиграть. Здесь вещь ЗАЛИВНАЯ: большая ровная середина и тонкая кайма, и вопрос
про контур становится задаваемым.

БАР ЗАДОМ НАПЕРЁД: ДОЛЯ фиксаций, чья фовея накрыла границу, ВЫШЕ, чем у случайных точек вещи.
Если равна — контуров скан не предпочитает, и наблюдение нашим устройством не объясняется.
⚠ Судится ДОЛЯ, а не медиана градиента, и это не выбор удобного числа: у заливной вещи почти все
области ПЛОСКИЕ, медиана структурно равна нулю у всех троих и различить не может по построению.
Мера обязана уметь ответить — иначе это не мера.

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
from eye_probe import CARD, FOV                                           # noqa: E402
from process.saccade import saccade                                       # noqa: E402

N_FIX = 6


def blob(cx, cy, r, kind):
    """ЗАЛИВНАЯ ВЕЩЬ: ровная поверхность внутри, тонкая кайма по краю."""
    yy, xx = np.mgrid[0:CARD, 0:CARD]
    if kind == 0:
        m = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    elif kind == 1:
        m = (np.abs(xx - cx) <= r) & (np.abs(yy - cy) <= r)
    else:
        m = (np.abs(xx - cx) + np.abs(yy - cy)) <= r
    return np.where(m, 40.0, 235.0).astype(np.float32)


def main():
    eye = Eye()
    rng = np.random.default_rng(4)
    on_scan, on_rand, on_thing = [], [], []
    for i in range(16):
        img = blob(CARD // 2 + int(rng.integers(-60, 60)), CARD // 2 + int(rng.integers(-60, 60)),
                   int(rng.integers(70, 120)), i % 3)
        gy, gx = np.gradient(img.astype(float))
        grad = np.hypot(gx, gy)
        ink = img < 200                            # где вещь вообще есть
        fld = InnerEye(eye)
        fr = eye.frames(img, fov_deg=FOV)
        # ⊙ ПУТЬ ТРАКТА (09-03): поле кормит прямой взгляд раз на кадр, фиксация его читает и метит
        #   себя осмотренной; сам скан идёт по остатку поля без осмотренного.
        pre = eye.look(fr, gaze=(0.0, 0.0))
        fld.step(pre)

        def foveate(_a, g):
            from adapters.eye import gaze_px
            gz = gaze_px(g[0] * img.shape[1] * 0.5, g[1] * img.shape[0] * 0.5, img.shape)
            fld.percept(eye.look(fr, gaze=gz))
            fld.inspect(gz)
            return (None, 0.0, None)

        fx = saccade(img, foveate, n_fixations=N_FIX, sight=pre,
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
    print(f"16 ЗАЛИВНЫХ вещей (круг · квадрат · ромб), фиксаций в скане {N_FIX}\n")
    print(f"{'где взята точка':<34} {'градиент, медиана':>18} {'доля областей с границей':>25}")
    for tag, v in (("ФИКСАЦИИ СКАНА", s_), ("случайно В ВЕЩИ", t_), ("случайно в кадре", r_)):
        print(f"{tag:<34} {np.median(v):>18.2f} {np.mean(v > 1.0) * 100:>22.1f}%")
    print()
    a, b = float(np.mean(s_ > 1.0)), float(np.mean(t_ > 1.0))
    print(f"⇒ {'СКАН ИДЁТ ПО КОНТУРАМ' if a > b * 1.3 else '⊗ контуров скан не предпочитает'} — "
          f"фовея накрыла границу у {a * 100:.1f}% фиксаций против {b * 100:.1f}% у случайных точек "
          f"вещи (×{a / max(b, 1e-9):.1f}) и {np.mean(r_ > 1.0) * 100:.1f}% у случайных точек кадра")


if __name__ == "__main__":
    main()
