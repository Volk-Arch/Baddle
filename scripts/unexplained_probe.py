"""СУДЬЯ АБСОЛЮТНОЙ МЕРЫ НЕОБЪЯСНЁННОГО — сравнимы ли два мига между собой.

⚠ ПРЕ-РЕГИСТРАЦИЯ (роадмап ①). Ландшафт нормировался СВОИМ ЖЕ размахом, и величина «сколько мира
ещё не объяснено» терялась: пустая сцена и полная растягивались к одному размаху. Теперь остаток
безразмерен СОБСТВЕННОЙ ЭНЕРГИЕЙ ВИДА — доля увиденного, которая ещё не объяснена.

ВОПРОС ОДИН: отвечает ли эта величина на «богата ли сцена» и «много ли осталось».
  ⓐ ПРОСТАЯ сцена (одна заливная вещь на пустой странице) — мера обязана ПАДАТЬ по ходу скана
  ⓑ БОГАТАЯ сцена (ездовой кадр записи) — обязана ДЕРЖАТЬСЯ выше
  ⓒ и на первой фиксации простая обязана быть НИЖЕ богатой: там меньше что объяснять

БАР ЗАДОМ НАПЕРЁД: если мера сравнима, ⓐ падает СИЛЬНЕЕ ⓑ, и ⓒ выполняется. Если обе ведут себя
одинаково — величина по-прежнему несравнима, и нормировка не та.

Запуск: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/unexplained_probe.py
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
from process.saccade import saccade_field                                 # noqa: E402
from utils.recording import Recording                                     # noqa: E402

N_FIX = 6


def simple_card(rng):
    """ПРОСТАЯ сцена: одна заливная вещь на пустой странице."""
    yy, xx = np.mgrid[0:CARD, 0:CARD]
    cx, cy = CARD // 2 + int(rng.integers(-50, 50)), CARD // 2 + int(rng.integers(-50, 50))
    r = int(rng.integers(60, 110))
    return np.where((xx - cx) ** 2 + (yy - cy) ** 2 <= r * r, 40.0, 235.0).astype(np.float32)


def walk(eye, frames, n):
    """Скан по ландшафту-остатку; на каждом шаге — ДОЛЯ увиденного, ещё не объяснённая."""
    fld = InnerEye(eye)
    g = (0.0, 0.0)
    out = []
    for _ in range(n):
        s = eye.look(frames, gaze=g)
        prio = saccade_field(np.zeros((2, 2)), sight=s, field=fld)
        out.append(float(np.asarray(prio)[np.asarray(s.seen, bool)].mean()))
        fld.step(s, d_gaze=None if not fld.n else None)
        r, sp = np.unravel_index(int(np.argmax(np.where(np.asarray(s.seen, bool), prio, -np.inf))),
                                 prio.shape)
        g = (g[0] + float(s.ecc[r]) * np.cos(float(s.alpha[sp])),
             g[1] + float(s.ecc[r]) * np.sin(float(s.alpha[sp])))
    return out


def main():
    eye = Eye()
    rng = np.random.default_rng(7)
    rec = Recording("carla_full")
    simple, rich = [], []
    for k in range(8):
        simple.append(walk(eye, eye.frames(simple_card(rng), fov_deg=FOV), N_FIX))
        i = 200 + k * 120
        kw = rec.feed_kwargs(i)
        fr = eye.frames(np.asarray(rec.frame(i), np.uint8),
                        np.asarray(kw["frame_right"], np.uint8), fov_deg=float(kw["law"]["fov_deg"]))
        rich.append(walk(eye, fr, N_FIX))
    S, R = np.asarray(simple), np.asarray(rich)
    print(f"8 сцен каждого рода, фиксаций {N_FIX}\n")
    print(f"{'фиксация':>9} {'ПРОСТАЯ':>10} {'БОГАТАЯ':>10}")
    for k in range(N_FIX):
        print(f"{k + 1:>9d} {S[:, k].mean():>10.4f} {R[:, k].mean():>10.4f}")
    ds, dr = S[:, 0].mean() - S[:, -1].mean(), R[:, 0].mean() - R[:, -1].mean()
    print()
    print(f"ⓐ простая падает на {ds:+.4f}   ⓑ богатая на {dr:+.4f}   "
          f"{'ПРОСТАЯ ПАДАЕТ СИЛЬНЕЕ' if ds > dr else '⊗ падают одинаково'}")
    print(f"ⓒ на первой фиксации простая {S[:, 0].mean():.4f} против богатой {R[:, 0].mean():.4f}   "
          f"{'НИЖЕ, как и должно' if S[:, 0].mean() < R[:, 0].mean() else '⊗ не ниже'}")


if __name__ == "__main__":
    main()
