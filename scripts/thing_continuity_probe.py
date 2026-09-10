"""thing_continuity_probe — ③⊕⑦: ТА ЖЕ ВЕЩЬ ЧЕРЕЗ КАДРЫ — ОДНА ЯМА; ЗАМЕНЁННАЯ НА ТОМ ЖЕ МЕСТЕ — НОВАЯ.

Объектный файл (`adapters/thing_field`: `step` · `at_well`): яма помнит направление, где её рыли, в
системе головы; ход мира везёт его тем же сдвигом, что стоячее поле читает из биения; след файла гаснет
остатком мира там, где мир удивил. Новый осмотр в живом файле роет ТУ ЖЕ яму — «та же вещь» по
непрерывности, а не по сходству (09-02: слияние по сходству — отрава).

Мир: вещь 6° на фактуре, весь кадр едет вбок на DX px за кадр (поворот головы), N кадров; потом на том
же месте другая буква. Осмотр — 3 фиксации, путь тракта (`feed_visual_field`).

⚠ ПРЕ-РЕГИСТРАЦИЯ (до прогона):
  ⓐ НЕПРЕРЫВНОСТЬ — за N кадров ям, чей файл стои́т НА вещи (в её полуразмере от истинного центра в
     последнем кадре) и жив, ровно ОДНА. Пере-осматривать вещь глаз не обязан: метка
     осмотра держит его на фактуре, пока не истает, — файл живёт без взгляда. Ям всего больше:
     фактуру скан тоже осматривает, и это не дефект, а мир.
  ⓑ ЗАМЕНА — буква сменилась на том же месте: след старого файла упал ниже половины (остаток стёр его),
     ям у места две.
  ⓒ РАЗРЫВ (соперник) — тот же ряд кадров, но фактура каждого кадра своя: сдвига нет, мир удивляет
     везде, файл гаснет — ям у места столько, сколько кадров.
  ⓓ УЗНАВАНИЕ — 10 вещей, каждая прожита N кадров; вид чужим шрифтом читается в свою яму чаще, чем
     когда каждая прожита один кадр (терпимость покупают виды, `identity_miss` ⓓ).
     Мерено 09-06 (протяжённость файла = размах найденного): 30% (1 кадр) · 30% (N = 16, 11 видов) ·
     60% (N = 40) · 40% (N = 64, одна яма, 29 видов). С протяжённостью = клетке запуска файл расщеплялся на 64-м.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/thing_continuity_probe.py
"""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
os.environ.setdefault("BADDLE_VISION_DEVICE", "cpu")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np                                                        # noqa: E402
from PIL import Image, ImageDraw, ImageFont                               # noqa: E402

from object_chunk_probe import FOCAL, H, W                                # noqa: E402

FONT_A = "C:/Windows/Fonts/arial.ttf"
FONT_B = "C:/Windows/Fonts/times.ttf"
THINGS = "АБВГДЕЖЗИК"
DEG, CX, CY = 6.0, -0.25, 0.0          # вещь 6° левее оси — уезжает вправо, остаётся в кадре
DX, N, N_FIX = 1, 16, 3                # px за кадр (0.11° — темп записи; при 0.34° перенос слепнет), кадров, фиксаций


def scene(ch: str, seed: int, font: str = FONT_A, scale: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = Image.fromarray((rng.random((H, W)) * 40.0 + 100.0).astype(np.uint8), "L")
    f = ImageFont.truetype(font, int(round(FOCAL * np.tan(np.radians(DEG)) * scale)))
    ImageDraw.Draw(img).text((W * 0.5 + CX * W * 0.5, H * 0.5 + CY * H * 0.5), ch, fill=20, font=f, anchor="mm")
    return np.repeat(np.asarray(img, dtype=np.uint8)[:, :, None], 3, axis=2)


def moved(base: np.ndarray, k: int) -> np.ndarray:
    """Кадр k: весь мир уехал вправо на k·DX px (поворот головы влево)."""
    return np.roll(base, k * DX, axis=1)


def thing_dir(k: int) -> tuple:
    x = CX * W * 0.5 + k * DX
    return float(np.arctan(x / FOCAL)), -float(np.arctan(CY * H * 0.5 / FOCAL))


def wells_at(rt, d) -> list:
    """Ямы, чей файл стои́т НА вещи — в её полуразмере от центра (файл стои́т на прибытии, а прибытие
    у вещи 6° садится на её часть, не в центр): (яма, след, видов)."""
    t = rt._things
    out = []
    r = np.radians(DEG * 0.5)
    for w in t.alive():
        if np.all(np.isfinite(t.where[w])) and np.hypot(t.where[w, 0] - d[0], t.where[w, 1] - d[1]) <= r:
            out.append((int(w), round(float(t.trace[w]), 2), int((t.well == w).sum())))
    return out


def live(rt, frames):
    for fr in frames:
        rt.feed_visual_field(fr, n_fixations=N_FIX)


def main():
    from api.runtime import Runtime
    print("=" * 84)
    print(f"③⊕⑦ ВЕЩЬ ЧЕРЕЗ КАДРЫ — вещь {DEG:.0f}° на фактуре, кадр едет на {DX} px/кадр, N = {N}, {N_FIX} фиксации")
    # ── ⓐ непрерывность ⊕ ⓑ замена ─────────────────────────────────────────────
    rt = Runtime()
    base = scene("А", seed=1)
    live(rt, [moved(base, k) for k in range(N)])
    at = wells_at(rt, thing_dir(N - 1))
    print(f"  ⓐ за {N} кадров ям у вещи: {len(at)} {at}   (всего ям {rt.n_things})")
    old = at[0][0] if at else None
    base2 = scene("Ж", seed=1)                                   # та же фактура, другая буква там же
    live(rt, [moved(base2, k) for k in range(N, N + 3)])
    at2 = wells_at(rt, thing_dir(N + 2))
    tr_old = float(rt._things.trace[old]) if old is not None else float("nan")
    print(f"  ⓑ буква сменилась: ям у места {len(at2)} {at2} · след старой ямы {tr_old:.2f}   (всего {rt.n_things})")
    # ── ⓒ разрыв — соперник ──────────────────────────────────────────────────────
    rt = Runtime()
    live(rt, [moved(scene("А", seed=100 + k), k) for k in range(N)])
    at3 = wells_at(rt, thing_dir(N - 1))
    print(f"  ⓒ фактура своя на каждом кадре: ям у вещи {len(at3)}   (всего {rt.n_things}; соперник — без переноса)")
    # ── ⓓ узнавание после N кадров против одного ─────────────────────────────────
    res = {}
    for n_live in (1, N):
        rt = Runtime()
        keys = {}
        for i, ch in enumerate(THINGS):
            b = scene(ch, seed=10 + i)
            live(rt, [moved(b, k) for k in range(n_live)])
            at_ = wells_at(rt, thing_dir(n_live - 1))
            keys[ch] = max(at_, key=lambda x: x[2])[0] if at_ else None
        hit = 0
        for i, ch in enumerate(THINGS):
            fb = scene(ch, seed=500 + i, font=FONT_B, scale=1.1)
            env = rt._visual_features(fb, gaze=(CX, -CY))["envelope"]
            w, _share, _ev, _hit = rt._things.read([env])
            hit += int(keys[ch] is not None and w == keys[ch])
        res[n_live] = hit / len(THINGS)
    print(f"  ⓓ узнавание чужим шрифтом в свою яму: прожито 1 кадр {res[1]:.0%} · {N} кадров {res[N]:.0%}   "
          f"(случайное {1 / len(THINGS):.0%})")
    print("=" * 84)


if __name__ == "__main__":
    main()
