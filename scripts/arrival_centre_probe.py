"""arrival_centre_probe — ③: 1.26° МЕЖДУ ОБЛИКАМИ — ЭТО ШРИФТЫ ИЛИ ПОСАДКА?

Две величины под одной подписью. «Точки прибытия двух обликов расходятся на 1.26°, центроид штрихов
зависит от шрифта» (09-03) — но центроид ЧЕРНИЛ той же буквы в Arial и Times ни разу не мерен, а
личность прощает ~0.5° (`identity_miss_probe` ⓐ: 75% чужим шрифтом при 0.45°). Если чернила обликов
расходятся много меньше прибытий — виновата посадка (её масштаб), а не облик; если столько же — у
вещи нет лучшего центра, чем её же центроид, и промах обязан прощаться КОДОМ.

⚠ ПРЕ-РЕГИСТРАЦИЯ. Тот же путь, что `whole_view_probe` (живой тракт, 3 фиксации, буква 4° на 20°
правее оси шрифтом A; шрифт B ⊕ 1.15 на −15°, +8°), но мерится ПРИБЫТИЕ против центроида чернил
карточки, а не против центра рамки. Печатается медиана по 33 буквам:
  ⓐ чернила обликов: |c_B − c_A| (относительно рамки) — жду ≤ 0.3°;
  ⓑ прибытие от чернил: |a − c| у A и у B — если посадка садится в центроид, ≈ 0.3° (полклетки);
  ⓒ расхождение прибытий между обликами |(a_B − r_B) − (a_A − r_A)| — то самое 1.26°.
  Если ⓐ ≪ ⓒ, разброс принадлежит посадке.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/arrival_centre_probe.py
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

from adapters.eye import Eye, focal_px                                    # noqa: E402
from eye_probe import ALPHA, CARD, FOV, FONT_A, FONT_B, card, key_height  # noqa: E402
from whole_view_probe import ECC_1, ECC_2, N_FIX, SCALE, rgb              # noqa: E402


def ink_centroid(img) -> tuple:
    """Центр тяжести ЧЕРНИЛ карточки, px: страница 235, чернила 25."""
    w = np.clip(235.0 - np.asarray(img, dtype=float), 0.0, None)
    ys, xs = np.mgrid[0:w.shape[0], 0:w.shape[1]]
    t = float(w.sum())
    return float((w * xs).sum() / t), float((w * ys).sum() / t)


def arrival(res) -> "tuple | None":
    fx = res.get("fixations") or []
    if not fx:
        return None
    acts = [(0.0, 0.0)] + [tuple(x["act"]) for x in fx]
    amps = [np.hypot(acts[k + 1][0] - acts[k][0], acts[k + 1][1] - acts[k][1]) for k in range(len(fx))]
    x, y = fx[int(np.argmax(amps))]["pos"]
    return float(x), float(y)


def main():
    from api.runtime import Runtime
    rt = Runtime()
    eye = Eye()
    h = key_height(eye)
    f = focal_px(FOV, CARD)
    deg = lambda px: float(np.degrees(np.arctan(px / f)))                  # noqa: E731
    rounds = {"A": (FONT_A, 1.0, ECC_1), "B": (FONT_B, SCALE, ECC_2)}
    got = {t: {} for t in rounds}
    for tag, (font, sc, ecc) in rounds.items():
        dx, dy = f * np.tan(np.radians(ecc[0])), -f * np.tan(np.radians(ecc[1]))
        for ch in ALPHA:
            im = card(ch, font, h, dx=dx, dy=dy, scale=sc)
            res = rt.feed_visual_field(rgb(im), n_fixations=N_FIX)
            a = arrival(res)
            c = ink_centroid(im)
            r = (CARD / 2 + dx, CARD / 2 + dy)
            got[tag][ch] = {"ink": (c[0] - r[0], c[1] - r[1]),
                            "arr": None if a is None else (a[0] - r[0], a[1] - r[1])}
    print("=" * 84)
    print(f"③ ПРИБЫТИЕ ПРОТИВ ЧЕРНИЛ — {len(ALPHA)} букв 4°, A на {ECC_1[0]:.0f}°, B ⊕ {SCALE} на "
          f"{ECC_2[0]:.0f}°,{ECC_2[1]:+.0f}°, {N_FIX} фиксации (путь тракта)")
    print("       буква   чернила A→B    прибытие−чернила A   прибытие−чернила B   прибытие A→B")
    ink_d, arr_a, arr_b, arr_d = [], [], [], []
    for ch in ALPHA:
        ga, gb = got["A"][ch], got["B"][ch]
        di = deg(np.hypot(gb["ink"][0] - ga["ink"][0], gb["ink"][1] - ga["ink"][1]))
        ink_d.append(di)
        row = f"       {ch}       {di:5.2f}°"
        if ga["arr"] is not None and gb["arr"] is not None:
            ea = deg(np.hypot(ga["arr"][0] - ga["ink"][0], ga["arr"][1] - ga["ink"][1]))
            eb = deg(np.hypot(gb["arr"][0] - gb["ink"][0], gb["arr"][1] - gb["ink"][1]))
            dd = deg(np.hypot(gb["arr"][0] - ga["arr"][0], gb["arr"][1] - ga["arr"][1]))
            arr_a.append(ea); arr_b.append(eb); arr_d.append(dd)
            row += f"            {ea:5.2f}°               {eb:5.2f}°           {dd:5.2f}°"
        print(row)
    for tag, (_font, _sc, ecc) in rounds.items():                     # знак промаха в системе ЗАПУСКА
        ux, uy = np.array([ecc[0], -ecc[1]]) / max(np.hypot(*ecc), 1e-9)   # ось запуска, px-верх = −y
        along, across = [], []
        for ch in ALPHA:
            g = got[tag][ch]
            if g["arr"] is None:
                continue
            ex, ey = g["arr"][0] - g["ink"][0], g["arr"][1] - g["ink"][1]
            along.append(deg(ex * ux + ey * uy)); across.append(deg(-ex * uy + ey * ux))
        print(f"  промах {tag} со знаком: ВДОЛЬ запуска {np.median(along):+.2f}° (+ = перелёт) · "
              f"ПОПЕРЁК {np.median(across):+.2f}°   [квартили вдоль {np.percentile(along, 25):+.2f} … "
              f"{np.percentile(along, 75):+.2f}]")
    print(f"  ⓐ чернила обликов расходятся (медиана):        {np.median(ink_d):.2f}°")
    print(f"  ⓑ прибытие от чернил: A {np.median(arr_a):.2f}° · B {np.median(arr_b):.2f}°   (полрост 2.0°)")
    print(f"  ⓒ прибытия обликов расходятся (медиана):       {np.median(arr_d):.2f}°   (09-03: 1.26°)")
    print("=" * 84)


if __name__ == "__main__":
    main()
