"""whole_view_probe — ③ ЦЕЛЫЙ ВИД В СЦЕНЕ: садится ли прибытие в центр вещи, и узнаёт ли тракт вещь
БЕЗ СЛОВА с нового вида.

⭐ Личность живёт в виде ИЗ ЦЕНТРА (97% против 21% у посадок по штрихам, `docs/eye.md` §6), а яму
роет ОДИН вид осмотра. Посадка есть оседание ландшафта в масштабе клетки (`saccade.settle_landing`):
саккада ИЗДАЛЕКА садится в центр тяжести вещи (грубая клетка видит её целиком), следующие, уже с
вещи, идут по штрихам. Значит вид из центра даёт ПРИБЫТИЕ — самая длинная саккада осмотра, считая
саккаду в нулевую фиксацию с прямого взгляда: с удержанием нулевая и есть выбранная посадка кадра.
⊗ Прежнее правило — ПОСЛЕДНЯЯ посадка, нулевая выброшена как унаследованный взгляд — на этом же
судье давало 4.35° от центра и 3% узнавания (случайное 3%): вид брался со штриха.

⚠ ПРЕ-РЕГИСТРАЦИЯ. Живой тракт (`feed_visual_field`, 3 фиксации, без учителя), буква 4° НЕ В ЦЕНТРЕ
(гейт предъявляет мир так, как мир себя предъявляет): раунд 1 кладёт 33 буквы шрифтом A на 20° правее
оси; раунд 2 спрашивает ту же букву шрифтом B ⊕ масштаб на 15° левее и 8° выше — узнавание читается
против ям раунда 1 (`see_thing` обёрнут: раунд 2 только читает — иначе вопросы одного облика садятся
в ямы друг друга, и это вопрос ⑦, а не ③).
  ⓐ ПОСАДКА прибытия от центра буквы (медиана, °) — обязана быть меньше полуроста буквы (2°);
  ⓑ УЗНАВАНИЕ без слова с нового вида (случайное 3%, из истинного центра 97%).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/whole_view_probe.py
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

N_FIX = 3
ECC_1 = (20.0, 0.0)            # ° — раунд 1: правее оси
ECC_2 = (-15.0, 8.0)           # ° — раунд 2: левее и выше
SCALE = 1.15                   # другой рост


def rgb(a) -> np.ndarray:
    return np.repeat(np.clip(np.asarray(a), 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)


def main():
    from api.runtime import Runtime
    rt = Runtime()
    eye = Eye()
    h = key_height(eye)
    f = focal_px(FOV, CARD)
    px = {1: (f * np.tan(np.radians(ECC_1[0])), -f * np.tan(np.radians(ECC_1[1]))),
          2: (f * np.tan(np.radians(ECC_2[0])), -f * np.tan(np.radians(ECC_2[1])))}
    st = {"name": None, "lay": True}
    _orig = rt.see_thing

    def see_thing(views, label=None, fray=1.0):
        """Раунд 1 роет ямы; раунд 2 ТОЛЬКО ЧИТАЕТ. Иначе каждый вопрос рыл бы свою яму, и следующий
        вопрос того же шрифта садился бы в неё, а не в яму своей буквы (мерено: 0 из 33 — вопросы одного
        облика ближе друг к другу, чем к своим образцам; это ⑦, полка памяти, а не ③)."""
        st["name"] = rt.recognise_thing(views)[0] if views else None
        if not st["lay"]:
            return {"key": None, "name": None, "names": [], "known": False, "n_things": len(rt._thing_src)}
        return _orig(views, label=label, fray=fray)
    rt.see_thing = see_thing

    def arrival(res, cx, cy):
        """Посадка прибытия — самой длинной саккады, считая саккаду в нулевую с прямого взгляда."""
        fx = res.get("fixations") or []
        if not fx:
            return float("nan")
        acts = [(0.0, 0.0)] + [tuple(x["act"]) for x in fx]
        amps = [np.hypot(acts[k + 1][0] - acts[k][0], acts[k + 1][1] - acts[k][1]) for k in range(len(fx))]
        x, y = fx[int(np.argmax(amps))]["pos"]
        return float(np.degrees(np.arctan(np.hypot(x - cx, y - cy) / f)))

    key_of, d1, d2, hit = {}, [], [], 0
    for ch in ALPHA:                                        # раунд 1 — кладём
        res = rt.feed_visual_field(rgb(card(ch, FONT_A, h, dx=px[1][0], dy=px[1][1])), n_fixations=N_FIX)
        key_of[ch] = getattr(rt, "_thing_last", None)
        d1.append(arrival(res, CARD / 2 + px[1][0], CARD / 2 + px[1][1]))
    st["lay"] = False
    for ch in ALPHA:                                        # раунд 2 — спрашиваем новым видом
        res = rt.feed_visual_field(rgb(card(ch, FONT_B, h, dx=px[2][0], dy=px[2][1], scale=SCALE)),
                                   n_fixations=N_FIX)
        d2.append(arrival(res, CARD / 2 + px[2][0], CARD / 2 + px[2][1]))
        hit += int(st["name"] is not None and st["name"] == key_of.get(ch))
    print("=" * 84)
    print(f"③ ЦЕЛЫЙ ВИД — {len(ALPHA)} букв 4° НЕ В ЦЕНТРЕ ({ECC_1[0]:.0f}° → {ECC_2[0]:.0f}°,{ECC_2[1]:+.0f}°), "
          f"{N_FIX} фиксации, без учителя, шрифт B ⊕ масштаб {SCALE}")
    print(f"  ⓐ ПОСАДКА прибытия от центра буквы, медиана: раунд 1 {np.nanmedian(d1):.2f}° · раунд 2 "
          f"{np.nanmedian(d2):.2f}°   (полурост буквы 2.0°)")
    print(f"  ⓑ УЗНАВАНИЕ без слова с нового вида: {hit / len(ALPHA):.0%}   (случайное {1 / len(ALPHA):.0%}, "
          f"из истинного центра 97%; прежнее правило «последняя»: 3%)")
    print("=" * 84)


if __name__ == "__main__":
    main()
