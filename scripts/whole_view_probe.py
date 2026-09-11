"""whole_view_probe — ③ ЦЕЛЫЙ ВИД В СЦЕНЕ: садится ли прибытие в центр вещи, и узнаёт ли тракт вещь
БЕЗ СЛОВА с нового вида.

⭐ Личность живёт в виде ИЗ ЦЕНТРА (97% против 21% у посадок по штрихам, `docs/eye.md` §6). Посадка
есть оседание ландшафта в масштабе клетки (`saccade.settle_landing`) ⊕ корректирующие саккады до
неподвижной точки: саккада ИЗДАЛЕКА садится в центр тяжести вещи (грубая клетка видит её целиком),
следующие, уже с вещи, идут по штрихам. Значит вид из центра даёт ПРИБЫТИЕ — самая длинная саккада
осмотра, считая саккаду в нулевую фиксацию с прямого взгляда: с удержанием нулевая и есть выбранная
посадка кадра.
⊗ Прежнее правило — ПОСЛЕДНЯЯ посадка, нулевая выброшена как унаследованный взгляд — на этом же
судье давало 4.35° от центра и 3% узнавания (случайное 3%): вид брался со штриха.
⊗ И до 09-06 сам судья читал вопрос ОДНИМ последним видом (`recognise_thing` → `views[-1]`), тогда
как тракт голосует по всем видам осмотра, — два пути под одним именем. Теперь чтение одно.

⚠ ПРЕ-РЕГИСТРАЦИЯ. Живой тракт (`feed_visual_field`, 3 фиксации, без учителя), буква 4° НЕ В ЦЕНТРЕ
(гейт предъявляет мир так, как мир себя предъявляет): раунд 1 кладёт 33 буквы шрифтом A на 20° правее
оси; раунд 2 спрашивает ту же букву шрифтом B ⊕ масштаб на 15° левее и 8° выше — узнавание читается
против ям раунда 1 (`see_thing` обёрнут: раунд 2 только читает — иначе вопросы одного облика садятся
в ямы друг друга, и это вопрос ⑦, а не ③).
  ⓐ ПОСАДКА прибытия от центра буквы (медиана, °) — обязана быть меньше полуроста буквы (2°);
  ⓑ УЗНАВАНИЕ без слова с нового вида (случайное 3%, из истинного центра 97%) — таблица 2×2:
     яму роют ВСЕ виды осмотра либо ОДИН вид прибытия; вопрос читается ГОЛОСОМ всех видов либо
     ОДНИМ видом прибытия. Путь тракта — «вид прибытия · прибытие». Личность прощает ~0.5° промаха
     (`identity_miss_probe` ⓐ: чужой шрифт 75% при 0.45°, 30% при 0.9°), значит при посадке в
     чернила (`arrival_centre_probe`: 0.12°, облики расходятся на 0.22°) вид прибытия против вида
     прибытия обязан дать ~80%; штриховые виды суть части, и части чужих букв похожи друг на друга
     сильнее, чем часть на своё целое (09-02).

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


def arrival_index(res) -> int:
    """Прибытие — самая длинная саккада осмотра, считая саккаду в нулевую с прямого взгляда."""
    fx = res.get("fixations") or []
    acts = [(0.0, 0.0)] + [tuple(x["act"]) for x in fx]
    amps = [np.hypot(acts[k + 1][0] - acts[k][0], acts[k + 1][1] - acts[k][1]) for k in range(len(fx))]
    return int(np.argmax(amps)) if amps else 0


def main():
    from api.runtime import Runtime
    eye = Eye()
    h = key_height(eye)
    f = focal_px(FOV, CARD)
    px = {1: (f * np.tan(np.radians(ECC_1[0])), -f * np.tan(np.radians(ECC_1[1]))),
          2: (f * np.tan(np.radians(ECC_2[0])), -f * np.tan(np.radians(ECC_2[1])))}

    def quiet(rt):
        """Тракт видов в ямы не кладёт — кладёт проба, теми видами, что выбрала (осмотр = одна вещь)."""
        st = {"views": None}
        rt._things_core()                                       # ядро вещей — до первого чтения

        # ⊙ осмотр роет быстрой половиной (`_dig_thing`, 09-11): глушится она, а проба кладёт настоящей
        real_dig = rt._dig_thing

        def _dig_thing(views, label=None, at=None, extent=0.0):
            st["views"] = [v for v in (views or []) if v is not None]
            return None                                         # не рыть: виды в ямы кладёт проба
        rt._orig_see = lambda views, label=None: rt._read_dug(real_dig(views, label=label))
        rt._dig_thing = _dig_thing
        return st

    def dist(res, k, cx, cy):
        x, y = (res.get("fixations") or [])[k]["pos"]
        return float(np.degrees(np.arctan(np.hypot(x - cx, y - cy) / f)))

    rts = {"все виды": Runtime(), "вид прибытия": Runtime()}
    sts = {k: quiet(rt) for k, rt in rts.items()}
    d1 = []
    key_of = {k: {} for k in rts}                           # судится ЯМА, не слово: орган звука букв не различает
    for ch in ALPHA:                                        # раунд 1 — кладём
        im = rgb(card(ch, FONT_A, h, dx=px[1][0], dy=px[1][1]))
        for k, rt in rts.items():
            res = rt.feed_visual_field(im, n_fixations=N_FIX)
            i = arrival_index(res)
            vs = sts[k]["views"] or []
            key_of[k][ch] = rt._orig_see(vs if k == "все виды" else [vs[i]] if i < len(vs) else vs, label=ch)["key"]
        d1.append(dist(res, i, CARD / 2 + px[1][0], CARD / 2 + px[1][1]))
    hit = {(k, r): 0 for k in rts for r in ("голос", "прибытие")}
    d2 = []
    for ch in ALPHA:                                        # раунд 2 — спрашиваем новым видом
        im = rgb(card(ch, FONT_B, h, dx=px[2][0], dy=px[2][1], scale=SCALE))
        for k, rt in rts.items():
            res = rt.feed_visual_field(im, n_fixations=N_FIX)
            i = arrival_index(res)
            vs = sts[k]["views"] or []
            hit[(k, "голос")] += int(rt._read_thing(vs)[0] == key_of[k][ch])
            hit[(k, "прибытие")] += int(bool(vs) and rt._read_thing([vs[min(i, len(vs) - 1)]])[0] == key_of[k][ch])
        d2.append(dist(res, i, CARD / 2 + px[2][0], CARD / 2 + px[2][1]))
    n = len(ALPHA)
    print("=" * 84)
    print(f"③ ЦЕЛЫЙ ВИД — {n} букв 4° НЕ В ЦЕНТРЕ ({ECC_1[0]:.0f}° → {ECC_2[0]:.0f}°,{ECC_2[1]:+.0f}°), "
          f"{N_FIX} фиксации, без учителя, шрифт B ⊕ масштаб {SCALE}")
    print(f"  ⓐ ПОСАДКА прибытия от центра буквы, медиана: раунд 1 {np.nanmedian(d1):.2f}° · раунд 2 "
          f"{np.nanmedian(d2):.2f}°   (полурост буквы 2.0°)")
    print(f"  ⓑ УЗНАВАНИЕ без слова с нового вида (случайное {1 / n:.0%}, из истинного центра 97%):")
    print(f"       яму роют \\ вопрос читает      голос всех видов    один вид прибытия")
    for k in rts:
        print(f"       {k:<28}     {hit[(k, 'голос')] / n:5.0%}                {hit[(k, 'прибытие')] / n:5.0%}")
    print("       (путь тракта — «вид прибытия · прибытие»)")
    print("=" * 84)


if __name__ == "__main__":
    main()
