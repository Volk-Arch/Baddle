"""letter_scale_probe — узнаётся ли буква, выученная НА ДРУГОМ РАЗМЕРЕ.

⊙⊙⊙ Вопрос, который держал всю дугу чтения. Человек учит «а» с карточки (глиф во всё поле) и читает
ту же «а» в восьмом кегле. У нас так не выходит, и докстринг тракта это признаёт сам: «a letter learned
big is not the same feature as the same letter in a word». Поэтому и алфавит, и страница подавались ОДНИМ
размером, а фовею пришлось раздуть до 30° — не потому, что фовея такая, а потому что нет инвариантности.

⚠ Место расхождения найдено и оно НЕ в кропе: кроп уже пропорционален строке (`fix["r"]` ≈ полстроки,
патч 2r), то есть при шрифте 64 это ~36×36 px, при 16 — ~14×14. Масштаб не инвариантен у БАНКА: ядра
Gabor заданы в ПИКСЕЛЯХ, и на патче 36 px они видят тонкую структуру, а на 14 px — грубую. Один и тот же
глиф даёт разные признаки просто потому, что он пришёл разным числом отсчётов.

⊗ И это НЕ то же, что снятая авто-дистанция: там ресемплилась ВСЯ СТРАНИЦА до сегментации, и грубый
канал начинал иначе решать границы слов. Здесь нормируется только патч ПОСЛЕ того, как скан уже решил
границы — то разделение, которое и есть в вентральном потоке (сегментация по сетчатке, узнавание
size-tolerant).

Что мерит проба:
  ① УЧИМ на одном размере, СПРАШИВАЕМ на другом — матрица «кегль обучения × кегль чтения».
     Несущее число: доля букв, узнанных ВЕРНО, когда размеры РАЗНЫЕ (диагональ — контроль «тот же
     размер», она и сегодня должна работать).
  ② ⚠ Контроль на вырождение: сколько РАЗНЫХ ответов даёт орган. Если он валит всё в одну букву, доля
     «верных» может выглядеть прилично на алфавите из шести — печатается рядом.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/letter_scale_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()

ALPHA = list("клмнот")
SIZES = (64, 40, 24, 16)


def _font(size):
    for name in ("arial.ttf", "calibri.ttf", "segoeui.ttf", "times.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def page(text, size, W=256, H=144, jit=0):
    img = Image.new("L", (W, H), 245)
    d = ImageDraw.Draw(img)
    f = _font(size)
    b = d.textbbox((0, 0), text, font=f)
    d.text(((W - (b[2] - b[0])) // 2 - b[0], (H - (b[3] - b[1])) // 2 - b[1] + jit),
           text, fill=20, font=f)
    return np.stack([np.asarray(img, dtype=float)] * 3, -1)


def main():
    from api.runtime import Runtime
    from process.video import VideoStream

    print(f"алфавит {''.join(ALPHA)} · кегли {SIZES}\n")
    grid = {}
    for teach in SIZES:
        rt = Runtime(auto_load=False)
        vs = VideoStream(rt)
        rng = np.random.default_rng(3)
        for ch in ALPHA:                                  # учим ТОЛЬКО на одном кегле
            for _ in range(3):
                if vs.look_page(page(ch, teach, jit=int(rng.integers(-3, 4)))):
                    vs.teach_reading(ch)
        for read in SIZES:
            ok, seen = 0, []
            for ch in ALPHA:
                sc = vs.look_page(page(ch, read))
                got = None
                for f in sc:
                    if f.get("space"):
                        continue
                    got = vs._recognise_letter(f)
                    if got:
                        break
                seen.append(got)
                ok += int(got == ch)
            grid[(teach, read)] = (ok, len({g for g in seen if g}))

    print(f"{'учили \\ читаем':<16}" + "".join(f"{s:>10}" for s in SIZES))
    for teach in SIZES:
        row = f"{teach:<16}"
        for read in SIZES:
            ok, uniq = grid[(teach, read)]
            row += f"{f'{ok}/{len(ALPHA)}·{uniq}':>10}"
        print(row)
    print("   (в клетке: верных / всего · сколько РАЗНЫХ ответов — второе ловит вырождение)")

    diag = [grid[(s, s)][0] for s in SIZES]
    off = [grid[(a, b)][0] for a in SIZES for b in SIZES if a != b]
    print(f"\nтот же кегль: {sum(diag)}/{len(diag) * len(ALPHA)}"
          f" ({sum(diag) / max(1, len(diag) * len(ALPHA)):.0%})")
    print(f"ДРУГОЙ кегль: {sum(off)}/{len(off) * len(ALPHA)}"
          f" ({sum(off) / max(1, len(off) * len(ALPHA)):.0%})")
    print(f"→ {'ИНВАРИАНТНОСТЬ ЕСТЬ' if sum(off) / max(1, len(off) * len(ALPHA)) > 0.6 else 'МАСШТАБНОЙ ИНВАРИАНТНОСТИ НЕТ — буква, выученная на одном кегле, не узнаётся на другом'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
