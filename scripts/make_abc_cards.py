"""Карточки алфавита для гейтов чтения — `media/abc/p00..p32.png`, по букве на лист.

⊗ `media/` не идёт в git, и карточек в дереве не было: `alphabet_probe` и `drawing_probe` падали
с «need 33 abc cards, found 0», то есть ДВА ГЕЙТА ЧТЕНИЯ молча не исполнялись. Гейт, который не
запускается, не красен и не зелен — его просто нет, и правки в органе букв шли вслепую.

Здесь глиф рисуется шрифтом, а не режется из PDF: гейту нужна БУКВА, а не конкретная типография,
и лист, который воспроизводится одной командой, лучше листа, который надо где-то раздобыть.
⊙ Угловой размер задаёт не этот файл, а тот, кто предъявляет карточку (`alphabet_probe.card`):
буква кладётся на лист крупно, а предъявление уже решает, под каким углом её видит глаз.

Запуск: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/make_abc_cards.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from PIL import Image, ImageDraw, ImageFont                               # noqa: E402

ALPHA = list("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")
FONT = "C:/Windows/Fonts/arialbd.ttf"
OUT = os.path.join(_ROOT, "media", "abc")


def main():
    os.makedirs(OUT, exist_ok=True)
    f = ImageFont.truetype(FONT, 420)
    for i, ch in enumerate(ALPHA):
        im = Image.new("L", (512, 640), 250)
        d = ImageDraw.Draw(im)
        b = d.textbbox((0, 0), ch, font=f)
        d.text((256 - (b[0] + b[2]) / 2, 320 - (b[1] + b[3]) / 2), ch, font=f, fill=20)
        im.save(os.path.join(OUT, f"p{i:02d}.png"))
    print(f"{len(ALPHA)} карточек → {OUT}")


if __name__ == "__main__":
    main()
