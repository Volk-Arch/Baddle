"""СУДЬЯ ПРИВЯЗКИ — РЕШАЕТ ЛИ ОРГАН САМ, СКОЛЬКО СМОТРЕТЬ, И НЕ ВРЕДИТ ЛИ ЭТО.

⚠⚠ ПЕРВАЯ РЕДАКЦИЯ ЭТОГО СУДЬИ БЫЛА ПОСТАВЛЕНА НЕВЕРНО, И ОШИБКА МОЯ. Я гнал гонку «одна фиксация
против двух», навязывая ДВЕ всем подряд, — и буква в 4°, которая целиком влезает в один взгляд,
честно теряла от второй (87.9% → 75.8%). Мерилось не поведение органа, а моё допущение.

⭐ ИГОРЬ 08-29: «нет вопроса одна фиксация или несколько — всё зависит от того, что смотришь. Одна
достаточна для того, что влезает за раз: взглянул — узнал. Для этого взгляд и нужен, который
ОСМАТРИВАЕТ объект». ⇒ число фиксаций не бывает параметром, его решает НОВИЗНА: смотришь, пока
вещь не объяснена.

ВОПРОС ЗДЕСЬ ОДИН: делает ли орган РАЗНОЕ на разных вещах, и не хуже ли он от этого.
  ⓐ малая вещь (буква 4°, влезает в один взгляд)   — обязан остановиться на ОДНОЙ
  ⓑ большая (строка ~24°, за раз не осматривается) — обязан посмотреть НЕСКОЛЬКО
  ⓒ и точность при этом не ниже, чем у навязанной одной фиксации

⊗⊗ ПРАВИЛО ОСТАНОВКИ ЗДЕСЬ НЕ РАБОТАЕТ, И ЭТО НАДО ЧИТАТЬ ПЕРВЫМ. Задумано было так: новизна
нового акта против новизны ПОВТОРА уже виденного — повтор и есть собственный шум органа. Но повтор
память предсказывает ПОЧТИ ТОЧНО (он в ней и лежит), значит пол выходит ≈ 0, и всякий новый акт его
бьёт: оба случая упираются в потолок, 5.00 фиксаций и там и там.
⊙ И причина глубже правила: ПУСТАЯ СТРАНИЦА ТОЖЕ НОВА, хотя смотреть там не на что. Значит не
хватает не порога, а того, что КУДА СМОТРЕТЬ решает САККАДНЫЙ ЛАНДШАФТ (`process/saccade`), который
пустое и так гасит, — а здесь акты подаются слепым списком. Орган в доме есть; связать его с
осмотром вещи — следующий шаг, и до него этот судья отвечает только на половину вопроса.

Запуск: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/bound_thing_probe.py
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
from PIL import Image, ImageDraw, ImageFont                               # noqa: E402

from adapters.bound_thing import Thing                                    # noqa: E402
from adapters.eye import Eye                                              # noqa: E402
from eye_probe import ALPHA, CARD, FONT_A, FONT_B, FOV, card, key_height  # noqa: E402

MAX_LOOK = 5                       # потолок безопасности, а не правило: орган обязан встать РАНЬШЕ


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 1e-9 and nb > 1e-9 else 0.0


def row_card(chars, font, h, step_rad):
    """Строка букв, разнесённых на `step_rad` — вещь, которая за один взгляд не осматривается."""
    im = Image.new("L", (CARD, CARD), 235)
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(font, h)
    px = float(np.tan(step_rad) * (CARD / (2.0 * np.tan(np.radians(FOV) / 2.0))))
    for i, ch in enumerate(chars):
        dx = (i - (len(chars) - 1) / 2.0) * px
        b = d.textbbox((0, 0), ch, font=f)
        d.text((CARD / 2 - (b[0] + b[2]) / 2 + dx, CARD / 2 - (b[1] + b[3]) / 2), ch, font=f, fill=25)
    return np.asarray(im, dtype=np.float32)


def scan(eye, frames, acts):
    """ОСМОТР: глаз идёт по актам, пока новый приносит БОЛЬШЕ, чем повтор уже виденного."""
    t = Thing(eye)
    t.see(np.asarray(eye.look(frames, gaze=acts[0]).z), acts[0])
    used = [acts[0]]
    for a in acts[1:MAX_LOOK]:
        z = np.asarray(eye.look(frames, gaze=a).z)
        floor = 1.0 - t.match(np.asarray(eye.look(frames, gaze=used[-1]).z), used[-1])
        nov = 1.0 - t.match(z, a)
        if nov <= floor:                       # новое не богаче повтора ⇒ смотреть незачем
            break
        t.see(z, a)
        used.append(a)
    return t, used


def run(tag, make, items, acts, eye):
    learn, looks = [], []
    for it in items:
        t, used = scan(eye, eye.frames(make(it, FONT_A), fov_deg=FOV), acts)
        learn.append(t); looks.append(len(used))
    ok_scan = ok_one = 0
    for i, it in enumerate(items):
        fr = eye.frames(make(it, FONT_B), fov_deg=FOV)
        _t, used = scan(eye, fr, acts)
        vs = [(np.asarray(eye.look(fr, gaze=a).z), a) for a in used]
        ok_scan += int(int(np.argmax([sum(m.match(z, a) for z, a in vs) for m in learn])) == i)
        z0 = np.abs(np.asarray(eye.look(fr, gaze=acts[0]).z)).ravel()
        ok_one += int(int(np.argmax([cos(z0, np.abs(m.expect(acts[0])).ravel()) for m in learn])) == i)
    n = len(items)
    print(f"{tag:<40} фиксаций {np.mean(looks):>4.2f}   осмотром {ok_scan / n * 100:>5.1f}%   "
          f"одной НАВЯЗАННОЙ {ok_one / n * 100:>5.1f}%")
    return float(np.mean(looks)), ok_scan / n, ok_one / n


def main():
    eye = Eye()
    h = key_height(eye)
    rng = np.random.default_rng(5)
    step = np.radians(12.0)
    # акты предлагаются вдоль вещи; какие из них ПОНАДОБЯТСЯ, решает сам орган
    acts = [(0.0, 0.0), (-step, 0.0), (step, 0.0), (-2 * step, 0.0), (2 * step, 0.0)]
    print(f"потолок осмотра {MAX_LOOK}, шаг предлагаемых актов {np.degrees(step):.0f}°\n")

    small = list(ALPHA)
    big = ["".join(ALPHA[int(k)] for k in rng.integers(0, len(ALPHA), 3)) for _ in range(24)]
    m_s, a_s, o_s = run("ⓐ БУКВА 4° — влезает в один взгляд", lambda c, f: card(c, f, h), small, acts, eye)
    m_b, a_b, o_b = run("ⓑ СТРОКА из 3 букв, шаг 12°", lambda w, f: row_card(w, f, h, step), big, acts, eye)
    print()
    print(f"⇒ орган смотрит РАЗНОЕ: {m_s:.2f} фиксации на букву против {m_b:.2f} на строку   "
          f"{'ДА' if m_b > m_s + 0.2 else '⊗ НЕТ — число фиксаций от вещи не зависит'}")
    print(f"⇒ осмотр не хуже навязанной одной: буква {a_s * 100:.1f}% против {o_s * 100:.1f}%, "
          f"строка {a_b * 100:.1f}% против {o_b * 100:.1f}%")


if __name__ == "__main__":
    main()
