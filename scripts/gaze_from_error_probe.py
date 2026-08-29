"""КУДА СМОТРЕТЬ — ЗАМЕТНОСТЬ ИЛИ ТУДА, ГДЕ ПРЕДСКАЗАНИЕ НЕ СБЫЛОСЬ?

⚠ ПРЕ-РЕГИСТРАЦИЯ. Нынешний ландшафт есть ЗАМЕТНОСТЬ: `Σ|z|` ⊕ биение с ПРОШЛЫМ КАДРОМ. Стоячее
поле держит предсказание много лучше прошлого кадра, и тогда ландшафт может быть ОСТАТКОМ —
«где мир не сошёлся с тем, что я ждал». Проверяются ДВА следствия, и второе важнее первого:

  ⓐ ПОПАДАЕТ ЛИ ВЗГЛЯД В ВЕЩЬ. Буква кладётся на известный эксцентриситет; спрашивается, указывает
     ли максимум ландшафта в её сторону. Соперник честен — нынешняя заметность.
  ⓑ УХОДИТ ЛИ ВЗГЛЯД САМ С УЖЕ ОБЪЯСНЁННОГО — и мерить это надо на ТРЕТЬЕМ взгляде, а не на
     втором. Первый находит вещь в периферии, ВТОРОЙ её фовеирует — и остаток там ВЫСОК по
     построению: фовея вскрывает деталь, которой грубая периферия держать не могла. Объяснённой
     вещь становится ПОСЛЕ впитывания второго взгляда, и вопрос ровно в том, уйдёт ли третий.
     Сегодня уход написан руками (`saccade` обнуляет окрестность); подтвердится — рукописное
     возвратное торможение СНИМАЕТСЯ.

БАР ЗАДОМ НАПЕРЁД: ⓐ остаток не хуже заметности · ⓑ у остатка второй взгляд УХОДИТ (угол до вещи
растёт), у заметности — ОСТАЁТСЯ (ей объяснённость безразлична).

Запуск: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/gaze_from_error_probe.py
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
from eye_probe import ALPHA, CARD, FONT_A, FOV, card, key_height          # noqa: E402
from process.saccade import saccade_field                                 # noqa: E402

OFFSETS_DEG = (8.0, 16.0, 24.0)


def cell_dir(eye, sight, r, sp):
    """Направление клетки — объявляет сам глаз."""
    return (float(sight.ecc[r]) * np.cos(float(sight.alpha[sp])),
            float(sight.ecc[r]) * np.sin(float(sight.alpha[sp])))


def peak_angle(field, eye, sight, target):
    """Угол между максимумом ландшафта и вещью, в градусах."""
    r, sp = np.unravel_index(int(np.argmax(np.where(np.asarray(sight.seen, bool), field, -np.inf))),
                             field.shape)
    d = cell_dir(eye, sight, r, sp)
    return float(np.degrees(np.hypot(d[0] - target[0], d[1] - target[1])))


def main():
    eye = Eye()
    h = key_height(eye)
    px_per_rad = CARD / (2.0 * np.tan(np.radians(FOV) / 2.0))
    print(f"буква 4° на эксцентриситетах {OFFSETS_DEG}°, {len(ALPHA)} букв\n")
    print(f"{'ландшафт':<22} {'① найти':>21} {'② фовеировать':>21} {'③ после впитывания':>20} {'ушёл?':>8}")

    rows = {}
    for tag in ("ЗАМЕТНОСТЬ", "ОСТАТОК ПОЛЯ"):
        first, second, third = [], [], []
        for ch in ALPHA:
            for od in OFFSETS_DEG:
                t = (np.radians(od), 0.0)
                img = card(ch, FONT_A, h, dx=float(np.tan(t[0]) * px_per_rad))
                fr = eye.frames(img, fov_deg=FOV)
                s0 = eye.look(fr, gaze=(0.0, 0.0))
                if tag == "ЗАМЕТНОСТЬ":
                    f1 = saccade_field(img, prev=None, sight=s0)
                else:
                    # ⚠ СПЕРВА СПРОСИТЬ ПРЕДСКАЗАНИЕ, ПОТОМ ВПИТАТЬ. Обратный порядок был моей
                    #   ошибкой: поле уже держало вид, остаток выходил нулевым, и максимум брался
                    #   по шуму (16.82° мимо вещи против 2.26° у заметности).
                    fld = InnerEye(eye)
                    f1 = np.abs(np.asarray(s0.z) - fld.predict((0.0, 0.0))).sum(axis=2)
                    fld.step(s0)                     # пустому полю всё ново ⇒ остаток = сам вид
                first.append(peak_angle(f1, eye, s0, t))
                # ── второй взгляд: посмотрели ТУДА, куда указал первый ──
                r1, sp1 = np.unravel_index(int(np.argmax(np.where(np.asarray(s0.seen, bool), f1, -np.inf))),
                                           f1.shape)
                g1 = cell_dir(eye, s0, r1, sp1)
                s1 = eye.look(fr, gaze=g1)
                if tag == "ЗАМЕТНОСТЬ":
                    f2 = saccade_field(img, prev=s0, sight=s1)
                else:
                    fld = InnerEye(eye)
                    fld.step(s0)
                    # остаток ВТОРОГО взгляда против того, что поле уже держит, — до впитывания
                    f2 = np.abs(np.asarray(s1.z)
                                - fld.predict((g1[0] - 0.0, g1[1] - 0.0))).sum(axis=2)
                    fld.step(s1, d_gaze=(g1[0], g1[1]))
                second.append(peak_angle(f2, eye, s1, (t[0] - g1[0], t[1] - g1[1])))
                # ── ТРЕТИЙ взгляд: вещь уже впитана, манит ли она ещё ──
                if tag == "ЗАМЕТНОСТЬ":
                    f3 = saccade_field(img, prev=s1, sight=s1)
                else:
                    f3 = np.abs(np.asarray(s1.z) - fld.predict((0.0, 0.0))).sum(axis=2)
                third.append(peak_angle(f3, eye, s1, (t[0] - g1[0], t[1] - g1[1])))
        rows[tag] = (float(np.median(first)), float(np.median(second)), float(np.median(third)))
        went = "ДА" if rows[tag][2] > rows[tag][1] + 1.0 else "нет"
        print(f"{tag:<22} {rows[tag][0]:>20.2f}° {rows[tag][1]:>20.2f}° {rows[tag][2]:>19.2f}° {went:>8}")

    print()
    a, b = rows["ЗАМЕТНОСТЬ"], rows["ОСТАТОК ПОЛЯ"]
    print(f"ⓐ попадание первым взглядом: остаток {b[0]:.2f}° против заметности {a[0]:.2f}°   "
          f"{'НЕ ХУЖЕ' if b[0] <= a[0] + 0.5 else '⊗ ХУЖЕ'}")
    print(f"ⓑ уход ПОСЛЕ впитывания: остаток {b[2] - b[1]:+.2f}°, заметность {a[2] - a[1]:+.2f}°   "
          f"{'ВОЗВРАТНОЕ ТОРМОЖЕНИЕ ВЫХОДИТ САМО' if (b[2] - b[1]) > (a[2] - a[1]) + 1.0 else '⊗ само не выходит'}")


if __name__ == "__main__":
    main()
