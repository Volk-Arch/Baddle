"""СУДЬЯ ВНУТРЕННЕГО ГЛАЗА — предсказывает ли перенос, держит ли поле, гаснет ли стоячее.

⚠ ПРЕ-РЕГИСТРАЦИЯ. Четыре вопроса, у каждого соперник, который МОЖЕТ выиграть.

  ⓐ ПЕРЕНОС ПРЕДСКАЗЫВАЕТ?  На записи мир ЕДЕТ, а собственного акта у глаза нет — это ровно
      «ты просто едешь в поезде». Сдвиг читается из биения. Соперники честны:
        · сдвиг НУЛЕВОЙ           — поле просто стои́т
        · сдвиг СЛУЧАЙНЫЙ той же величины — ловит «выигрывает любой сдвиг, а не этот»
      БАР: если перенос работает, неожиданность при читанном сдвиге МЕНЬШЕ обоих.

  ⓑ ПОЛЕ ДЕРЖИТ?  Доля объяснённого против ПЕРЕМЕШАННОГО поля (клетки переставлены).
      БАР: объяснённое у настоящего поля БОЛЬШЕ.

  ⓒ СТОЯЧЕЕ ГАСНЕТ, А МИКРО-ХОД ВОЗВРАЩАЕТ?  Один и тот же кадр подаётся много раз подряд —
      неожиданность обязана УПАСТЬ (Трокслер: стабилизированный образ исчезает). Потом сдвиг на
      долю кольца — обязана ВЕРНУТЬСЯ. Если не падает, «объяснённое не восходит» не работает;
      если не возвращается — микро-ход в этом органе ничего не значит, и закон ⓸ неверен.

  ⊙ Поле здесь — В СИСТЕМЕ ГОЛОВЫ (09-03): его кормит только прямой взгляд, переносит только ход
      мира, и все три вопроса спрашиваются ровно на нём. Что поле даёт ФИКСАЦИИ при её взгляде и
      переживает ли оно саккаду — судит `field_carry_probe`.

Запуск: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/inner_eye_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
os.environ.setdefault("BADDLE_VISION_DEVICE", "cpu")

import numpy as np                                                        # noqa: E402

from adapters.eye import Eye                                              # noqa: E402
from adapters.inner_eye import InnerEye                                   # noqa: E402
from utils.recording import Recording                                     # noqa: E402

START, N_STEP = 300, 40


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 1e-9 and nb > 1e-9 else 0.0


def sights(rec, eye, i0, n):
    out = []
    for i in range(i0, i0 + n):
        kw = rec.feed_kwargs(i)
        fov = float(kw["law"]["fov_deg"])
        fr = eye.frames(np.asarray(rec.frame(i), dtype=np.uint8),
                        np.asarray(kw["frame_right"], dtype=np.uint8), fov_deg=fov)
        out.append(eye.look(fr, gaze=(0.0, 0.0)))
    return out


def main():
    rec, eye = Recording("carla_full"), Eye()
    rng = np.random.default_rng(11)
    S = sights(rec, eye, START, N_STEP)
    print(f"запись carla_full, кадры {START}…{START + N_STEP - 1}: мир ЕДЕТ, "
          f"собственного акта у глаза НЕТ — поезд\n")

    # ── ⓐ перенос против нулевого и случайного сдвига ────────────────────────
    got, zero, rand, shifts = [], [], [], []
    fld = InnerEye(eye)
    for k, s in enumerate(S):
        z = np.asarray(s.z).astype(np.complex64)
        seen = np.asarray(s.seen, dtype=bool)
        if fld.n:
            d, _c = fld.flow(z)
            mag = float(np.hypot(*d))
            ang = float(rng.uniform(0, 2 * np.pi))
            for tag, dd, acc in (("flow", d, got), ("zero", (0.0, 0.0), zero),
                                 ("rand", (mag * np.cos(ang), mag * np.sin(ang)), rand)):
                # ⊙⊙ СПРАШИВАЕТСЯ ТО, ЧЕМ ЖИВЁТ ШАГ. С 08-31 `predict` разведён надвое: публичный
                #    отдаёт ДОСТРОЕННОЕ поле (его читает саккадный ландшафт, и ему полезно, чтобы
                #    соседи спорили), а шаг берёт ГОЛЫЙ перенос. Здесь судится перенос, значит и
                #    спрашивать надо голый — иначе прибор мерил бы чужого потребителя.
                P = fld._transport(fld.V, dd)
                acc.append(float(np.abs(z - P)[seen].mean()))
            shifts.append(np.degrees(np.hypot(*d)))
        fld.step(s)                                    # шаг идёт СВОИМ путём: сдвиг из биения
    print("ⓐ ПЕРЕНОС — средняя неожиданность (меньше = предсказано лучше)")
    print(f"     сдвиг ИЗ БИЕНИЯ   {np.mean(got):.4f}")
    print(f"     сдвиг НУЛЕВОЙ     {np.mean(zero):.4f}   (поле просто стои́т)")
    print(f"     сдвиг СЛУЧАЙНЫЙ   {np.mean(rand):.4f}   (той же величины)")
    print(f"     читанный сдвиг: медиана {np.median(shifts):.3f}°, "
          f"кольцо фовеи {np.degrees(eye.thf):.2f}°")
    ok_a = np.mean(got) < min(np.mean(zero), np.mean(rand))
    print(f"  ⇒ {'ПЕРЕНОС ПРЕДСКАЗЫВАЕТ' if ok_a else '⊗ перенос не выигрывает'}\n")

    # ── ⓑ поле против перемешанного ──────────────────────────────────────────
    real, shuf = [], []
    fld = InnerEye(eye)
    for s in S:
        z = np.asarray(s.z).astype(np.complex64)
        seen = np.asarray(s.seen, dtype=bool)
        if fld.n:
            d, _ = fld.flow(z)
            P = fld._transport(fld.V, d)              # ⊙ та же причина, что у ⓐ: судится ШАГ
            flat = P.reshape(-1, P.shape[2])
            Ps = flat[rng.permutation(flat.shape[0])].reshape(P.shape)
            real.append(float(np.abs(z - P)[seen].mean()))
            shuf.append(float(np.abs(z - Ps)[seen].mean()))
        fld.step(s)
    print("ⓑ ДЕРЖИТ ЛИ ПОЛЕ — неожиданность против ПЕРЕМЕШАННОГО поля")
    print(f"     поле        {np.mean(real):.4f}")
    print(f"     перемешано  {np.mean(shuf):.4f}   ⇒ разрыв {np.mean(shuf) - np.mean(real):+.4f}")
    print(f"  ⇒ {'ДЕРЖИТ' if np.mean(shuf) - np.mean(real) > 1e-3 else '⊗ НЕ ДЕРЖИТ'}\n")

    # ── ⓒ стоячее гаснет, микро-ход возвращает ───────────────────────────────
    # ⚠ КАДР ПОДАЁТСЯ С ШУМОМ, А НЕ ПОБИТОВО ТОТ ЖЕ. Побитово тот же даёт РОВНО нуль — это
    #   арифметика (`P = V`, `E = z − V = 0`), а не свидетельство о мире. Стабилизированный образ
    #   у зверя дрожит датчиком, и вопрос ровно в том, гаснет ли он ПОВЕРХ этого дрожания.
    fld = InnerEye(eye)
    kw0 = rec.feed_kwargs(START)
    base = np.asarray(rec.frame(START), dtype=np.float32)
    right0 = np.asarray(kw0["frame_right"], dtype=np.uint8)
    fov0 = float(kw0["law"]["fov_deg"])
    still = []
    for _ in range(8):
        noisy = np.clip(base + rng.normal(0.0, 2.0, base.shape), 0, 255).astype(np.uint8)
        sn = eye.look(eye.frames(noisy, right0, fov_deg=fov0), gaze=(0.0, 0.0))
        still.append(fld.step(sn, turn=(0.0, 0.0))["surprise"])
    micro = float(eye.thf) * 0.5                       # микро-ход в ПОЛФОВЕИ — величина ТЕЛА
    kw = rec.feed_kwargs(START)
    fr = eye.frames(np.asarray(rec.frame(START), dtype=np.uint8),
                    np.asarray(kw["frame_right"], dtype=np.uint8), fov_deg=float(kw["law"]["fov_deg"]))
    s_micro = eye.look(fr, gaze=(micro, 0.0))
    back = fld.step(s_micro, turn=(0.0, 0.0))["surprise"]   # телу про свой микро-ход НЕ сказали
    print("ⓒ СТОЯЧЕЕ ГАСНЕТ? — тот же кадр восемь раз, с датчиковым шумом (σ = 2 уровня)")
    print("     неожиданность: " + " ".join(f"{v:.3f}" for v in still))
    print(f"     после МИКРО-ХОДА на {np.degrees(micro):.2f}° (полфовеи): {back:.3f}")
    faded = still[-1] < still[0] * 0.5
    revived = back > still[-1] * 1.5
    print(f"  ⇒ {'ГАСНЕТ' if faded else '⊗ НЕ ГАСНЕТ'} · "
          f"{'МИКРО-ХОД ВОЗВРАЩАЕТ' if revived else '⊗ микро-ход ничего не возвращает'}\n")

    # ⊗ ⓓ «личность со стоячего» снята 09-03 вместе с `InnerEye.env`: чтение без потребителя в
    #   тракте (личность живёт у ФИКСАЦИИ и на этаже вещи), а его число (+0.0349 против +0.0336)
    #   не решало ничего. Что поле даёт фиксации при её взгляде — судит `field_carry_probe`.


if __name__ == "__main__":
    main()
