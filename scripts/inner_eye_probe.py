"""СУДЬЯ ВНУТРЕННЕГО ГЛАЗА — предсказывает ли перенос, держит ли поле, гаснет ли стоячее,
переносится ли ХОД ВПЕРЁД и читается ли ПОВОРОТ.

⚠ ПРЕ-РЕГИСТРАЦИЯ. Четыре вопроса, у каждого соперник, который МОЖЕТ выиграть.

  ⓐ ПЕРЕНОС ПРЕДСКАЗЫВАЕТ?  На записи мир ЕДЕТ, а собственного акта у глаза нет — это ровно
      «ты просто едешь в поезде». Судится ТО, ЧЕМ ЖИВЁТ ШАГ: собственное чтение органа (`motion` —
      поворот лестницей полос ⊕ радиальный ход на клетку, оба ОСТАТКОМ против предсказания).
      Соперники честны:
        · ПОВОРОТ ОДНИМ ЧТЕНИЕМ против голого поля — орган до 09-08 (`flow` без лестницы, без хода вперёд)
        · сдвиг НУЛЕВОЙ           — поле просто стои́т
        · сдвиг СЛУЧАЙНЫЙ той же величины, радиальный ход ПЕРЕМЕШАН по клеткам — ловит
          «выигрывает любой сдвиг, а не этот»
      БАР: неожиданность у собственного чтения МЕНЬШЕ всех трёх (прежний орган: 0.0964 на этих кадрах).

  ⓑ ПОЛЕ ДЕРЖИТ?  Доля объяснённого против ПЕРЕМЕШАННОГО поля (клетки переставлены).
      БАР: объяснённое у настоящего поля БОЛЬШЕ.

  ⓒ СТОЯЧЕЕ ГАСНЕТ, А МИКРО-ХОД ВОЗВРАЩАЕТ?  Один и тот же кадр подаётся много раз подряд —
      неожиданность обязана УПАСТЬ (Трокслер: стабилизированный образ исчезает). Потом сдвиг на
      долю кольца — обязана ВЕРНУТЬСЯ. Если не падает, «объяснённое не восходит» не работает;
      если не возвращается — микро-ход в этом органе ничего не значит, и закон ⓸ неверен.

  ⓓ ХОД ВПЕРЁД ПЕРЕНОСИТСЯ, ПОВОРОТ ЧИТАЕТСЯ? (роадмап ③bis) Прямая 300…340 (7 м/с, поворот 0.04°/кадр)
      против поворота 520…560 (3 м/с, 1.8°/кадр); поле идёт своим путём в каждой из трёх форм —
      орган · поворот одним чтением · нулевой сдвиг. Три чтения:
        · неожиданность по полосам: у органа НИЖЕ обоих соперников на обоих окнах; на прямой обязана
          упасть ПЕРИФЕРИЯ (там течёт ход вперёд), на повороте — окрестность и периферия;
        · поворот против ПОЗЫ ТЕЛА (yaw ⊕ pitch записи — истина мира в °, судья единицы, не органа):
          медиана ошибки у лестницы НИЖЕ одного чтения; на повороте — ниже полосы фовеи (1.44°);
        · УХОДЯЩИЕ клетки — где поле УСТУПИЛО ЦЕЛИКОМ: необъяснённая доля клетки `μ` выше середины
          (`HALF_SATURATED`, величина самого шага): у органа доля НИЖЕ, чем у одного чтения, на обоих.
          ⊗ Две меры отвергнуты как слепые по построению: «дальше 2× медианы» (08-30) — статистика
          ФОРМЫ распределения (35.3% = 34.3%); «остаточный сдвиг на клетку больше σ» (09-08) — чтение
          фазы само ограничено ±σ, и доля выходит 0.2…2% при любой модели.

  ⊙ Поле здесь — В СИСТЕМЕ ГОЛОВЫ (09-03): его кормит только прямой взгляд, переносит только ход
      мира, и все вопросы спрашиваются ровно на нём. Что поле даёт ФИКСАЦИИ при её взгляде и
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

import numpy as np                                                        # noqa: E402

from adapters.eye import Eye, _BAND_EDGES, _torch                         # noqa: E402
from adapters.inner_eye import InnerEye, _LADDER                          # noqa: E402
from core.suppression_posterior import HALF_SATURATED                     # noqa: E402
from utils.recording import Recording, POSE_COLS                          # noqa: E402

START, N_STEP = 300, 40
TURN_START = 520
BANDS = (("фовея", _BAND_EDGES[0], _BAND_EDGES[1]), ("окрест", _BAND_EDGES[1], _BAND_EDGES[2]),
         ("перифер", _BAND_EDGES[2], _BAND_EDGES[3]))


def sights(rec, eye, i0, n):
    out = []
    for i in range(i0, i0 + n):
        kw = rec.feed_kwargs(i)
        fov = float(kw["law"]["fov_deg"])
        fr = eye.frames(np.asarray(rec.frame(i), dtype=np.uint8),
                        np.asarray(kw["frame_right"], dtype=np.uint8), fov_deg=fov)
        out.append(eye.look(fr, gaze=(0.0, 0.0)))
    return out


def body_shift(rec, i):
    """СДВИГ СОДЕРЖИМОГО ПО ПОЗЕ ТЕЛА за кадр i → i+1 (рад): голова повернулась — мир уехал навстречу."""
    ci = {c: k for k, c in enumerate(POSE_COLS)}
    yaw = np.unwrap(np.radians(rec.poses[:, ci["yaw"]]))
    pitch = np.unwrap(np.radians(rec.poses[:, ci["pitch"]]))
    return (-(yaw[i + 1] - yaw[i]), -(pitch[i + 1] - pitch[i]))


def host(t) -> np.ndarray:
    """Чтение с устройства, где живёт поле."""
    return t.cpu().numpy()


def dev(a, dtype=None):
    torch, d = _torch()
    return torch.as_tensor(np.asarray(a) if dtype is None else np.asarray(a, dtype=dtype), device=d)


def motion(fld, s) -> tuple:
    """Ход мира, как его читает орган (`InnerEye._motion`: окно у прошлого поворота ⊕ лестница ⊕ радиальный ход) →
    (поворот (2,), радиальный ход (RINGS, SPOKES)) — на устройстве."""
    z, _seen, _disp = fld._sight_t(s)
    lo, hi = _LADDER[0]
    w = fld._window_grid(np.asarray(s.seen, dtype=bool)[lo:hi].any(axis=1))
    return fld._motion(z, dev(fld._rot, float), 0.0, w)


def single(fld, s):
    """Поворот одним чтением против голого поля по всем кольцам (`flow` без лестницы) — орган до 09-08."""
    z, _seen, _disp = fld._sight_t(s)
    return fld.flow(z, fld.V, fld._dev().k64)[0]


def absorb(fld, s, P):
    """Шаг поля с ДАННЫМ предсказанием — то же впитывание, что у `step`, для соперников."""
    z, seen, _disp = fld._sight_t(s)
    mu, _ee, A, _explained, surprise = fld._residual(z, seen, P)
    fld.V.copy_(A)
    fld.n += 1
    fld._mu0 = host(mu)
    return {"surprise": float(surprise)}


def by_band(z, P, seen):
    raw = np.abs(z - P)
    out = [float(raw[seen].mean())]
    for _n, a, b in BANDS:
        m = seen.copy(); m[:a] = False; m[b:] = False
        out.append(float(raw[m].mean()) if m.any() else np.nan)
    return out


def walk(rec, eye, S, i0, mode):
    """Поле идёт своим путём в одной из трёх форм; наружу по кадрам: |z−P| по полосам, ошибка
    поворота против позы, доля уходящих клеток, доля необъяснённой энергии."""
    fld = InnerEye(eye)
    rows, rot_err, away, frac = [], [], [], []
    for k, s in enumerate(S):
        z = np.asarray(s.z).astype(np.complex64)
        seen = np.asarray(s.seen, dtype=bool)
        if not fld.n:
            fld.step(s)
            continue
        if mode == "орган":
            rot, delta = motion(fld, s)
        elif mode == "одно чтение":
            rot, delta = single(fld, s), None
        else:
            rot, delta = dev((0.0, 0.0), float), None
        P = fld._transport(fld.V, rot, delta)
        rows.append(by_band(z, host(P), seen))
        rot = host(rot)
        truth = body_shift(rec, i0 + k - 1)
        rot_err.append(np.degrees(np.hypot(rot[0] - truth[0], rot[1] - truth[1])))
        r = fld.step(s) if mode == "орган" else absorb(fld, s, P)
        frac.append(r["surprise"])
        away.append(float((seen & (fld._mu0 > HALF_SATURATED)).sum()) / float(seen.sum()))
    return np.nanmean(rows, axis=0), float(np.median(rot_err)), float(np.median(away)), float(np.mean(frac))


def main():
    rec, eye = Recording("carla_full"), Eye()
    rng = np.random.default_rng(11)
    S = sights(rec, eye, START, N_STEP)
    print(f"запись carla_full, кадры {START}…{START + N_STEP - 1}: мир ЕДЕТ, "
          f"собственного акта у глаза НЕТ — поезд\n")

    # ── ⓐ собственное чтение против одного чтения, нулевого и случайного ─────────
    own, one, zero, rand, shifts = [], [], [], [], []
    fld = InnerEye(eye)
    for s in S:
        z = np.asarray(s.z).astype(np.complex64)
        seen = np.asarray(s.seen, dtype=bool)
        if fld.n:
            rot, delta = motion(fld, s)
            d1 = single(fld, s)
            mag = float(np.hypot(*host(rot)))
            ang = float(rng.uniform(0, 2 * np.pi))
            dsh = dev(rng.permutation(host(delta).ravel()).reshape(tuple(delta.shape)))
            for acc, P in ((own, fld._transport(fld.V, rot, delta)),
                           (one, fld._transport(fld.V, d1)),
                           (zero, fld.V * 0.0),
                           (rand, fld._transport(fld.V, dev((mag * np.cos(ang), mag * np.sin(ang))), dsh))):
                acc.append(float(np.abs(z - host(P))[seen].mean()))
            shifts.append(np.degrees(mag))
        fld.step(s)                                    # шаг идёт СВОИМ путём
    print("ⓐ ПЕРЕНОС — средняя неожиданность (меньше = предсказано лучше)")
    print(f"     СОБСТВЕННОЕ чтение  {np.mean(own):.4f}   (поворот лестницей ⊕ ход вперёд на клетку)")
    print(f"     поворот ОДНИМ чтением {np.mean(one):.4f}   (орган до 09-08)")
    print(f"     сдвиг НУЛЕВОЙ       {np.mean(zero):.4f}   (поле просто стои́т)")
    print(f"     сдвиг СЛУЧАЙНЫЙ     {np.mean(rand):.4f}   (той же величины, ход вперёд перемешан)")
    print(f"     читанный поворот: медиана {np.median(shifts):.3f}°, "
          f"кольцо фовеи {np.degrees(eye.thf):.2f}°")
    ok_a = np.mean(own) < min(np.mean(one), np.mean(zero), np.mean(rand))
    print(f"  ⇒ {'ПЕРЕНОС ПРЕДСКАЗЫВАЕТ' if ok_a else '⊗ перенос не выигрывает'}\n")

    # ── ⓑ поле против перемешанного ──────────────────────────────────────────
    real, shuf = [], []
    fld = InnerEye(eye)
    for s in S:
        z = np.asarray(s.z).astype(np.complex64)
        seen = np.asarray(s.seen, dtype=bool)
        if fld.n:
            rot, delta = motion(fld, s)
            P = host(fld._transport(fld.V, rot, delta))   # ⊙ судится ШАГ — то, чем он живёт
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

    # ── ⓓ ход вперёд и поворот — прямая против поворота, поле идёт своим путём ──
    print("ⓓ ХОД ВПЕРЁД ПЕРЕНОСИТСЯ, ПОВОРОТ ЧИТАЕТСЯ? — |z−P| по полосам · ошибка поворота против "
          "позы тела · уходящие клетки (поле уступило целиком, μ > ½) · доля необъяснённой энергии")
    verdicts = []
    for i0, tag in ((START, "ПРЯМАЯ"), (TURN_START, "ПОВОРОТ")):
        SS = S if i0 == START else sights(rec, eye, i0, N_STEP)
        ci = {c: k for k, c in enumerate(POSE_COLS)}
        yaw = np.unwrap(np.radians(rec.poses[i0:i0 + N_STEP, ci["yaw"]]))
        v = float(rec.poses[i0:i0 + N_STEP, ci["speed"]].mean())
        print(f"   {tag} {i0}…{i0 + N_STEP - 1}: {v:.1f} м/с, |Δyaw| {np.degrees(np.abs(np.diff(yaw))).mean():.2f}°/кадр")
        print(f"     {'форма':<14}{'всё':>8}{'фовея':>8}{'окрест':>8}{'перифер':>9}{'поворот':>10}{'уходящих':>10}{'доля':>7}")
        got = {}
        for mode in ("орган", "одно чтение", "нулевой"):
            bands, rerr, aw, fr_ = walk(rec, eye, SS, i0, mode)
            got[mode] = (bands, rerr, aw, fr_)
            print(f"     {mode:<14}" + "".join(f"{b:>8.4f}" for b in bands[:3]) + f"{bands[3]:>9.4f}"
                  + f"{rerr:>9.3f}°{100 * aw:>9.1f}%{fr_:>7.2f}")
        o, s1, z0 = got["орган"], got["одно чтение"], got["нулевой"]
        better = o[0][0] < min(s1[0][0], z0[0][0])
        per = o[0][3] < min(s1[0][3], z0[0][3])
        rot_ok = o[1] < s1[1] and (tag == "ПРЯМАЯ" or o[1] < np.degrees(eye.thf) * 2)
        away_ok = o[2] < s1[2]
        verdicts.append(better and per and rot_ok and away_ok)
        print(f"     ⇒ неожиданность {'НИЖЕ обоих' if better else '⊗ не ниже'} · периферия "
              f"{'НИЖЕ' if per else '⊗ не ниже'} · поворот {'ЧИТАЕТСЯ' if rot_ok else '⊗ не читается'} · "
              f"уходящих {'МЕНЬШЕ' if away_ok else '⊗ не меньше'}")
    print(f"  ⇒ {'ХОД ВПЕРЁД ПЕРЕНОСИТСЯ' if all(verdicts) else '⊗ ход вперёд не переносится'}\n")


if __name__ == "__main__":
    main()
