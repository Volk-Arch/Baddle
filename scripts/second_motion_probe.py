"""second_motion_probe — ЕСТЬ ЛИ В ОСТАТКЕ ПЕРЕНОСА ВТОРОЕ ДВИЖЕНИЕ.

⭐ ВОПРОС, И ОН ПОСТАВЛЕН УЗКО НАРОЧНО. `InnerEye.flow()` подбирает ОДИН глобальный Δ на всё поле
(взвешенный МНК по биению во времени), `step()` переносит на него и отдаёт остаток. Если вещь есть
«то, что не меняется, когда меняюсь я» (`docs/eye.md` §7), то операционно она есть **область со
СВОИМ переносом**: фон едет тем Δ, что объявил мой акт, а вещь — другим.
⇒ спрашиваем ровно одно: **допускает ли остаток второй связный Δ, или он шум.**
⚠ НЕ «где граница вещи». Этот вопрос я уже ставил 08-30 и поставил неверно: истину брал
сегментацией («чужое определение предмета», `docs/eye.md` §13), а разбивал дальностью, которой у
зверя нет (§9bis). Здесь главное чтение вообще не спрашивает у мира, что такое вещь.

⊙ КАК СЧИТАЕТСЯ Δ НА КЛЕТКУ. Тот же закон, что у `flow`, но не свёрнутый по полю: сдвиг
поворачивает фазу клетки на `k·(δx·cosθ + δy·sinθ)`, одна ориентация даёт одну проекцию (апертура),
восемь дают две неизвестные замкнутой формой. Вес — модуль биения: слабая клетка говорит тише.
Это НЕ по-патчевый оптический поток (память 07-06: «per-patch motion шумен») — это фазовое биение
той же клетки с весом, оценщик куда лучше обусловленный.

⭐ ТРИ ЧТЕНИЯ, и первое — без всякой внешней истины:

  ⓐ ЕСТЬ ЛИ ВТОРОЕ ДВИЖЕНИЕ   расхождение Δ у СОСЕДЕЙ против того же на КОНТРОЛЕ, где движение
                         заведомо ОДНО: поле, перенесённое ИЗВЕСТНЫМ Δ (`predict`). У одного
                         движения соседи согласны предельно; второе даёт границу, на которой они
                         спорят ⇒ расхождение обязано ВЫРАСТИ против контроля.
                         ⚠⚠ ПЕРВАЯ РЕДАКЦИЯ СРАВНИВАЛА С ПЕРЕМЕШАННЫМ ПОЛЕМ — соперник, который
                         не мог выиграть: соседние клетки ПЕРЕКРЫВАЮТСЯ рецептивными полями, и
                         согласие соседей гарантировано устройством сетчатки, а не вторым
                         движением; перемешивание рушит и перекрытие тоже.
  ⓑ СКОЛЬКО УХОДИТ       доля клеток, чей Δ отстоит от глобального дальше собственного разброса.
  ⓒ ЭТО НАСТОЯЩЕЕ ДВИЖЕНИЕ?  совпадают ли уходящие клетки с ПОДВИЖНЫМИ классами мира (машины,
                         пешеходы, «dynamic») чаще случайной клетки. ⚠ Здесь мир спрашивается
                         СЛОВОМ, и это слабое место чтения — оно проверяет не «что есть вещь», а
                         «не артефакт ли уход»; вердикт рамки на нём НЕ строится.

⚠⚠ И ОДНО ОГРАНИЧЕНИЕ НАЗВАНО ДО ПРОГОНА — И СНЯТО 09-08. Перенос у поля был ПОВОРОТОМ: у хода вперёд
поток РАДИАЛЕН, однородным Δ не описывается, и на прямой «остаток» был полон не вещами, а неописанным
расширением (мерено 08-30: уходящих 35.3% на повороте = 34.3% на прямой). С 09-08 опора — ход мира,
как его читает орган (поворот лестницей ⊕ радиальный ход на клетку, `InnerEye.motion`, роадмап ③bis
закрыт); кадры по-прежнему разделены по СОБСТВЕННОМУ ПОВОРОТУ кузова (из поз записи), и оба случая
читаются порознь. ⚠ Мера ⓑ «дальше 2× медианы» — статистика формы распределения, слепа по построению
(`inner_eye_probe` ⓓ судит уход величиной шага, μ > ½).

Запуск: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/second_motion_probe.py
        SMP_PAIRS=120 — сколько пар кадров взять
"""
from __future__ import annotations

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")

from adapters.eye import Eye, _torch, focal_px                             # noqa: E402
from adapters.inner_eye import InnerEye, _LADDER                           # noqa: E402
from utils.recording import POSE_COLS, FRAME_DT                            # noqa: E402

REC = os.path.join(_ROOT, "media", "carla_full")
FOV = 90.0
# CARLA-теги, которые МОГУТ ехать сами. Мир называет их сам — мы их не выбираем по исходу.
MOVABLE = {12, 13, 14, 15, 16, 17, 18, 19, 21}


def cell_shift(fld: InnerEye, z) -> tuple:
    """Δ НА КАЖДУЮ КЛЕТКУ — тот же взвешенный МНК, что у `flow`, но без свёртки по полю."""
    b = np.asarray(z) * np.conj(fld.V.cpu().numpy())                  # поле живёт на устройстве — чтение домой
    amp, ph = np.abs(b), np.angle(b)
    k = fld._k()[:, None, None]                                  # несущая клетки — π/σ, как у органа (09-02)
    a1 = np.broadcast_to(k * np.cos(fld._theta), b.shape)
    a2 = np.broadcast_to(-k * np.sin(fld._theta), b.shape)      # знак по y — закон `flow`, поле считает y вверх
    s11 = (amp * a1 * a1).sum(2); s12 = (amp * a1 * a2).sum(2); s22 = (amp * a2 * a2).sum(2)
    t1 = (amp * a1 * ph).sum(2); t2 = (amp * a2 * ph).sum(2)
    det = s11 * s22 - s12 * s12
    ok = np.abs(det) > 1e-12
    dx = np.where(ok, (t1 * s22 - t2 * s12) / np.where(ok, det, 1.0), np.nan)
    dy = np.where(ok, (t2 * s11 - t1 * s12) / np.where(ok, det, 1.0), np.nan)
    return dx, dy, amp.mean(2)


def motion(fld: InnerEye, s) -> tuple:
    """Ход мира, как его читает орган (`InnerEye._motion`: окно у прошлого поворота ⊕ лестница ⊕ радиальный ход) — там,
    где живёт поле, → (поворот (2,), радиальный ход (RINGS, SPOKES)) домой."""
    torch, dev = _torch()
    z, _seen, _disp = fld._sight_t(s)
    lo, hi = _LADDER[0]
    w = fld._window_grid(np.asarray(s.seen, dtype=bool)[lo:hi].any(axis=1))
    rot, delta = fld._motion(z, torch.as_tensor(fld._rot, dtype=torch.float64, device=dev), 0.0, w)
    return rot.cpu().numpy(), delta.cpu().numpy()


def _pairs(d, idx_a, idx_b):
    """Медиана расхождения Δ по названным парам клеток."""
    return np.abs(d[idx_a] - d[idx_b])


def main() -> int:
    if not os.path.exists(os.path.join(REC, "semantic.npy")):
        print(f"  [SKIP] нет записи {REC}")
        return 1
    n_pairs = int(os.environ.get("SMP_PAIRS", "120"))
    F = np.load(os.path.join(REC, "frames.npy"), mmap_mode="r")
    S = np.load(os.path.join(REC, "semantic.npy"), mmap_mode="r")
    P = np.load(os.path.join(REC, "poses.npy"))
    ci = {c: i for i, c in enumerate(POSE_COLS)}
    yaw = np.unwrap(np.radians(P[:, ci["yaw"]]))
    turn = np.abs(np.gradient(yaw) / FRAME_DT)              # своя угловая скорость, рад/с
    bar = float(np.median(turn))

    eye = Eye()
    H, W = F.shape[1], F.shape[2]
    foc = focal_px(FOV, W)
    step = max(1, (len(F) - 1) // n_pairs)
    rows, fld_of = {"поворот": [], "прямая": []}, {}
    for i in range(0, min(len(F) - 1, step * n_pairs), step):
        fld = InnerEye(eye)
        s0 = eye.look(np.asarray(F[i]), fov_deg=FOV)
        fld.step(s0, turn=(0.0, 0.0))
        s1 = eye.look(np.asarray(F[i + 1]), fov_deg=FOV)
        # ⊙ С 09-08 опора — ход мира, КАК ЕГО ЧИТАЕТ ОРГАН: поворот лестницей ⊕ радиальный ход на
        #   клетку (③bis). Прежде опорой был один глобальный Δ, и «уход» мерил непригодность модели
        #   (35.3% на повороте = 34.3% на прямой), а не второе движение.
        rot, rdelta = motion(fld, s1)
        gdx = rot[0] + rdelta * np.cos(fld._alpha)[None, :]
        gdy = rot[1] + rdelta * np.sin(fld._alpha)[None, :]
        dx, dy, w = cell_shift(fld, np.asarray(s1.z))
        seen = np.asarray(s1.seen, dtype=bool) & np.isfinite(dx) & np.isfinite(dy)
        if seen.sum() < 50:
            continue
        fld_of[i] = fld
        rows["поворот" if turn[i] >= bar else "прямая"].append((dx, dy, w, seen, gdx, gdy, i, rot, rdelta))

    ecc = np.asarray(eye.ecc_of(), dtype=float)
    alp = np.asarray(eye._alpha, dtype=float)
    rng = np.random.default_rng(7)
    print("=" * 78)
    print(f"ВТОРОЕ ДВИЖЕНИЕ В ОСТАТКЕ — {sum(len(v) for v in rows.values())} пар кадров, "
          f"порог поворота {np.degrees(bar):.2f}°/с (медиана своей угловой скорости)")
    for tag, batch in rows.items():
        if len(batch) < 5:
            print(f"\n{tag}: пар мало ({len(batch)})")
            continue
        nb, ctl, rnd, away = [], [], [], []
        n_far_mov = n_far = n_all_mov = n_all = 0
        for dx, dy, w, seen, gdx, gdy, i, rot, rdelta in batch:
            R, Sp = dx.shape
            m = seen
            # ⓐ СОСЕДИ — та же клетка и следующая спица (сетчатка замкнута по кругу)
            m2 = m & np.roll(m, -1, axis=1)
            if m2.any():
                nb.append(np.median(np.hypot(dx - np.roll(dx, -1, 1), dy - np.roll(dy, -1, 1))[m2]))
            idx = np.argwhere(m)
            if len(idx) > 20:
                a = idx[rng.integers(0, len(idx), 400)]
                b = idx[rng.integers(0, len(idx), 400)]
                rnd.append(np.median(np.hypot(dx[a[:, 0], a[:, 1]] - dx[b[:, 0], b[:, 1]],
                                              dy[a[:, 0], a[:, 1]] - dy[b[:, 0], b[:, 1]])))
                # ⊙ СОПЕРНИК: то же поле, перемешанное по клеткам — распределение Δ то же,
                #   соседство разрушено. Если структуры нет, соседи не отличатся от него.
            # ⓑ КТО УХОДИТ ОТ ГЛОБАЛЬНОГО — дальше собственного разброса поля
            dev = np.hypot(dx - gdx, dy - gdy)
            sp = float(np.median(dev[m])) or 1e-9
            far = m & (dev > 2.0 * sp)
            away.append(float(far.sum()) / float(m.sum()))
            # ⊙ КОНТРОЛЬ: то же поле, перенесённое ИЗВЕСТНЫМ Δ — движение ровно одно, перекрытие
            #   рецептивных полей то же. Чем реальная пара его превысит, то и есть второе движение.
            torch, dev = _torch()
            moved = fld_of[i]._transport(fld_of[i].V, torch.as_tensor(rot, device=dev), torch.as_tensor(rdelta, device=dev))
            cdx, cdy, _cw = cell_shift(fld_of[i], moved.cpu().numpy())
            cm = m & np.isfinite(cdx) & np.isfinite(cdy)
            cm2 = cm & np.roll(cm, -1, axis=1)
            if cm2.any():
                ctl.append(np.median(np.hypot(cdx - np.roll(cdx, -1, 1),
                                              cdy - np.roll(cdy, -1, 1))[cm2]))
            # ⓒ ЛОЖАТСЯ ЛИ УХОДЯЩИЕ НА ПОДВИЖНОЕ (мир называет сам)
            sem = np.asarray(S[i + 1])
            cx = (W * 0.5 + foc * np.tan(ecc[:, None] * np.cos(alp)[None, :])).astype(int)
            cy = (H * 0.5 - foc * np.tan(ecc[:, None] * np.sin(alp)[None, :])).astype(int)
            good = (cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)
            lab = np.zeros(dx.shape, dtype=int)
            lab[good] = sem[cy[good], cx[good]]
            mov = np.isin(lab, list(MOVABLE))
            # ⊙ ДОЛЯ, А НЕ ГОЛОСОВАНИЕ ПО КАДРАМ: спрашивается P(подвижное | ушла) против
            #   P(подвижное | видна) на всей выборке клеток — по-кадровое «чаще/реже» выбрасывает
            #   величину и меряет знак шума.
            n_far_mov += int((far & mov).sum()); n_far += int(far.sum())
            n_all_mov += int((m & mov).sum()); n_all += int(m.sum())
        print(f"\n{tag} ({len(batch)} пар)")
        _nb, _ct, _rd = np.median(nb), np.median(ctl), np.median(rnd)
        print(f"  ⓐ расхождение Δ у СОСЕДЕЙ, живая пара    {_nb:.4f}")
        print(f"     то же при ОДНОМ известном движении    {_ct:.4f}   ⇐ контроль")
        print(f"     то же у СЛУЧАЙНЫХ пар                 {_rd:.4f}   ⇐ потолок")
        print(f"     ⇒ второе движение: "
              f"{'ДА' if _nb > 1.5 * _ct else '⊗ НЕТ — соседей объясняет перекрытие полей'}"
              f"   живое/контроль {_nb / max(_ct, 1e-9):.2f} · потолок/контроль {_rd / max(_ct, 1e-9):.2f}")
        print(f"  ⓑ клеток, УХОДЯЩИХ от хода мира по органу {100 * np.median(away):.1f}%   "
              f"⚠ мера формы (2× медианы) — слепа, см. `inner_eye_probe` ⓓ")
        if n_far and n_all:
            _p, _q = n_far_mov / n_far, n_all_mov / n_all
            print(f"  ⓒ P(подвижное | ушла) {100 * _p:.2f}%  против  P(подвижное | видна) "
                  f"{100 * _q:.2f}%   ⇒ {'ДА' if _p > 1.3 * _q else '⊗ НЕТ'}"
                  f"   отношение {_p / max(_q, 1e-9):.2f}, ушедших клеток {n_far}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
