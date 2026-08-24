"""prior_carry_probe — ② ЧИТАЕТ ЛИ ОРГАН ВТОРУЮ МОДУ и ③ ПЕРЕЖИВАЕТ ЛИ ПРИОР ОДИН КАДР ХОДА.

⊗⊗⊗⊗ ЗАЧЕМ ОБА СРАЗУ. Они делят одну машинерию — перенос состояния с кадра `t` на `t+1` по
ИЗВЕСТНОМУ ходу, — и без обоих предыдущие два замера остаются планом на бумаге:
· геометрия сказала, что моды расходятся на 2.85 px при шуме 0.169 (окно 89.7%);
· доля бимодальных сказала, что на грубой октаве это четверть-треть клеток, а не транзиент.
Оба замера — про СИГНАЛ. Здесь спрашивается, доходит ли он до органа.

## ③ ПОТОЛОК ПЕРЕНОСА (и почему это не то же, что «приор уезжает»)

Петля V13 записана так: «приор фазы есть собственный прошлый выход ⇒ уезжает, не оставляя следа».
Но это утверждение про НАШ приор. Здесь спрашивается ПОТОЛОК: если бы приор был ИДЕАЛЕН (истинная
дальность мира) и ход ИЗВЕСТЕН точно (позы записи), сколько бы он всё равно терял за один кадр?
Остаток здесь есть то, что не переносится НИКАКИМ приором: вскрытая окклюзия, чужое движение,
пере-выборка. ⇒ Если потолок сам по себе велик — прослеживание невозможно в принципе, и §4 «одного
поля» мёртв независимо от органа. Если мал — дрейф нашего приора есть вина ОРГАНА, а не физики.

## ② ЧТО ПОКУПАЕТ ВТОРАЯ МОДА, МЕРЕНО МЕТРИКОЙ САМОГО ОРГАНА

Кадр `t` переносится на `t+1` ДВАЖДЫ:
    A — по ИСТИННОЙ поклеточной дальности (там, где две поверхности, у каждой своя)
    B — по ОДНОЙ дальности на след (что и делает унимодальный канал: смешал и померил одно)
и обе сравниваются с настоящим кадром `t+1` через `agree` — нормированную корреляцию, ту самую,
которой живёт примитив (`vision-primitive.ru.md` §2).
⇒ A ≫ B на обрыве значит: вторая мода несёт то, что орган СПОСОБЕН прочесть своей же мерой.
⇒ A ≈ B значит: моды в картинке неразличимы, и разведение остаётся геометрией без потребителя.

⚠ ЭТО ВЕРХНЯЯ ОЦЕНКА, И ОНА ОБЪЯВЛЕНА: рука A знает истину мира. Она отвечает на «есть ли что
читать», а не «прочтёт ли нынешний канал». Отрицательный ответ здесь закрывает путь, положительный
его не открывает — открывает следующий замер, на самом канале.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/prior_carry_probe.py
"""
from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, r"C:\git\Baddle")

import numpy as np  # noqa: E402
from scipy.ndimage import map_coordinates, maximum_filter, uniform_filter  # noqa: E402

SET = os.environ.get("RT_SET", "carla_drive_route")
PER_LAP = int(os.environ.get("PER_LAP", 30))
Z_LO, Z_HI = 3.0, 40.0
PATCH = 21          # окно, на котором считается `agree` — след тонкой октавы
#: ⊙ Полосы РАСХОЖДЕНИЯ ДВУХ РУК, px: где перенос по двум модам и по одной предсказывают
#: разное. Ниже пикселя руки говорят одно, и сравнивать там нечего.
SPLIT_BANDS = [(0.0, 1.0), (1.0, 3.0), (3.0, 8.0), (8.0, 1e9)]
FOOT = 41           # след ГРУБОЙ октавы (2σ = 20 px) — по нему смешивается рука B


def _agree_local(a: np.ndarray, b: np.ndarray, win: int) -> np.ndarray:
    """Нормированная корреляция в скользящем окне — та же мера, что у примитива."""
    ma, mb = uniform_filter(a, win), uniform_filter(b, win)
    va = np.maximum(uniform_filter(a * a, win) - ma * ma, 0.0)
    vb = np.maximum(uniform_filter(b * b, win) - mb * mb, 0.0)
    cov = uniform_filter(a * b, win) - ma * mb
    return cov / np.maximum(np.sqrt(va * vb), 1e-6)


def main() -> int:
    from utils.recording import Recording, POSE_COLS
    from process.video import PHASE_NOISE_RAD
    from process.carla_host import focal_w_frac, CARLA_BASELINE_M

    rec = Recording(SET)
    P = rec.poses[:rec.n]
    xi, yi = POSE_COLS.index("x"), POSE_COLS.index("y")
    yaw_i, lap_i = POSE_COLS.index("yaw"), POSE_COLS.index("lap")
    law = rec.law_at(0)
    H, W = int(rec.frames.shape[1]), int(rec.frames.shape[2])
    f_px = focal_w_frac(float(law["fov_deg"])) * W
    B = float(law.get("baseline", CARLA_BASELINE_M))
    sigma = PHASE_NOISE_RAD * f_px
    cx, cy = 0.5 * W, 0.5 * H
    uu, vv = np.meshgrid(np.arange(W) - cx, np.arange(H) - cy)

    laps = P[:, lap_i].astype(int)
    order: list[int] = []
    for lp in sorted(set(laps.tolist())):
        order.extend(np.flatnonzero(laps == lp)[1:PER_LAP + 1].tolist())

    res_all, res_edge, res_flat = [], [], []
    SPL = {b: ([], []) for b in SPLIT_BANDS}
    agA_e, agB_e, agA_f, agB_f = [], [], [], []
    n_ok = n_tot = 0

    for i in order:
        j = i - 1
        if j < 0 or laps[j] != laps[i]:
            continue
        z1 = np.asarray(rec.metres(i), float)          # кадр t+1
        z0 = np.asarray(rec.metres(j), float)          # кадр t
        g1 = np.isfinite(z1) & (z1 > Z_LO) & (z1 < Z_HI)
        if g1.sum() < 1000:
            continue
        # ⊙ ХОД ИЗ ПОЗ МИРА, в систему КАМЕРЫ: z вперёд, x вправо, поворот вокруг вертикали.
        dx, dy = float(P[i, xi] - P[j, xi]), float(P[i, yi] - P[j, yi])
        yaw0, yaw1 = math.radians(float(P[j, yaw_i])), math.radians(float(P[i, yaw_i]))
        Tz = dx * math.cos(yaw0) + dy * math.sin(yaw0)
        Tx = -dx * math.sin(yaw0) + dy * math.cos(yaw0)
        dpsi = math.atan2(math.sin(yaw1 - yaw0), math.cos(yaw1 - yaw0))
        # ⊙ ОБРАТНЫЙ ПЕРЕНОС: для каждого пикселя кадра t+1 ищем, ОТКУДА он пришёл в кадре t.
        # Точка камеры t+1 → мировая → камера t. Истинная дальность даёт третью координату.
        Xc = uu * z1 / f_px
        Zc = z1
        c, s = math.cos(dpsi), math.sin(dpsi)
        X0 = c * Xc + s * Zc + Tx
        Z0 = -s * Xc + c * Zc + Tz
        Y0 = vv * z1 / f_px
        ok = g1 & (Z0 > Z_LO)
        u0 = np.where(ok, f_px * X0 / np.maximum(Z0, 1e-6) + cx, -1.0)
        v0 = np.where(ok, f_px * Y0 / np.maximum(Z0, 1e-6) + cy, -1.0)
        inb = ok & (u0 >= 1) & (u0 < W - 2) & (v0 >= 1) & (v0 < H - 2)
        if inb.sum() < 1000:
            continue
        coords = np.stack([np.clip(v0, 0, H - 1), np.clip(u0, 0, W - 1)])

        # ── ③ ⊗⊗ ЧТО ЗДЕСЬ НА САМОМ ДЕЛЕ МЕРЯЕТСЯ, И ПОЧЕМУ НЕ ТО, ЧТО ОБЪЯВЛЯЛОСЬ.
        # Первая редакция звала это «потолком переноса», но `d_pred` выводится из `Z0`, а `Z0`
        # посчитан из `z1` — из истины ТОГО ЖЕ кадра. При точном ходе и точном соответствии
        # перенос идеального приора точен ПО ПОСТРОЕНИЮ, и мерить в нём нечего.
        # ⇒ ПОТОЛОК есть доля клеток, которым вообще ЕСТЬ ОТКУДА прийти, то есть 1 − окклюзия.
        # ⇒ А эта величина — насколько диспаритет ТОЧКИ МЕНЯЕТСЯ за кадр, то есть насколько
        #   ошибётся приор, который НЕ обновили ходом. Это тоже нужное число, но другое, и
        #   называется теперь своим именем.
        z_src = map_coordinates(np.nan_to_num(z0, nan=0.0), coords, order=1, mode="nearest")
        d_pred = f_px * B / np.maximum(Z0, 1e-6)
        d_true = f_px * B / np.maximum(z1, 1e-6)
        # ⚠ Расхождение источника с переносом означает ОККЛЮЗИЮ: точка пришла не оттуда.
        occl = np.abs(z_src - Z0) > 0.15 * np.maximum(Z0, 1e-6)
        r = np.abs(d_pred - d_true)
        m = inb & np.isfinite(r) & ~occl
        n_tot += int(inb.sum()); n_ok += int(m.sum())

        # ── обрыв на t+1, в единице канала
        jx = np.abs(np.diff(d_true, axis=1)); jy = np.abs(np.diff(d_true, axis=0))
        jump = np.zeros_like(d_true)
        jump[:, :-1] = np.fmax(jump[:, :-1], np.nan_to_num(jx))
        jump[:, 1:] = np.fmax(jump[:, 1:], np.nan_to_num(jx))
        jump[:-1, :] = np.fmax(jump[:-1, :], np.nan_to_num(jy))
        jump[1:, :] = np.fmax(jump[1:, :], np.nan_to_num(jy))
        edge = maximum_filter((jump > 3.0 * sigma).astype(np.uint8), size=FOOT) > 0
        res_all.append(r[m]); res_edge.append(r[m & edge]); res_flat.append(r[m & ~edge])

        # ── ② ДВЕ РУКИ ПЕРЕНОСА КАРТИНКИ, судимые `agree`
        # ⊗⊗⊗⊗ ПЕРЕНОС ТОЛЬКО ВПЕРЁД, С z-БУФЕРОМ. Первая редакция тянула ОБРАТНО
        # (`map_coordinates` по координатам источника), и на обрыве такая карта СКЛАДЫВАЕТСЯ:
        # несколько пикселей `t+1` тянут из одного пикселя `t`, а из закрытой области тянут мусор.
        # Локальная корреляция в окне 21 px это рвёт — и рука с ИСТИННОЙ поклеточной глубиной
        # выходила ХУЖЕ сглаженной (−0.058 на обрыве), то есть прибор давал уверенный
        # ЛОЖНО-ОТРИЦАТЕЛЬНЫЙ ответ ровно на том вопросе, ради которого построен.
        # ⊙ Вперёд со сравнением по глубине складок не имеет по построению: ближний выигрывает.
        im1 = np.asarray(rec.frames[i], float).mean(axis=2)
        im0 = np.asarray(rec.frames[j], float).mean(axis=2)
        g0 = np.isfinite(z0) & (z0 > Z_LO) & (z0 < Z_HI)
        z_flat0 = uniform_filter(np.where(g0, z0, 0.0), FOOT) / np.maximum(
            uniform_filter(g0.astype(float), FOOT), 1e-6)

        def _fwd(zsrc, payload=None):
            """Кадр t → t+1 рассеиванием с z-буфером: ближний закрывает дальнего."""
            Xs, Ys, Zs = uu * zsrc / f_px, vv * zsrc / f_px, zsrc
            Xn = c * Xs - s * Zs - (c * Tx - s * Tz)
            Zn = s * Xs + c * Zs - (s * Tx + c * Tz)
            good = g0 & (Zn > Z_LO) & np.isfinite(Zn)
            un = np.rint(f_px * Xn / np.maximum(Zn, 1e-6) + cx)
            vn = np.rint(f_px * Ys / np.maximum(Zn, 1e-6) + cy)
            good &= (un >= 0) & (un < W) & (vn >= 0) & (vn < H)
            idx = (vn.astype(np.int64) * W + un.astype(np.int64))[good]
            dep = Zn[good]
            val = (im0 if payload is None else payload)[good]
            # ⊙ ближний побеждает: сортируем по (адрес, дальность) и берём ПЕРВОГО в каждом адресе
            o = np.lexsort((dep, idx)); idx, val = idx[o], val[o]
            first = np.ones(idx.size, bool); first[1:] = idx[1:] != idx[:-1]
            out = np.full(H * W, np.nan); out[idx[first]] = val[first]
            return out.reshape(H, W)

        # ⊗⊗ И ВТОРАЯ БОЛЕЗНЬ ПРИБОРА: рассеивание вперёд оставляет ДЫРЫ (мир расширяется при
        # езде — при 0.55 м хода и 3 м дальности это 22% площади), а нули в дырах втягиваются
        # окном 21 px и рушат корреляцию ОБЕИМ рукам: `agree` выходил 0.22 там, где перенос идёт
        # по ИСТИННОЙ глубине и ИСТИННОМУ ходу и обязан быть около единицы.
        # ⇒ дыры заполняются НОРМИРОВАННОЙ СВЁРТКОЙ (значение делится на плотность), и клетка
        # судится только там, где плотность высока У ОБЕИХ.
        def _fill(a):
            v = np.isfinite(a).astype(float)
            num = uniform_filter(np.nan_to_num(a) * v, 3)
            den = uniform_filter(v, 3)
            out = np.where(np.isfinite(a), a, np.where(den > 0.2, num / np.maximum(den, 1e-6), 0.0))
            return out, uniform_filter(v, PATCH)

        wA, dA = _fill(_fwd(z0))
        wB, dB = _fill(_fwd(z_flat0))
        aA = _agree_local(wA, im1, PATCH)
        aB = _agree_local(wB, im1, PATCH)
        # ⊗⊗⊗⊗ И ТРЕТЬЯ БОЛЕЗНЬ — РАЗБАВЛЕНИЕ. Маска обрыва раздута на след ГРУБОЙ октавы (41 px),
        # а две руки расходятся только у самой границы: почти все клетки «на обрыве» получают от
        # обеих рук ОДНО И ТО ЖЕ, и выигрыш делится на них поровну. Нужна стратификация по тому,
        # где руки реально предсказывают РАЗНОЕ — по расхождению самого переноса, в пикселях.
        _Xs, _Ys, _Zs = uu * z0 / f_px, vv * z0 / f_px, z0
        _Xf, _Yf, _Zf = uu * z_flat0 / f_px, vv * z_flat0 / f_px, z_flat0
        def _proj(X, Y, Z):
            Xn = c * X - s * Z - (c * Tx - s * Tz)
            Zn = s * X + c * Z - (s * Tx + c * Tz)
            return f_px * Xn / np.maximum(Zn, 1e-6), f_px * Y / np.maximum(Zn, 1e-6)
        _uA, _vA = _proj(_Xs, _Ys, _Zs)
        _uB, _vB = _proj(_Xf, _Yf, _Zf)
        split0 = np.hypot(_uA - _uB, _vA - _vB)
        split, _ = _fill(_fwd(z0, payload=split0))
        mm = m & (dA > 0.85) & (dB > 0.85) & np.isfinite(aA) & np.isfinite(aB)
        for _lo, _hi in SPLIT_BANDS:
            _sb = mm & (split >= _lo) & (split < _hi)
            SPL[(_lo, _hi)][0].append(aA[_sb]); SPL[(_lo, _hi)][1].append(aB[_sb])
        agA_e.append(aA[mm & edge]); agB_e.append(aB[mm & edge])
        agA_f.append(aA[mm & ~edge]); agB_f.append(aB[mm & ~edge])

    if not res_all:
        print("  ⊘ кадров не набралось"); return 1
    ra, re_, rf = (np.concatenate(x) for x in (res_all, res_edge, res_flat))
    print(f"\n  {SET} · f {f_px:.0f} px · база {B} м · σ канала {sigma:.3f} px · кадров {len(order)}")
    print(f"  перенос попал в кадр у {n_tot} клеток, из них БЕЗ ОККЛЮЗИИ {n_ok} = {n_ok/max(n_tot,1):.1%}")
    print("\n③ ПОТОЛОК ПЕРЕНОСА — остаток идеального приора за ОДИН кадр, px диспаритета")
    for nm, x in (("везде", ra), ("НА ОБРЫВЕ", re_), ("вне обрыва", rf)):
        if x.size < 100:
            print(f"   {nm:<12} — мало клеток"); continue
        print(f"   {nm:<12} медиана {np.median(x):7.3f} · p90 {np.percentile(x,90):7.3f}"
              f" · доля > σ {np.mean(x > sigma):6.1%} · > 3σ {np.mean(x > 3*sigma):6.1%}")
    print("\n② ЧТО ПОКУПАЕТ ВТОРАЯ МОДА — `agree` переноса против настоящего кадра")
    for nm, A, Bb in (("НА ОБРЫВЕ", agA_e, agB_e), ("вне обрыва", agA_f, agB_f)):
        A, Bb = np.concatenate(A), np.concatenate(Bb)
        if A.size < 100:
            print(f"   {nm:<12} — мало клеток"); continue
        print(f"   {nm:<12} A поклеточная {np.median(A):+.4f} · B одна на след {np.median(Bb):+.4f}"
              f" · выигрыш {np.median(A) - np.median(Bb):+.4f}"
              f" · A лучше в {np.mean(A > Bb):5.1%} клеток")
    print("\n②bis ТО ЖЕ, НО ТАМ, ГДЕ РУКИ РЕАЛЬНО РАСХОДЯТСЯ (полоса расхождения переноса)")
    for lo, hi in SPLIT_BANDS:
        A, Bb = SPL[(lo, hi)]
        A = np.concatenate(A) if A else np.array([])
        Bb = np.concatenate(Bb) if Bb else np.array([])
        if A.size < 500:
            print(f"   {lo:4.1f}-{hi:<6.1f} px  — мало клеток ({A.size})"); continue
        print(f"   {lo:4.1f}-{hi:<6.1f} px  клеток {A.size:>9}  A {np.median(A):+.4f}  B {np.median(Bb):+.4f}"
              f"  выигрыш {np.median(A)-np.median(Bb):+.4f}  A лучше в {np.mean(A>Bb):5.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
