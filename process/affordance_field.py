"""Ядро волны: шаг Гюйгенса по показателю преломления среды. Носитель КОМПЛЕКСНЫЙ.

Сетка ему безразлична — нужны только `x[y]` и `z[y]` в высотах глаза. Отсюда тень за препятствием
получается сама, а не рисуется. Законы — `docs/affordance-field.md`.
"""
from __future__ import annotations

import numpy as np

BIG = 1e9
_GATE_K = 2.0          # own-distribution outlier gate (same shape the vision episodes use)
NZ, NX = 32, 64        # cells: forward (world u) × lateral (road half-widths)
NB = 8                 # the HELD picture's TAIL behind the bumper (2u): the world slides backward
#                        through the grid as I advance — «часть уходит назад, настолько
NZH = NZ + NB

Z_MAX = 40.0           # горизонт сетки, высот глаза (≈60 м при камере 1.5 м — тот же, что у канала)
X_MAX = 5.5            # боковое окно: проезжая часть (три полосы ≈ 10.5 м) ⊕ обочина по 3 м с каждой
_CZ, _CX = Z_MAX / NZ, 2.0 * X_MAX / NX
R_MIN = 6.0            # the body's minimum turning radius in EYE-HEIGHTS (≈9 м) — the NONHOLONOMIC bound: a


# ⊙ Мораль, уже записанная и подтверждённая третий раз за день: **переезд не закончен, пока кто-то

def _softmin(a, b, eps):
    """`min(a,b)` при eps ≤ 0 и −ε·ln(e^{−a/ε}+e^{−b/ε}) иначе. Устойчиво: вынесен минимум."""
    if eps <= 0.0:
        return np.minimum(a, b)
    m = np.minimum(a, b)
    return m - eps * np.log1p(np.exp(-np.abs(a - b) / eps))


def _lateral(v, c, eps=0.0):
    """РАСПРОСТРАНЕНИЕ ВДОЛЬ СТРОКИ — одно выражение на обе алгебры, точное, одной векторной
    операцией."""
    fw = v.shape[0]
    p = np.concatenate(([0.0], np.cumsum(0.5 * (c[:-1] + c[1:]))))
    l2r = np.empty(fw); l2r[0] = BIG
    r2l = np.empty(fw); r2l[-1] = BIG
    if eps <= 0.0:
        l2r[1:] = np.minimum.accumulate(v - p)[:-1] + p[1:]
        _r = np.minimum.accumulate((v + p)[::-1])[::-1]
        r2l[:-1] = _r[1:] - p[:-1]
        return _softmin(v, _softmin(l2r, r2l, eps), eps)
    _f = np.logaddexp.accumulate((p - v) / eps)
    l2r[1:] = p[1:] - eps * _f[:-1]
    _b = np.logaddexp.accumulate(((-p - v) / eps)[::-1])[::-1]
    r2l[:-1] = -p[:-1] - eps * _b[1:]
    out = _softmin(v, _softmin(l2r, r2l, eps), eps)
    _t0 = -eps * np.log(np.sum(np.exp(-(v - v.min()) / eps)) + 1e-300) + v.min()
    _t1 = -eps * np.log(np.sum(np.exp(-(out - out.min()) / eps)) + 1e-300) + out.min()
    return out + (_t0 - _t1)


def wave_field(x, z, absorb, src_mask, src_amp=None, k=1.0, n=None, dz_min=0.0, down=True):
    """ВОЛНА ШАГОМ ГЮЙГЕНСА — примитив ④ `superpose` на пространственной связности, без
    приближений."""
    h, w = absorb.shape
    psi = np.zeros((h, w), dtype=complex)
    nn = np.ones((h, w)) if n is None else np.asarray(n, dtype=float)
    seed = (np.ones((h, w), dtype=complex) if src_amp is None
            else np.asarray(src_amp, dtype=complex))
    psi[src_mask] = seed[src_mask]
    x = np.asarray(x, dtype=float)
    z = np.asarray(z, dtype=float)
    ab = np.asarray(absorb, dtype=float)
    rows = list(range(h)) if down else list(range(h - 1, -1, -1))
    norm = np.sqrt(k / (2.0 * np.pi * 1j))
    done = []                                  # уже посчитанные строки, в порядке распространения
    for y in rows:
        if done:
            _p = done[-1]
            for _q in reversed(done):
                if abs(float(z[y] - z[_q])) >= dz_min:
                    _p = _q
                    break
            dz = abs(float(z[y] - z[_p]))
            if dz > 1e-12:
                dx = x[y][:, None] - x[_p][None, :]
                r = np.sqrt(dz * dz + dx * dx)
                xp = x[_p]
                dxp = np.gradient(xp) if xp.size > 2 else np.full(xp.shape, 1.0)
                kk = k * nn[y][:, None]
                g = norm * np.exp(1j * kk * r) / np.sqrt(r) * (dz / r) * np.abs(dxp)[None, :]
                _lo, _hi = (min(_p, y) + 1), max(_p, y)
                _mid = ab[_lo:_hi].sum(axis=0) if _hi > _lo else 0.0
                psi[y, :] = psi[y, :] + (g @ psi[_p, :]) * np.exp(-_mid)
        psi[y, :] = psi[y, :] * np.exp(-ab[y, :])
        if src_mask[y].any():              # источник держит своё, а не растекается в себя
            psi[y, src_mask[y]] = seed[y, src_mask[y]]
        done.append(y)
    return psi


def cost_from_sight(sight, law, hw) -> tuple:
    """⊗⊗ ЗАМЕР, А НЕ ЦЕЛЕВАЯ ФОРМА (08-27, остановка Игоря). Ниже — CV-конвейер: дальность,
    геометрия земли и остаток вычисляются СНАРУЖИ субстрата, а решателю подаётся готовый скаляр.
    Это «телепорт для пикселей», от которого зрение уводили. Держится ради ОДНОГО числа — сколько
    бита лежит в геометрии (corr с дорогой +0.743), — и уйдёт вместе со второй сеткой в метрах,
    если слот глаза (полоса × сектор азимута) понесёт тот же бит сам. См. роадмап, развилка
    «есть ли у поля своя сетка мира вообще».

    ПОКЛЕТОЧНАЯ ЦЕНА ИЗ МОД ГЛАЗА. → (x, z, absorb).

    Списка вещей здесь нет и быть не может: каждая клетка сетчатки кладёт СВОЮ цену в то место,
    куда она сама смотрит. Это ПЕРЕ-ЧТЕНИЕ тех же клеток в единицах тела, а не второе представление
    мира — «прокинуть x, z объектов» было бы сегментацией-первой, которую дом уже снёс.

        z        = f·b / d                    дальность клетки из биения, в высотах глаза
        вниз     = горизонт − наклон клетки   её собственное направление
        ОТНОШЕНИЕ = z·tan(вниз)               у ПОЛА это константа (наклон против тангенса = 1)
        цена     = 1 − отношение/своя медиана опора СУБСТРАТ-ОТНОСИТЕЛЬНА, числом не объявлена

    ⭐ ОТНОШЕНИЕ, А НЕ РАЗНОСТЬ — И ЭТО МЕРЕНО. Разность `z_пол − z` дала AUC **0.2546**, ниже
    случайного: закон пола откалиброван (его `z` против истины мира 0.989), а БИЕНИЕ завышает
    дальность на **18%** (1.179), и разность двух величин одного размера в этом смещении тонет.
    Отношение масштабное смещение сокращает — пол садится на **1.005**, стоящее на 0.909, AUC
    **0.6340** против 0.4127 у голой близости (`scripts/cost_bit_probe.py`).
    ⚠ КЛИПА НЕТ, потому что клип есть БАР: с ним AUC падает 0.6340 → 0.5767. Поле получает
    СРАВНЕНИЕ, а бар ставит тот, кому нужна маска (`docs/vision-laws.md` §7).
    ⊙ Отвечают не все: диспаритет ≥ пикселя источника — предел органа, тот же, которым живёт
    `indep`. Молчащая клетка не кладёт НИЧЕГО, и это «не знаю», а не «свободно»: фронт достраивает
    распространением, для того он и фронт.

    ⚠ `hw` — форма кадра ИСТОЧНИКА `(H, W)`: горизонт и курс объявлены ДОЛЯМИ кадра, и без его высоты с
    шириной доля в угол не переводится. Выводить их из фокуса нельзя — это разные величины.
    """
    d = np.asarray(sight.disparity, dtype=float)
    seen = np.asarray(sight.seen, dtype=bool)
    f, eh = float(sight.focal_px), float(law["eye_h"])
    ca, sa = np.cos(sight.alpha), np.sin(sight.alpha)
    thx = sight.gaze[0] + np.asarray(sight.ecc, float)[:, None] * ca[None, :]
    thy = sight.gaze[1] + np.asarray(sight.ecc, float)[:, None] * sa[None, :]
    # ⊙ Ноль углов пола объявляет ИСТОЧНИК (горизонт ⊕ курс), а не середина кадра: у камеры своя
    #   посадка, и разница между этими двумя нулями мерена в 5.30° по тангажу.
    _h, _w = float(hw[0]), float(hw[1])            # форма кадра источника, пиксели
    thy_h = np.arctan((0.5 - float(law["horizon_frac"])) * _h / max(f, 1e-9))
    thx_h = np.arctan((float(law["heading_frac"]) - 0.5) * _w / max(f, 1e-9))
    down = thy_h - thy
    z = (f * float(law["baseline"]) / np.maximum(d, 1e-9)) / max(eh, 1e-9)
    ok = seen & np.isfinite(d) & (d >= 1.0) & (down > 0.01) & np.isfinite(z)
    ratio = z * np.tan(np.maximum(down, 1e-6))
    x_grid = np.linspace(-X_MAX, X_MAX, NX)
    z_grid = (np.arange(NZH) - NB + 0.5) * _CZ
    absorb = np.zeros((NZH, NX))
    if ok.any():
        ref = float(np.median(ratio[ok])) or 1.0
        cost = 1.0 - ratio / ref
        xw = z * np.tan(thx - thx_h)
        iy = np.clip(np.round(z / _CZ).astype(int) + NB, 0, NZH - 1)
        ix = np.clip(np.round((xw + X_MAX) / (2.0 * X_MAX) * (NX - 1)).astype(int), 0, NX - 1)
        n = np.zeros((NZH, NX))
        np.add.at(absorb, (iy[ok], ix[ok]), cost[ok])
        np.add.at(n, (iy[ok], ix[ok]), 1.0)
        absorb = np.where(n > 0, absorb / np.maximum(n, 1.0), 0.0)   # СРЕДНЕЕ по клеткам, не сумма
    return np.tile(x_grid, (NZH, 1)), z_grid, absorb


def _sweep(phi, cv, ch, eps=0.0):
    """One full fast-sweeping cycle: down and up passes, sequential along the sweep axis (Gauss-
    Seidel vertically), with EXACT in-row lateral propagation as one vector op."""
    fh, _fw = phi.shape
    for down in (False, True):
        rows = range(fh) if down else range(fh - 1, -1, -1)
        for y in rows:
            a = _softmin(phi[y - 1, :] if y > 0 else BIG,
                         phi[y + 1, :] if y < fh - 1 else BIG, eps)
            phi[y, :] = _lateral(_softmin(phi[y, :], a + cv[y, :], eps), ch[y, :], eps)
    return phi
