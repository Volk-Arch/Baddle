"""field_relax — ПОЛЕ, КОТОРОЕ РЕЛАКСИРУЕТ, ПРОТИВ ПОЛЯ, КОТОРОЕ ДЕТЕКТИРУЕТ.

## ⊙⊙⊙⊙ ПОВОД (Игорь 08-28)

«У нас поле 300 строк, как мы опять пришли к пикселям… нам нужен самый-самый примитив». Над полем
висит 237 строк ДЕТЕКТОРОВ: МНК-подгонка плоскостей по блокам 8×8 (`_surfaces`, 109) · связность
(`regions`, 36) · достройка низа (21) · обрыв (17) · вердикт «торчит» В ПИКСЕЛЯХ против ОБЪЯВЛЕННОЙ
плоскости (46) · `is_floor` (8). Гипотеза: всё это рождается САМО из ОДНОЙ энергии, если поле умеет
релаксировать, а связям разрешено РВАТЬСЯ.

## ⊙ ЭНЕРГИЯ — И В НЕЙ НЕТ НИ ОДНОЙ ПОДОБРАННОЙ КОНСТАНТЫ

    E(q) = Σ_клетки  ((q − d)/σ)²        ДАННЫЕ: держись измерения в единицах ЕГО ошибки
         + Σ_связи   w · (гладкость/σ)²  ГЛАДКОСТЬ: в тех же единицах
         − Σ_связи   (1 − w)             ЦЕНА РАЗРЫВА: ровно один σ-квант за сломанную связь

`w ∈ {0,1}` — рвать или гнуть, и решается это САМО: связь рвётся, когда гнуть дороже, чем сломать,
то есть когда невязка гладкости превышает СВОЮ σ. Порога снаружи нет — валютой служит σ, которой дом
и так меряет всё (закон 29 контракта). Это `line process` Гемана ⊕ слабая мембрана Блейка-Зиссермана.

## ⊙⊙ РАЗЛИЧАЮЩИЙ ОПЫТ: МЕМБРАНА ПРОТИВ ПЛАСТИНЫ

    ПОРЯДОК 1 (мембрана)  гладкость = q_i − q_j          скатывается в кусочно-ПОСТОЯННОЕ
    ПОРЯДОК 2 (пластина)  гладкость = q_{i-1} − 2q_i + q_{i+1}   скатывается в кусочно-ПЛОСКОЕ

Это НЕ вкус, и опыт решающий: **наша земля НАКЛОННАЯ** (`q` аффинна в тангенсах, у пола наклон
против тангенса РОВНО ЕДИНИЦА — закон 9 контракта). Мембрана обязана СЪЕСТЬ наклон, пластина обязана
его СОХРАНИТЬ. Если мембрана съедает — вопрос закрыт замером, а не рассуждением.

## ⊙ ПРЕ-РЕГИСТРАЦИЯ (написана ДО прогона)

  ⓪ САМОПРОВЕРКА. На сцене `plane` БЕЗ ШУМА и без дыр обе физики обязаны вернуть плоскость точно
    (невязка ~0) — если нет, сломан решатель, и остальным числам верить нельзя.
  ① НАКЛОН. `plane` с шумом: пластина держит наклон, мембрана его занижает. Если обе держат —
    различающего опыта нет и порядок надо выбирать другим.
  ② ГРАНИЦА. `step`: разрыв обязан ПЕРЕЖИТЬ релаксацию (ширина ступени не растёт), иначе связи не
    рвутся и вся затея не работает.
  ③ СКЛАДКА. `crease` (две плоскости под углом): пластина обязана удержать ИЗЛОМ, оставив обе
    половины плоскими. Мембрана этого не умеет по построению — у неё нет второго порядка.
  ④ ДЫРА. `hole`: там, где измерения нет вовсе (σ = ∞), поле обязано ДОСТРОИТЬ продолжением. Это и
    есть заполнение слепого пятна, и оно не строится отдельно — оно уже здесь.
  ⑤ КОРНСВИТ. `cornsweet`: два плато РАВНЫ, между ними — встречный градиент. Поле, которое ЗАПОЛНЯЕТ
    от границы, разведёт плато (иллюзия); поле, которое ИЗМЕРЯЕТ, оставит их равными. Это тест на
    то, что мы строим восприятие, а не измерение.

## ⚠ ЧЕГО ЭТОТ ПРИБОР НЕ ВИДИТ

  · верна ли энергия для ЖИВОГО поля — здесь синтетика с известной истиной, и это нарочно: на живом
    мире истины на клетку нет, и различить физики было бы нечем;
  · сходимость: берётся фиксированное число итераций, и оно ПЕЧАТАЕТСЯ, а не подразумевается;
  · что будет с числами тракта — это судят `honesty` ⊕ `channel_truth` ⊕ `grid_truth`.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/field_relax_probe.py
     N=200 ITERS=400   размер сетки и число итераций
"""
from __future__ import annotations

import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np

N = int(os.environ.get("N", 200))
ITERS = int(os.environ.get("ITERS", 400))
SLOPE = 1.0          # ⊙ наклон земли — ЗАКОН дома (закон 9 контракта), а не выбранное число
NOISE = 0.05         # σ измерения, в тех же единицах, что q


# ── СЦЕНЫ: у каждой ИЗВЕСТНА истина, и в этом весь смысл синтетики ──────────────────────
def scene(kind, n, rng):
    """→ (измерено, σ поклеточно, ИСТИНА). `nan` в измеренном = не измерено вовсе (σ = ∞)."""
    y = np.linspace(-1.0, 1.0, n)[:, None] * np.ones((1, n))
    x = np.ones((n, 1)) * np.linspace(-1.0, 1.0, n)[None, :]
    truth = SLOPE * y                                    # НАКЛОННАЯ земля — как у нас
    if kind == "plane":
        pass
    elif kind == "step":                                 # обрыв: половина поля поднята
        truth = truth + np.where(x > 0.0, 0.6, 0.0)
    elif kind == "crease":                               # складка: две плоскости под углом
        truth = np.where(x > 0.0, SLOPE * y + 1.2 * x, SLOPE * y - 0.4 * x)
    elif kind == "hole":
        pass                                             # дыра вырезается ниже, из ИЗМЕРЕННОГО
    elif kind == "cornsweet":
        # ⊙ ДВА ПЛАТО РАВНЫ, а между ними встречный градиент. Классический Крейк-О'Брайен-Корнсвит.
        d = np.abs(x)
        ramp = np.where(d < 0.15, np.sign(x) * (0.15 - d) / 0.15 * 0.6, 0.0)
        truth = truth + ramp
    elif kind == "object":                               # предмет, торчащий из земли
        truth = np.where((np.abs(x) < 0.25) & (np.abs(y - 0.3) < 0.25), 0.9, truth)
    else:
        raise ValueError(kind)
    sig = np.full((n, n), NOISE)
    meas = truth + rng.normal(0.0, NOISE, (n, n))
    if kind == "hole":                                   # СЛЕПОЕ ПЯТНО: измерения нет вовсе
        r = np.hypot(y, x)
        meas = np.where(r < 0.28, np.nan, meas)
        sig = np.where(r < 0.28, np.inf, sig)
    return meas, sig, truth


# ── ОДНА ОПЕРАЦИЯ: РЕЛАКСАЦИЯ, И СВЯЗЯМ РАЗРЕШЕНО РВАТЬСЯ ─────────────────────────────
def _smooth_resid(q, order):
    """НЕВЯЗКА ГЛАДКОСТИ по каждой оси. → (по строкам, по столбцам), в единицах q.
    Порядок 1 — разность соседей; порядок 2 — вторая разность (кривизна)."""
    if order == 1:
        return q[1:, :] - q[:-1, :], q[:, 1:] - q[:, :-1]
    return (q[:-2, :] - 2.0 * q[1:-1, :] + q[2:, :],
            q[:, :-2] - 2.0 * q[:, 1:-1] + q[:, 2:])


def _spread(ry, rx, order, shape):
    """РАЗНЕСТИ невязку связи обратно по клеткам — сопряжённая операция к `_smooth_resid`.
    Иначе спуск шёл бы не по градиенту энергии, а по чему-то похожему на него."""
    g = np.zeros(shape)
    if order == 1:
        g[1:, :] += ry
        g[:-1, :] -= ry
        g[:, 1:] += rx
        g[:, :-1] -= rx
    else:
        g[:-2, :] += ry
        g[1:-1, :] -= 2.0 * ry
        g[2:, :] += ry
        g[:, :-2] += rx
        g[:, 1:-1] -= 2.0 * rx
        g[:, 2:] += rx
    return g


def relax_phase(meas, sig, period, iters=ITERS):
    """ПОЛЕ КАК КОМПЛЕКСНАЯ ВЕЛИЧИНА: `z = a·e^(iφ)`, амплитуда есть ТОЧНОСТЬ, фаза есть ВЕЛИЧИНА.

    ⭐⭐⭐⭐⭐ ЗАЧЕМ МНИМАЯ ЧАСТЬ: она УБИРАЕТ ПОРОГ. У вещественного поля границу приходится
    объявлять баром — я вывел его как `k = √(2·ln n)`, и это честно, но это всё же ПРАВИЛО. У
    комплексного поля согласие соседей есть длина суммы двух векторов:

        c = |z_i + z_j| / (|z_i| + |z_j|)   ∈ [0..1]

    Совпали по фазе — складываются, амплитуда растёт (согласие); разошлись — гасят друг друга, и
    `c → 0`. **Граница есть место, где соседи гасятся**, и объявлять её нечем: это не решение, а
    интерференция. Той же операцией складываются и свидетели: сложение по точности, которое `SETTLE`
    делает руками через `p = 1/σ²`, у фазоров есть сложение векторов.
    ⊙ И вместо бара появляется ПЕРИОД — а он у дома не выдуман, а измерен: фаза однозначна лишь
      внутри ПОЛУВОЛНЫ (`vision-channel.md`). Период есть физика оценщика, бар был правилом.
    ⊙ Проводимость `c` — это Перона-Малик, но проводимость не выдумана функцией `g(|∇q|)`, а
      ВЫЧИСЛЕНА как согласие фазоров. Латеральное торможение Хартлайна — та же вещь."""
    d = np.asarray(meas, float)
    s = np.asarray(sig, float)
    fin = np.isfinite(d) & np.isfinite(s) & (s > 0)
    amp = np.where(fin, 1.0 / np.maximum(s, 1e-9), 0.0)      # АМПЛИТУДА ЕСТЬ ТОЧНОСТЬ
    d0 = np.where(fin, d, 0.0)
    q = d0.copy()
    for _ in range(int(iters)):
        z = amp * np.exp(1j * 2.0 * np.pi * q / period)
        cy = np.zeros_like(q)
        cx = np.zeros_like(q)
        # СОГЛАСИЕ СОСЕДЕЙ — длина суммы двух фазоров против суммы длин. Ни бара, ни решения.
        den_y = np.abs(z[1:, :]) + np.abs(z[:-1, :])
        den_x = np.abs(z[:, 1:]) + np.abs(z[:, :-1])
        gy = np.where(den_y > 0, np.abs(z[1:, :] + z[:-1, :]) / np.maximum(den_y, 1e-12), 0.0)
        gx = np.where(den_x > 0, np.abs(z[:, 1:] + z[:, :-1]) / np.maximum(den_x, 1e-12), 0.0)
        cy[1:, :] += gy
        cy[:-1, :] += gy
        cx[:, 1:] += gx
        cx[:, :-1] += gx
        # ⊙ ВТОРОЙ ПОРЯДОК ПОД ПРОВОДИМОСТЬЮ: гнём кривизну там, где согласие есть, и не гнём там,
        #   где фазоры гасятся. Ровно та же пластина, но её `w` теперь НЕПРЕРЫВЕН и вычислен.
        ry = q[:-2, :] - 2.0 * q[1:-1, :] + q[2:, :]
        rx = q[:, :-2] - 2.0 * q[:, 1:-1] + q[:, 2:]
        wy = np.minimum(np.minimum(gy[:-1, :], gy[1:, :]), 1.0)
        wx = np.minimum(np.minimum(gx[:, :-1], gx[:, 1:]), 1.0)
        ssm = float(np.median(s[np.isfinite(s)])) if np.isfinite(s).any() else NOISE
        grad = 2.0 * (amp ** 2) * (q - d0) + 2.0 * _spread(wy * ry, wx * rx, 2, q.shape) / ssm ** 2
        q = q - grad / (2.0 * float(np.max(amp ** 2) if amp.size else 1.0) + 2.0 * 64.0 / ssm ** 2)
    z = amp * np.exp(1j * 2.0 * np.pi * q / period)
    den_y = np.abs(z[1:, :]) + np.abs(z[:-1, :])
    den_x = np.abs(z[:, 1:]) + np.abs(z[:, :-1])
    coh = np.ones_like(q)
    gy = np.where(den_y > 0, np.abs(z[1:, :] + z[:-1, :]) / np.maximum(den_y, 1e-12), 1.0)
    gx = np.where(den_x > 0, np.abs(z[:, 1:] + z[:, :-1]) / np.maximum(den_x, 1e-12), 1.0)
    coh[1:, :] = np.minimum(coh[1:, :], gy)
    coh[:-1, :] = np.minimum(coh[:-1, :], gy)
    coh[:, 1:] = np.minimum(coh[:, 1:], gx)
    coh[:, :-1] = np.minimum(coh[:, :-1], gx)
    return q, coh


def relax_contrast(meas, sig, order, iters=ITERS):
    """ПОЛЕ, КОТОРОМУ ДАЛИ ТОЛЬКО КОНТРАСТ, А НЕ УРОВЕНЬ — и оно восстанавливает уровень само.

    ⭐⭐⭐⭐⭐ ПОВОД: первая редакция дала поле, которое МЕРЯЕТ, и иллюзии Корнсвита у него нет
    (плато разведены на −0.001 при истине 0.000). Причина не в энергии, а в том, ЧТО ПОЛЮ ДАЮТ:
    абсолютный уровень в каждой клетке. Сетчатка так не делает — она ДИФФЕРЕНЦИРУЕТ: наружу идёт
    контраст, а уровень ВОССТАНАВЛИВАЕТСЯ заполнением. Оттого иллюзия Крейка-О'Брайена-Корнсвита у
    человека и существует: измерена только ГРАНИЦА, всё остальное достроено.
    ⊙ И наш канал уже дифференцирующий: фаза меряет ДИСПАРИТЕТ, то есть разность, — а потом мы
      интегрируем её в абсолютную `q` ещё в пикселях и отдаём полю готовый уровень.

    Здесь член данных стои́т НА СВЯЗЯХ, а не на клетках: `(∇q − ∇d)²`. Уровень при этом свободен —
    ровно одна константа на связную область, — и её задаёт не измерение, а СВЯЗНОСТЬ."""
    d = np.asarray(meas, float)
    s = np.asarray(sig, float)
    fin = np.isfinite(d) & np.isfinite(s) & (s > 0)
    d0 = np.where(fin, d, 0.0)
    ssm = float(np.median(s[np.isfinite(s)])) if np.isfinite(s).any() else NOISE
    link_sigma = ssm * math.sqrt(2.0) * math.sqrt(2.0 * math.log(max(int(d.size), 3)))
    # ⊙ КОНТРАСТ ИЗМЕРЕН ТАМ, ГДЕ ОБА КОНЦА СВЯЗИ ИЗМЕРЕНЫ. Иначе связь молчит, и уровень там
    #   достраивается — это и есть слепое пятно.
    gy_d, gx_d = d0[1:, :] - d0[:-1, :], d0[:, 1:] - d0[:, :-1]
    oy = fin[1:, :] & fin[:-1, :]
    ox = fin[:, 1:] & fin[:, :-1]
    q = np.zeros_like(d0)
    sten = 8.0 if order == 1 else 64.0
    for _ in range(int(iters)):
        gy_q, gx_q = q[1:, :] - q[:-1, :], q[:, 1:] - q[:, :-1]
        # ⭐ СВЯЗЬ РВЁТСЯ ПО ИЗМЕРЕННОМУ КОНТРАСТУ: где он больше своей σ, там граница, и через неё
        #   заполнение не течёт. Это `Boundary Contour System` — границы ОСТАНАВЛИВАЮТ заливку.
        wy = oy & (np.abs(gy_d) <= link_sigma)
        wx = ox & (np.abs(gx_d) <= link_sigma)
        ry = np.where(wy, gy_q - gy_d, 0.0)
        rx = np.where(wx, gx_q - gx_d, 0.0)
        sy, sx = _smooth_resid(q, order)
        grad = 2.0 * _spread(ry, rx, 1, q.shape) / ssm ** 2             + 2.0 * _spread(sy, sx, order, q.shape) / ssm ** 2
        q = q - grad / (2.0 * (8.0 + sten) / ssm ** 2)
    return q, 1.0 - (wy.sum() + wx.sum()) / max(wy.size + wx.size, 1), []


def relax(meas, sig, order, iters=ITERS, breakable=True):
    """ПОЛЕ СКАТЫВАЕТСЯ. → (q, доля порванных связей, след энергии).

    ⊙ ШАГ НЕ ПОДБИРАЕТСЯ: он берётся у самого оператора — `1/(1 + 2·порядок²·число осей)` есть
      предел устойчивости явного спуска для этого шаблона. Подобранного числа в файле нет.
    ⊙ ГДЕ ИЗМЕРЕНИЯ НЕТ (σ = ∞), вес данных РОВНО НОЛЬ — клетка живёт одной гладкостью, то есть
      ДОСТРАИВАЕТСЯ соседями. Заполнение дыры не строится: оно и есть это."""
    d = np.asarray(meas, float)
    s = np.asarray(sig, float)
    wdata = np.where(np.isfinite(d) & np.isfinite(s) & (s > 0), 1.0 / np.maximum(s, 1e-9) ** 2, 0.0)
    d0 = np.where(np.isfinite(d), d, 0.0)
    q = np.where(np.isfinite(d), d, float(np.nanmedian(d)) if np.isfinite(d).any() else 0.0)
    # ⊙ ШАГ ВЫВЕДЕН ИЗ ШАБЛОНА, А НЕ ПОДОБРАН: у явного спуска он обязан быть меньше `2/L`, где
    #   `L` — наибольшее собственное число гессиана. Для разности соседей оператор `Lᵀ L` есть
    #   минус-лапласиан (макс. 8 в двумерии), для второй разности — бигармоника (макс. 64).
    sten = 8.0 if order == 1 else 64.0
    # ⊙ σ СВЯЗИ: как сильно невязка гладкости МОЖЕТ отличаться от нуля по одной только ошибке
    #   измерения. Для разности двух отсчётов это √2·σ, для второй разности — √6·σ. Числа не
    #   выбраны — это дисперсии линейной комбинации: 1+1 и 1+4+1.
    ssm = float(np.median(s[np.isfinite(s)])) if np.isfinite(s).any() else NOISE
    # ⭐ БАР РАЗРЫВА — НЕ ОДНА σ, А `k = √(2·ln n)`, И ЭТО ЗАКОН ДОМА (`retina_ops._segment`).
    #   Разность двух зашумлённых отсчётов превышает свою σ в 32% случаев ПО ЧИСТОЙ СЛУЧАЙНОСТИ —
    #   мерено первой редакцией: 34% порванных связей на ровной плоскости. `k` есть тот бар, при
    #   котором среди `n` связей ждёшь МЕНЬШЕ ОДНОГО ложного разрыва. Числа снаружи по-прежнему нет.
    _n = max(int(np.asarray(meas).size), 3)
    link_sigma = (ssm * (math.sqrt(2.0) if order == 1 else math.sqrt(6.0))
                  * math.sqrt(2.0 * math.log(_n)))
    energy = []
    broke = 0.0
    for _ in range(int(iters)):
        ry, rx = _smooth_resid(q, order)
        if breakable:
            # ⭐ СВЯЗЬ РВЁТСЯ, КОГДА ГНУТЬ ДОРОЖЕ, ЧЕМ СЛОМАТЬ — а цена излома есть ОДИН σ-квант.
            #   Сравнение идёт в единицах СВОЕЙ σ, ровно как всякое чтение у дома.
            wy = (np.abs(ry) <= link_sigma).astype(float)
            wx = (np.abs(rx) <= link_sigma).astype(float)
        else:
            wy = np.ones_like(ry)
            wx = np.ones_like(rx)
        broke = 1.0 - (wy.sum() + wx.sum()) / max(wy.size + wx.size, 1)
        grad = 2.0 * wdata * (q - d0) + 2.0 * _spread(wy * ry, wx * rx, order, q.shape) / ssm ** 2
        wmax = float(np.max(wdata)) if wdata.size and np.isfinite(wdata).any() else 0.0
        q = q - grad / (2.0 * wmax + 2.0 * sten / ssm ** 2)
        energy.append(float(np.sum(wdata * (q - d0) ** 2)
                            + (np.sum((wy * ry) ** 2) + np.sum((wx * rx) ** 2)) / ssm ** 2))
    return q, broke, energy


# ── ЗАМЕРЫ ────────────────────────────────────────────────────────────────────────────
def _slope(q):
    """НАКЛОН ПОЛЯ ПО СТРОКАМ — то, что мембрана обязана съесть, а пластина удержать."""
    y = np.linspace(-1.0, 1.0, q.shape[0])
    m = np.isfinite(q)
    prof = np.array([np.nanmean(q[i][m[i]]) if m[i].any() else np.nan for i in range(q.shape[0])])
    ok = np.isfinite(prof)
    if ok.sum() < 8:
        return float("nan")
    return float(np.polyfit(y[ok], prof[ok], 1)[0])


def _edge_width(q, n):
    """ШИРИНА СТУПЕНИ В КЛЕТКАХ — по сколько клеткам размазан разрыв в середине строки."""
    row = q[n // 2]
    g = np.abs(np.diff(row))
    if not np.isfinite(g).any() or g.max() <= 0:
        return float("nan")
    return float((g > 0.1 * g.max()).sum())


def main() -> int:
    print(__doc__.split("Run:")[0].rstrip())
    rng = np.random.default_rng(7)
    print(f"\n  сетка {N}×{N} · итераций {ITERS} · σ измерения {NOISE} · наклон земли {SLOPE}")

    print("\n  ⓪ САМОПРОВЕРКА — плоскость БЕЗ шума обязана вернуться точно")
    y = np.linspace(-1.0, 1.0, N)[:, None] * np.ones((1, N))
    clean = SLOPE * y
    for order in (1, 2):
        q, _, _ = relax(clean, np.full((N, N), NOISE), order, breakable=False)
        err = float(np.sqrt(np.mean((q - clean) ** 2)))
        mark = "[ОК]" if err < 0.02 else "[СЛОМАН]"
        print(f"      {mark} порядок {order}: СКО от истины {err:.5f}  наклон {_slope(q):.4f}")

    rows = []
    for kind in ("plane", "step", "crease", "hole", "cornsweet", "object"):
        meas, sig, truth = scene(kind, N, rng)
        line = {"сцена": kind}
        for order in (1, 2):
            q, broke, en = relax(meas, sig, order)
            err = float(np.sqrt(np.nanmean((q - truth) ** 2)))
            line[order] = (err, _slope(q), broke, en[-1] / max(en[0], 1e-9))
        rows.append((line, meas, sig, truth))

    print("\n  СЦЕНА          МЕМБРАНА (порядок 1)              ПЛАСТИНА (порядок 2)")
    print("                 СКО    наклон  рвано   E/E₀      СКО    наклон  рвано   E/E₀")
    for line, *_ in rows:
        a, b = line[1], line[2]
        print(f"  {line['сцена']:12s}  {a[0]:6.4f} {a[1]:7.4f} {a[2]*100:5.1f}% {a[3]:7.4f}   "
              f"{b[0]:6.4f} {b[1]:7.4f} {b[2]*100:5.1f}% {b[3]:7.4f}")

    print("\n  ① НАКЛОН — съедает ли мембрана наклонную землю (закон дома: 1.000)")
    ln = rows[0][0]
    print(f"      мембрана {ln[1][1]:.4f}   пластина {ln[2][1]:.4f}   истина {SLOPE:.4f}")
    print(f"      ⇒ {'РАЗЛИЧАЮТСЯ' if abs(ln[1][1] - ln[2][1]) > 0.05 else 'НЕ РАЗЛИЧАЮТСЯ — опыт не решает'}")

    print("\n  ② ГРАНИЦА — переживает ли разрыв релаксацию")
    meas, sig, truth = scene("step", N, rng)
    print(f"      в измеренном ступень шириной {_edge_width(meas, N):.0f} клеток")
    for order in (1, 2):
        q, broke, _ = relax(meas, sig, order)
        qn, _, _ = relax(meas, sig, order, breakable=False)
        print(f"      порядок {order}: со связями-рвущимися {_edge_width(q, N):.0f} клеток"
              f"   БЕЗ разрывов {_edge_width(qn, N):.0f}   порвано {broke*100:.1f}%")

    print("\n  ③ СКЛАДКА — держится ли ИЗЛОМ, оставаясь плоским с обеих сторон")
    meas, sig, truth = scene("crease", N, rng)
    for order in (1, 2):
        q, _, _ = relax(meas, sig, order)
        half = q.shape[1] // 2
        lf = float(np.polyfit(np.linspace(-1, 0, half), np.nanmean(q[:, :half], axis=0), 1)[0])
        rt = float(np.polyfit(np.linspace(0, 1, q.shape[1] - half),
                              np.nanmean(q[:, half:], axis=0), 1)[0])
        print(f"      порядок {order}: наклон слева {lf:+.3f} (истина −0.400) · "
              f"справа {rt:+.3f} (истина +1.200) · излом {abs(rt - lf):.3f} (истина 1.600)")

    print("\n  ④ ДЫРА — достраивает ли поле там, где измерения НЕТ ВОВСЕ")
    meas, sig, truth = scene("hole", N, rng)
    hole = ~np.isfinite(meas)
    print(f"      дыра {int(hole.sum())} клеток из {hole.size} ({hole.mean()*100:.1f}%)")
    for order in (1, 2):
        q, _, _ = relax(meas, sig, order)
        e = float(np.sqrt(np.mean((q[hole] - truth[hole]) ** 2)))
        print(f"      порядок {order}: СКО ВНУТРИ дыры {e:.4f}"
              f"   (σ измерения {NOISE:.3f} — меньше значит достроено лучше, чем меряется)")

    print("\n  ⑤ КОРНСВИТ — заполняет ли поле от границы (восприятие) или меряет (прибор)")
    meas, sig, truth = scene("cornsweet", N, rng)
    band = slice(N // 2 - 10, N // 2 + 10)
    for order in (1, 2):
        q, _, _ = relax(meas, sig, order)
        lo = float(np.nanmean(q[band, : N // 2 - int(0.30 * N)]))
        hi = float(np.nanmean(q[band, N // 2 + int(0.30 * N):]))
        t_lo = float(np.mean(truth[band, : N // 2 - int(0.30 * N)]))
        t_hi = float(np.mean(truth[band, N // 2 + int(0.30 * N):]))
        print(f"      порядок {order}: плато {lo:+.4f} против {hi:+.4f} → разведены на {hi-lo:+.4f}"
              f"   (в истине {t_hi-t_lo:+.4f})")
    print("      ⊙ Истина разводит плато на ~0: если поле развело ЗАМЕТНО — оно ЗАПОЛНЯЕТ, и это")
    print("        та самая иллюзия. Если оставило ~0 — поле МЕРЯЕТ, и иллюзии у нас не будет.")
    print("\n  ⑤b ТО ЖЕ ПОЛЕ, НО КОРМЛЕННОЕ КОНТРАСТОМ, А НЕ УРОВНЕМ (как сетчатка)")
    for order in (1, 2):
        q, broke, _ = relax_contrast(meas, sig, order)
        lo = float(np.nanmean(q[band, : N // 2 - int(0.30 * N)]))
        hi = float(np.nanmean(q[band, N // 2 + int(0.30 * N):]))
        print(f"      порядок {order}: плато {lo:+.4f} против {hi:+.4f} → разведены на {hi-lo:+.4f}"
              f"   порвано связей {broke*100:.1f}%")
    print("\n  ④b ДЫРА У ТОГО ЖЕ ПОЛЯ — заполняется ли слепое пятно, когда уровня не дано")
    mh, sh, th = scene("hole", N, rng)
    hole2 = ~np.isfinite(mh)
    for order in (1, 2):
        q, _, _ = relax_contrast(mh, sh, order)
        off = float(np.nanmedian(q[~hole2] - th[~hole2]))     # уровень свободен ⇒ снимается сдвиг
        e = float(np.sqrt(np.mean((q[hole2] - off - th[hole2]) ** 2)))
        print(f"      порядок {order}: СКО ВНУТРИ дыры {e:.4f}  (σ измерения {NOISE:.3f})")

    print("\n  ⑤c РАЗВЁРТКА ПО КРУТИЗНЕ УСТУПА — предсказание модели, а не одна точка")
    print("      Иллюзия обязана ПОЯВИТЬСЯ ровно тогда, когда уступ превысит бар разрыва: пока")
    print("      связь держится, поле воспроизводит скат и плато сходятся; как только рвётся —")
    print("      скат выброшен, и плато расходятся на его высоту. Порога снаружи нет.")
    print("      высота ширина  уступ/бар   плато разведены (истина 0.000)  порвано")
    for h, wdt in ((0.3, 0.15), (0.6, 0.15), (1.2, 0.15), (2.4, 0.15),
                   (0.6, 0.06), (1.2, 0.06), (2.4, 0.06), (4.8, 0.06)):
        yy = np.linspace(-1.0, 1.0, N)[:, None] * np.ones((1, N))
        xx = np.ones((N, 1)) * np.linspace(-1.0, 1.0, N)[None, :]
        dd = np.abs(xx)
        tr = SLOPE * yy + np.where(dd < wdt, np.sign(xx) * (wdt - dd) / wdt * h, 0.0)
        ms = tr + rng.normal(0.0, NOISE, (N, N))
        sg = np.full((N, N), NOISE)
        bar = NOISE * math.sqrt(6.0) * math.sqrt(2.0 * math.log(N * N))
        cusp = h / max(wdt * N / 2.0, 1.0)
        q, broke, _ = relax(ms, sg, 2)
        lo = float(np.nanmean(q[band, : N // 2 - int(0.30 * N)]))
        hi = float(np.nanmean(q[band, N // 2 + int(0.30 * N):]))
        print(f"      {h:5.1f} {wdt:6.2f} {cusp/bar:9.2f} {hi-lo:+22.4f} {broke*100:11.2f}%")

    print("\n  ⑦ МНИМАЯ ЧАСТЬ — уходит ли БАР, если поле сделать комплексным")
    print("      Согласие соседей есть длина суммы двух фазоров. Граница = место, где они ГАСЯТСЯ.")
    print("      Объявлять её нечем: это интерференция, а не решение. Вместо бара — ПЕРИОД, и он")
    print("      у дома измерен (фаза однозначна внутри полуволны), а не выбран.")
    mo, so, to = scene("object", N, rng)
    obj = to > 0.5
    from scipy.ndimage import binary_dilation as _bd
    ring = _bd(obj, iterations=2) ^ obj
    print("      период   СКО от истины   ЛИФТ на границе   доля клеток с согласием < 0.5")
    for period in (0.5, 1.0, 2.0, 4.0, 8.0):
        q, coh = relax_phase(mo, so, period)
        err = float(np.sqrt(np.nanmean((q - to) ** 2)))
        brk = coh < 0.5
        lift = (brk[ring].mean() / max(brk.mean(), 1e-9)) if brk.any() else float("nan")
        print(f"      {period:6.2f}   {err:13.4f}   {lift:15.2f}×   {brk.mean()*100:20.2f}%")
    print("      ⊙ Для сравнения: ВЕЩЕСТВЕННАЯ пластина с баром √(2·ln n) дала лифт 21.59×")
    print("        при 0.5% порванных клеток и СКО 0.0242.")

    print("\n  ⑥ ПРЕДМЕТ — отделяется ли торчащее от земли БЕЗ вердикта и без связности")
    meas, sig, truth = scene("object", N, rng)
    obj = truth > 0.5
    for order in (1, 2):
        q, broke, _ = relax(meas, sig, order)
        ry, rx = _smooth_resid(q, order)
        ssm = NOISE * (math.sqrt(2.0) if order == 1 else math.sqrt(6.0))
        brk = np.zeros_like(q, bool)
        if order == 1:
            brk[1:, :] |= np.abs(ry) > ssm
            brk[:, 1:] |= np.abs(rx) > ssm
        else:
            brk[1:-1, :] |= np.abs(ry) > ssm
            brk[:, 1:-1] |= np.abs(rx) > ssm
        from scipy.ndimage import binary_dilation
        edge_true = binary_dilation(obj, iterations=2) ^ obj      # кольцо вокруг предмета
        lift = (brk[edge_true].mean() / max(brk.mean(), 1e-9)) if brk.any() else float("nan")
        print(f"      порядок {order}: порвано {brk.mean()*100:5.1f}% клеток · "
              f"ЛИФТ на границе предмета {lift:.2f}×  (1.0 = не отличает)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
