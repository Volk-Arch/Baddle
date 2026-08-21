"""surface_carrier_probe — ЕСТЬ ЛИ У КАНАЛА ГЛУБИНЫ КОМПЛЕКСНЫЙ НОСИТЕЛЬ, И ЧЕСТЕН ЛИ ЕГО МОДУЛЬ.

⊙⊙⊙ ПОВОД. Дом несёт комплексную амплитуду в двух местах из трёх: поле аффордансов — `psi`
(`affordance_field.wave_field`), понятия — `z = e^{iξ}` (`belief_core.superpose`, где модуль И ЕСТЬ
уверенность). Канал глубины — последний этаж на ВЕЩЕСТВЕННОМ скаляре с бухгалтерией: комплексное
`x = B·conj(A)` живёт три строки и тут же разбирается на `d` · `coh` · `prec` · `vouch`, после чего
всё складывается весами. Именно там 08-20 нашлись ТРИ служебные величины из трёх, АНТИ-предсказывающие
собственный хвост.

⊙⊙ И у этого есть механизм, а не только корреляция: `coh = |box(x)|/box(|A||B|)` считается на
НЕДЕМОДУЛИРОВАННОМ отклике. Значит она падает там, где диспаритет ГУЛЯЕТ ВНУТРИ ОКНА — то есть на
СКАТЕ, где канал как раз надёжнее всего, — и вырождается в единицу на небе, где мерить нечего.
Гипотеза дня: перевёрнутость есть свойство не величины, а ВОПРОСА — согласие фаз БЕЗ СНЯТИЯ
ПОВЕРХНОСТИ есть штраф за наклон.

## ⊗⊗⊗⊗ ЧЕМ ЭТОТ ПРИБОР ОТЛИЧАЕТСЯ ОТ ГЕЙТА ЧЕСТНОСТИ, И ПОЧЕМУ ЭТО НЕ ПРИДИРКА

Первый прогон 08-21 поймал прибор раньше органа. `honesty_probe` спрашивает AUC притязания против
«относительная ошибка > 20%», а относительная ошибка есть `|Δd|/d` — то есть ДЕЛЕНИЕ НА САМУ
ВЕЛИЧИНУ. Тогда `|d|` предсказывает хвост ПО АРИФМЕТИКЕ, а не потому, что что-то знает: мерено
внутри корзины 5-10 м AUC(`|d|`) = **0.996**. Champion 0.8217, которым 08-20 объявлена «единственная
честная величина», в той же мере есть измеритель ДАЛЬНОСТИ, а не незнания.
⇒ здесь вопрос ставится ВНУТРИ УЗКИХ СЛОЁВ ПО ИСТИННОМУ ДИСПАРИТЕТУ (двадцать квантилей), а хвост
берётся как верхняя пятина АБСОЛЮТНОЙ ошибки СЛОЯ. Величина, лишь повторяющая дальность, получает
ровно 0.5 — как и должна.

## ПРЕ-РЕГИСТРАЦИЯ — объявлена ДО прогона

  ⓪ САМОПРОВЕРКА. Медиана |d − истина| по корзинам обязана лечь в тот порядок, каким канал живёт,
     а ранг с истиной быть > 0.9. Не ляжет — харнесс не воспроизводит орган, и ①-④ недействительны.
  ① ЧЕСТНОСТЬ В СЛОЯХ: `coh` · `prec` · `|d|` · **`cres`** (когерентность ОСТАТКА) · **`agree`**
     (модуль комплексного объединения). Бар кандидата — **0.60**; если ни одна не выходит за 0.55,
     «модуль есть уверенность» на нашем канале НЕ подтверждено.
  ② МЕХАНИЗМ, спрошенный ТОЛЬКО НА ГЛАДКОМ (клетки без уступа в окрестности — иначе замер меряет
     границы, а не скат): ранг притязания с |наклоном истинного диспаритета|. У сырой `coh`
     ожидается заметно отрицательный, у остаточной `cres` — около нуля.
  ③ ШОВ, тоже в слоях: AUC «окно пересекает истинный уступ» у `-agree` ≥ **0.65** при `prec`
     около 0.5 — вещественное объединение через шов СВАРИВАЕТ, комплексное обязано ГАСНУТЬ само.
  ④ ЦЕНА: медиана |ошибки| у комплексного объединения против ВЕЩЕСТВЕННОГО НА ТОМ ЖЕ ОКНЕ (иначе
     сравниваются алгебра и протяжённость разом) — не хуже.

Run: PYTHONIOENCODING=utf-8 RT_SET=carla_truth .venv/Scripts/python.exe scripts/surface_carrier_probe.py
     SC_N — кадров (10) · SC_TAIL — доля слоя, считаемая хвостом (0.20)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()

DATA = os.path.join(_ROOT, "media", os.environ.get("RT_SET", "carla_truth"))
N = int(os.environ.get("SC_N", 10))
TAIL = float(os.environ.get("SC_TAIL", 0.20))
STRATA = int(os.environ.get("SC_STRATA", 20))
WIN = int(os.environ.get("SC_WIN", 9))            # окно ручательства, px источника
KF = float(os.environ.get("SC_KF", 0.25))         # носитель: цикл/px ⇒ терпимость ±1/(2·KF) px
BANDS = ((2.0, 5.0), (5.0, 10.0), (10.0, 15.0), (15.0, 25.0), (25.0, 60.0))


def _auc(x, pos):
    """AUC «больше значит pos». nan, если одной из групп почти нет."""
    x = np.asarray(x, float)
    pos = np.asarray(pos, bool)
    good = np.isfinite(x)
    x, pos = x[good], pos[good]
    a, b = x[pos], x[~pos]
    if len(a) < 64 or len(b) < 64:
        return float("nan")
    r = np.empty(len(x), float)
    r[np.argsort(x, kind="mergesort")] = np.arange(1, len(x) + 1)
    return float((r[pos].sum() - len(a) * (len(a) + 1) / 2.0) / (len(a) * len(b)))


def _auc_strat(x, pos, strat):
    """AUC ВНУТРИ СЛОЁВ, сведённая по числу пар. Величина, повторяющая слой, получает 0.5."""
    x, pos, strat = np.asarray(x, float), np.asarray(pos, bool), np.asarray(strat)
    tot = wsum = 0.0
    for s in np.unique(strat):
        m = strat == s
        a = _auc(x[m], pos[m])
        if np.isfinite(a):
            w = float(pos[m].sum()) * float((~pos[m]).sum())
            tot += a * w
            wsum += w
    return tot / wsum if wsum > 0 else float("nan")


def _rank(a, b):
    """Ранговая корреляция Спирмена на выборке."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 64:
        return float("nan")
    ra = np.empty(int(m.sum()), float)
    rb = np.empty(int(m.sum()), float)
    ra[np.argsort(a[m], kind="mergesort")] = np.arange(int(m.sum()))
    rb[np.argsort(b[m], kind="mergesort")] = np.arange(int(m.sum()))
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def main() -> int:
    import torch

    from adapters.phase_visual import baseline, eye_h, focal_px, horizon_frac, set_optics, set_retina
    from process.retina_ops import _floor_disparity
    from adapters.phase_visual import box_filter  # noqa: F401
    from process.figure_ground import figure as _figure_fg
    from process.video import _ph_adapter, _phase_at, phase_noise_px

    need = ("frames.npy", "frames_right.npy", "depths.npy")
    if not all(os.path.exists(os.path.join(DATA, f)) for f in need):
        print(f"  [SKIP] нужны {', '.join(need)} в {DATA}")
        return 0
    frames, rights, deps = (np.load(os.path.join(DATA, f), mmap_mode="r") for f in need)

    keys = ("coh", "prec", "|d|", "cres", "agree")
    col = {k: [] for k in keys}
    bel = {k: [] for k in ("bel0", "belF", "belF−bel0", "belX−bel0", "figure", "belMAX")}
    ghat_of, gtru_of, plc_of, dtc_of = [], [], [], []
    SHARP, DIST, DFRAC, DCMP = {}, {}, {}, {}
    gnd_of = []
    sems = (np.load(os.path.join(DATA, "semantic.npy"), mmap_mode="r")
            if os.path.exists(os.path.join(DATA, "semantic.npy")) else None)

    def _boxf(a, win):
        """Скользящее среднее — тот же оператор, каким объединяет канал (`box_filter`)."""
        from adapters.phase_visual import box_filter
        import torch as _t
        t = _t.as_tensor(np.ascontiguousarray(a), dtype=_t.float32)
        return box_filter(t, win).numpy()

    def _belong(dmap, w, ramp, win, kf):
        """МОДУЛЬ СОГЛАСИЯ ОКРЕСТНОСТИ НА КАРТЕ ДАЛЬНОСТИ — `superpose` дома, применённый к `d`.

        ⊙ `Σ_j w_j·e^{ik(d_j − d_i)}` = `e^{−ikd_i}·Σ_j w_j·e^{ikd_j}` ⇒ модуль от СВОЕЙ клетки не
        зависит вовсе, и считается он ОДНИМ комплексным окном. `ramp` — гипотеза поверхности,
        снимаемая до сложения: ноль есть НУЛЕВОЙ порядок («та же дальность»), наклон пола — ПЕРВЫЙ."""
        ph = 2.0 * np.pi * kf * (np.asarray(dmap, float) - ramp)
        zr = _boxf(w * np.cos(ph), win)
        zi = _boxf(w * np.sin(ph), win)
        return np.hypot(zr, zi) / np.maximum(_boxf(w, win), 1e-12)
    e_now, e_cpx, e_real, b_of, s_of, tail_of, seam_of, slope_of, smooth_of = ([] for _ in range(9))
    dt_all, dn_all = [], []

    for i in range(min(N, len(frames))):
        L, R = np.asarray(frames[i]), np.asarray(rights[i])
        H, W = L.shape[0], L.shape[1]
        set_retina(W)
        set_optics(fov_deg=90.0, eye_h=1.5, baseline=0.12, horizon_frac=0.5)
        dev = _ph_adapter().device
        _y0 = horizon_frac() * float(H)
        dy = (torch.arange(H, dtype=torch.float32, device=dev) - _y0).clamp_min(0.0)[:, None] \
            * torch.ones((1, W), dtype=torch.float32, device=dev)
        prior = _floor_disparity(dy, eye_h(), baseline())
        P = {}
        got = _phase_at(L, R, prior=(None if os.environ.get("SC_PRIOR") == "0" else prior),
                        k=1, probe=P)
        if got is None:
            continue
        d = got[0].detach().cpu().numpy()
        pull = {k: P[k].detach().cpu().numpy()
                for k in ("coh", "prec", "cres", "agree", "d_cplx", "d_real", "d_nopool")}
        Z = np.asarray(deps[i], float)
        dt = focal_px() * baseline() / np.maximum(Z, 1e-6)      # истинный диспаритет, px

        # ⊙ КРАЙ ОТБРАСЫВАЕТСЯ: ядро банка достаёт до границы, и там мерится не орган, а отражение
        m = np.zeros(dt.shape, bool)
        m[24:-24, 24:-24] = True
        m &= np.isfinite(dt) & (Z > BANDS[0][0]) & (Z < BANDS[-1][1]) & np.isfinite(d)

        band = np.full(dt.shape, -1, int)
        for bi, (lo, hi) in enumerate(BANDS):
            band[(Z >= lo) & (Z < hi)] = bi
        # ⊙ СЛОЙ — квантиль ИСТИННОГО диспаритета: внутри слоя дальность почти постоянна, значит
        #   всё, что различает клетки, есть их собственное незнание, а не их удалённость.
        q = np.quantile(dt[m], np.linspace(0, 1, STRATA + 1)[1:-1])
        strat = np.digitize(dt, q)
        err = np.abs(d - dt)
        tail = np.zeros(dt.shape, bool)
        for s in range(STRATA):
            ms = m & (strat == s)
            if ms.sum() > 256:
                tail[ms] = err[ms] > np.quantile(err[ms], 1.0 - TAIL)

        # ③ ШОВ: ОТНОСИТЕЛЬНЫЙ скачок дальности у соседей, верхняя десятина
        jz = np.zeros(Z.shape)
        for ax in (0, 1):
            dd = np.abs(np.diff(Z, axis=ax))
            sl_a = [slice(None)] * 2
            sl_b = [slice(None)] * 2
            sl_a[ax] = slice(1, None)
            sl_b[ax] = slice(None, -1)
            jz[tuple(sl_a)] = np.maximum(jz[tuple(sl_a)], dd)
            jz[tuple(sl_b)] = np.maximum(jz[tuple(sl_b)], dd)
        rel_j = jz / np.maximum(Z, 1e-6)
        seam = rel_j > np.quantile(rel_j[m], 0.90)
        smooth = rel_j < np.quantile(rel_j[m], 0.50)     # ② спрашивается только на ГЛАДКОМ
        gy, gx = np.gradient(dt)

        vals = {"coh": pull["coh"], "prec": pull["prec"], "|d|": np.abs(d),
                "cres": pull["cres"], "agree": pull["agree"]}
        for k in keys:
            col[k].append(vals[k][m])
        # ⑦ РУЧАТЕЛЬСТВО ПОРЯДКА: нулевой («та же дальность») против первого (наклон ПОЛА).
        # ⊙ Вес — та же точность, какой канал уже складывает октавы; носитель — тонкая октава.
        _rows = np.arange(H, dtype=float)[:, None] * np.ones((1, W))
        _ramp = float(baseline()) / max(float(eye_h()), 1e-6) * _rows      # `d = b·y/h`, наклон пола
        _b0 = _belong(d, pull["prec"], 0.0, WIN, KF)
        _bf = _belong(d, pull["prec"], _ramp, WIN, KF)
        # ⊙ КОНТРОЛЬ: тот же наклон, но ПОПЕРЁК — гипотеза, которой в мире не соответствует ничто.
        #   Разделит землю так же — значит меряет не поверхность, а мою сетку.
        _bx = _belong(d, pull["prec"], float(baseline()) / max(float(eye_h()), 1e-6)
                      * np.ones((H, 1)) * np.arange(W, dtype=float)[None, :], WIN, KF)
        bel["bel0"].append(_b0[m])
        bel["belF"].append(_bf[m])
        bel["belF−bel0"].append((_bf - _b0)[m])
        bel["belX−bel0"].append((_bx - _b0)[m])
        # ⊙ СОПЕРНИК — ЖИВОЙ ОРГАН, зовётся ровно так, как его зовёт тракт (`_earned_disparity`).
        _plr = float(baseline()) * np.maximum(np.arange(H, dtype=float) - _y0, 0.0)             / max(float(eye_h()), 1e-6)
        _s0 = phase_noise_px()
        _fg = _figure_fg(d, _plr, _s0 + _s0 * _s0 / np.maximum(np.abs(d), 1e-6),
                         max_k=max(8, int(round(0.222 * H))))
        bel["figure"].append(_fg[m])
        # ⑧ НАКЛОН, НАЙДЕННЫЙ, А НЕ ОБЪЯВЛЕННЫЙ: клетка перебирает кандидатов и берёт тот, при
        #   котором окрестность складывается СИЛЬНЕЕ ВСЕГО. Это и есть 2.5D-эскиз (CIP): у клетки
        #   не дальность, а КУСОК ПОВЕРХНОСТИ С ОРИЕНТАЦИЕЙ, и ручательство есть модуль.
        _cand = np.linspace(-0.16, 0.16, 17)
        _best = None
        for _g in _cand:
            _bb = _belong(d, pull["prec"], _g * _rows, WIN, KF)
            if _best is None:
                _best, _ghat = _bb.copy(), np.full(_bb.shape, _g)
            else:
                _t = _bb > _best
                _ghat = np.where(_t, _g, _ghat)
                _best = np.where(_t, _bb, _best)
        _gt = np.gradient(dt)[0]                     # истинный наклон по строке, px/строку
        ghat_of.append(_ghat[m])
        gtru_of.append(_gt[m])
        bel["belMAX"].append(_best[m])
        if sems is not None:
            _s = np.asarray(sems[i])
            _s = _s[..., 0] if _s.ndim == 3 else _s
            _drive = float(np.median(_s[-4:, W // 2 - 8:W // 2 + 8]))
            gnd_of.append((np.abs(_s.astype(float) - _drive) < 0.5)[m])
        # ⑪ РЕЗКОСТЬ: шаг по столбцам на истинном уступе против шага внутри поверхности
        def _stepx(a):
            _d = np.abs(np.diff(np.asarray(a, float), axis=1))
            return np.pad(_d, ((0, 0), (0, 1)), mode="edge")
        _sT = _stepx(dt)
        _lo = m & (_sT < np.nanpercentile(_sT[m], 50))
        for _nm, _a in (("истина", dt), ("вещественное", pull["d_real"]),
                        ("комплексное", pull["d_cplx"]), ("продакшен", d),
                        ("ДО объединения", pull["d_nopool"])):
            _s = _stepx(_a)
            SHARP.setdefault(_nm, {}).setdefault("внутри", []).append(float(np.median(_s[_lo])))
            # ⚠ КОРЗИНЫ ПО ВЕЛИЧИНЕ ИСТИННОГО УСТУПА: «верхние 5%» есть в основном ДАЛЬНИЕ границы,
            #   где сам уступ мельче нашего шума ⇒ отношение мерило бы геометрию, а не сварку.
            for _b0, _b1 in ((0.5, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 1e9)):
                _sel = m & (_sT >= _b0) & (_sT < _b1)
                if _sel.sum() > 128:
                    SHARP[_nm].setdefault(f"{_b0:g}-{_b1:g}", []).append(
                        float(np.median(_s[_sel])))
        # ⑫ РАССТОЯНИЕ ДО ИСТИННОГО УСТУПА — истинный уступ шириной в пиксель, а порча от него
        #    расходится на ширину огибающей; без этого замера они не совпадают и молчат оба.
        from scipy.ndimage import distance_transform_edt as _edt
        from scipy.ndimage import median_filter as _mf
        _MED = _mf(pull["d_nopool"], size=8)
        _big = _stepx(dt) > 2.0
        _dist = _edt(~_big)
        for _b0, _b1 in ((0, 2), (2, 5), (5, 10), (10, 20), (20, 10 ** 6)):
            _sel = m & (_dist >= _b0) & (_dist < _b1)
            _key = f"{_b0}-{_b1 if _b1 < 10 ** 5 else ''}"
            DFRAC.setdefault(_key, []).append(float(_sel.sum()) / max(float(m.sum()), 1))
            if _sel.sum() > 128:
                DIST.setdefault(_key, []).append(np.median(err[_sel]))
                # ⭐ ГЛАВНЫЙ ВОПРОС: расходятся ли две АЛГЕБРЫ объединения там, где решается
                #   разделение. В среднем по кадру они вничью — но кадр на 92% есть внутренность.
                DCMP.setdefault(_key, {}).setdefault("вещ", []).append(
                    float(np.median(np.abs(pull["d_real"] - dt)[_sel])))
                DCMP[_key].setdefault("компл", []).append(
                    float(np.median(np.abs(pull["d_cplx"] - dt)[_sel])))
                DCMP[_key].setdefault("до объед", []).append(
                    float(np.median(np.abs(pull["d_nopool"] - dt)[_sel])))
                DCMP[_key].setdefault("продакшен", []).append(float(np.median(err[_sel])))
                # ⊙ САМА ЛИ СМЕСЬ ВИНОВАТА: медиана есть простейший оценщик, НЕ смешивающий две
                #   стороны. Если он бьёт среднее у границы — виновата СМЕСЬ, а не апертура.
                DCMP[_key].setdefault("медиана", []).append(
                    float(np.median(np.abs(_MED - dt)[_sel])))
        e_now.append(err[m])
        e_cpx.append(np.abs(pull["d_cplx"] - dt)[m])
        e_real.append(np.abs(pull["d_real"] - dt)[m])
        b_of.append(band[m])
        s_of.append(strat[m] + i * STRATA)               # слои не смешиваются между кадрами
        tail_of.append(tail[m])
        seam_of.append(seam[m])
        slope_of.append(np.hypot(gy, gx)[m])
        smooth_of.append(smooth[m])
        dt_all.append(dt[m])
        _plc = float(baseline()) * np.maximum(np.arange(H, dtype=float) - _y0, 0.0)             / max(float(eye_h()), 1e-6)
        plc_of.append((_plc[:, None] * np.ones((1, W)))[m])
        dtc_of.append(dt[m])
        dn_all.append(d[m])

    if not e_now:
        print("  [SKIP] канал не ответил")
        return 0

    cat = np.concatenate
    en, ec, er = cat(e_now), cat(e_cpx), cat(e_real)
    bo, so, tl, sm, sl, smo = (cat(x) for x in (b_of, s_of, tail_of, seam_of, slope_of, smooth_of))
    dt_all, dn_all = cat(dt_all), cat(dn_all)
    V = {k: cat(col[k]) for k in keys}
    BEL = {k: cat(bel[k]) for k in bel}
    GND = cat(gnd_of) if gnd_of else np.zeros(len(en), bool)
    print(f"\nsurface_carrier_probe · {os.path.basename(DATA)} · кадров {min(N, len(frames))} · "
          f"вход {frames.shape[2]}×{frames.shape[1]} · слоёв {STRATA} · хвост = верхняя {TAIL:.0%}")

    print("\n⓪ САМОПРОВЕРКА — воспроизводит ли харнесс орган")
    print(f"   ранг d с истиной {_rank(dn_all, dt_all):+.3f}   (бар 0.9; ниже — ①-④ недействительны)")
    print(f"   {'корзина':<12}{'медиана |Δd| px':>18}{'клеток':>12}")
    for bi, (lo, hi) in enumerate(BANDS):
        s = bo == bi
        if s.sum() > 64:
            print(f"   {f'{lo:.0f}-{hi:.0f} м':<12}{np.median(en[s]):>18.2f}{s.sum():>12}")

    print("\n① ЧЕСТНОСТЬ В СЛОЯХ — AUC «клетка в ХВОСТЕ ошибки СВОЕГО СЛОЯ» (0.5 = не знает)")
    print(f"   {'величина':<10}" + "".join(f"{f'{lo:.0f}-{hi:.0f}':>10}" for lo, hi in BANDS)
          + f"{'ВСЕ':>10}{'без слоёв':>12}")
    for k in keys:
        row = ""
        for bi in range(len(BANDS)):
            s = bo == bi
            row += (f"{_auc_strat(-V[k][s], tl[s], so[s]):>10.3f}" if s.sum() > 4096 else f"{'—':>10}")
        print(f"   {k:<10}{row}{_auc_strat(-V[k], tl, so):>10.3f}{_auc(-V[k], tl):>12.3f}")

    print("\n   РАЗМАХ САМИХ ВЕЛИЧИН (насыщённая величина ничего не различает по построению)")
    print(f"   {'величина':<10}{'p10':>10}{'медиана':>10}{'p90':>10}{'доля >0.99':>12}")
    for k in keys:
        v = V[k][np.isfinite(V[k])]
        print(f"   {k:<10}{np.percentile(v, 10):>10.4g}{np.median(v):>10.4g}"
              f"{np.percentile(v, 90):>10.4g}{float((v > 0.99).mean()):>12.3f}")

    print("\n② МЕХАНИЗМ — ранг притязания с |наклоном истинного диспаритета|, ТОЛЬКО НА ГЛАДКОМ")
    print(f"   {'величина':<10}{'сырой ранг':>12}{'В СЛОЯХ':>10}")
    for k in ("coh", "cres", "agree"):
        _in = [_rank(V[k][smo & (so == s)], sl[smo & (so == s)])
               for s in np.unique(so) if (smo & (so == s)).sum() > 256]
        _in = [x for x in _in if np.isfinite(x)]
        print(f"   {k:<10}{_rank(V[k][smo], sl[smo]):>+12.3f}"
              f"{(float(np.mean(_in)) if _in else float('nan')):>+10.3f}")

    print("\n⑤ ПОТОЛОК ВОПРОСА — предсказывает ли хвост САМА ИСТИНА (в слоях)")
    print("   ⊙ если и она не предсказывает, хвост непредсказуем В ПРИНЦИПЕ, и притязания не бывает")
    for nm, v in (("наклон истины", sl), ("уступ истины", sm.astype(float))):
        print(f"   {nm:<16}{_auc_strat(v, tl, so):>8.3f}")

    print("\n③ ШОВ — AUC «окно пересекает уступ», в слоях (больше = величина гаснет на шве)")
    for k in ("agree", "cres", "coh", "prec"):
        print(f"   {k:<10}{_auc_strat(-V[k], sm, so):>8.3f}")

    print("\n⑥ РАЗЛОЖЕНИЕ ОШИБКИ — сколько её лежит МЕЖДУ слоями, а сколько ВНУТРИ")
    print("   ⊙ если почти вся между — ошибка канала есть функция ДАЛЬНОСТИ, и поклеточного")
    print("     притязания не бывает в принципе; тогда 0.82 у `|d|` (08-20) есть верный ответ")
    _le = np.log(np.maximum(en, 1e-6))
    _mu = _le.mean()
    _bet = 0.0
    for s in np.unique(so):
        m2 = so == s
        _bet += m2.sum() * (_le[m2].mean() - _mu) ** 2
    print(f"   доля дисперсии log|Δd| МЕЖДУ слоями   {_bet / max(((_le - _mu) ** 2).sum(), 1e-9):.3f}")

    print("\n⑦ РУЧАТЕЛЬСТВО ПОРЯДКА — модуль комплексного согласия НА КАРТЕ ДАЛЬНОСТИ")
    print(f"   ⊙ окно {WIN} px · носитель λ = {1.0 / KF:.0f} px ⇒ терпимость ±{0.5 / KF:.0f} px")
    print(f"   {'величина':<16}{'AUC шов':>10}{'AUC земля':>12}")
    for nm in ("bel0", "belF", "belF−bel0", "belX−bel0"):
        v = BEL[nm]
        print(f"   {nm:<16}{_auc_strat(-v, sm, so):>10.3f}{_auc_strat(v, GND, so):>12.3f}")
    print(f"   {'figure (орган)':<16}{_auc_strat(-BEL['figure'], sm, so):>10.3f}"
          f"{_auc_strat(-BEL['figure'], GND, so):>12.3f}   ⊙ знак: МЕНЬШЕ = пол")
    print(f"   {'coh (для сравн.)':<16}{_auc_strat(-V['coh'], sm, so):>10.3f}"
          f"{_auc_strat(V['coh'], GND, so):>12.3f}")

    GH, GT = cat(ghat_of), cat(gtru_of)
    PLC, DTC = cat(plc_of), cat(dtc_of)
    _ins = [_rank(GH[smo & (so == s)], GT[smo & (so == s)]) for s in np.unique(so)
            if (smo & (so == s)).sum() > 256]
    _ins = [x for x in _ins if np.isfinite(x)]
    print("\n⑧ НАКЛОН НАЙДЕННЫЙ ПРОТИВ ИСТИННОГО — 2.5D-эскиз на нашей шумной карте")
    print("   ⊙ кандидатов 17 в ±0.16 px/строку · наклон ПОЛА по геометрии = 0.080 px/строку")
    print(f"   ранг ĝ с истинным наклоном, ГЛАДКОЕ  {_rank(GH[smo], GT[smo]):+.3f}"
          f"   (в слоях {float(np.mean(_ins)) if _ins else float('nan'):+.3f})")
    print(f"   медиана ĝ        земля {np.median(GH[GND]):+.3f}   вне {np.median(GH[~GND]):+.3f}")
    print(f"   медиана истины g земля {np.median(GT[GND]):+.3f}   вне {np.median(GT[~GND]):+.3f}")
    print(f"   AUC «земля»: ĝ {_auc_strat(GH, GND, so):.3f} · belMAX "
          f"{_auc_strat(BEL['belMAX'], GND, so):.3f}")

    print("\n⑨ ГДЕ ОНИ РАСХОДЯТСЯ — спорная популяция, а не общая AUC")
    print("   ⊙ судья объектного этажа: 60.2% ПОТЕРЯННЫХ вещей суть клетки, где `figure` сказала")
    print("     «это пол». Вопрос: что говорит НАЙДЕННЫЙ наклон именно там.")
    _fig = BEL["figure"]
    _flat = np.abs(GH - 0.080) < 0.021          # «мой наклон — наклон пола» (шаг сетки кандидатов)
    _saysfloor = np.isfinite(_fig) & (_fig <= 0.5)
    _a = (~GND) & _saysfloor                     # истина: ВЕЩЬ · орган: пол   ← промах органа
    _b = GND & np.isfinite(_fig) & (_fig > 0.5)  # истина: земля · орган: торчит ← ложная тревога
    print(f"   промахов «вещь названа полом»      {int(_a.sum()):>9}"
          f"   из них наклон НЕ полов  {float((~_flat)[_a].mean()):.3f}")
    print(f"   ложных «земля названа торчащей»    {int(_b.sum()):>9}"
          f"   из них наклон полов     {float(_flat[_b].mean()):.3f}")
    _ok = GND & _saysfloor
    _bad = (~GND) & np.isfinite(_fig) & (_fig > 0.5)
    print(f"   ⊙ контроль, где орган ПРАВ: земля-пол {int(_ok.sum()):>7}"
          f"   наклон полов {float(_flat[_ok].mean()):.3f}")
    print(f"   ⊙                       вещь-торчит {int(_bad.sum()):>7}"
          f"   наклон НЕ полов {float((~_flat)[_bad].mean()):.3f}")

    print("\n⑩ ПОТОЛОК ОБЪЕКТНОГО ЭТАЖА — различима ли вещь от пола ПО ИСТИНЕ там, где орган слеп")
    _exc = DTC - PLC                              # истинный избыток над профилем пола, px
    for nm, sel in (("вещь названа полом", (~GND) & np.isfinite(_fig) & (_fig <= 0.5)),
                    ("вся вещь (для сравнения)", ~GND)):
        if sel.sum() > 256:
            _e = np.abs(_exc[sel])
            print(f"   {nm:<26} медиана избытка {np.median(_e):>6.2f} px · "
                  f"ниже шума канала (0.25 px) {float((_e < 0.25).mean()):.3f} · "
                  f"ниже 1 px {float((_e < 1.0).mean()):.3f}")

    print("\n⑪ РЕЗКОСТЬ ШВА — сваривает ли объединение то, что в мире есть уступ")
    print("   ⊙ отношение «шаг диспаритета НА истинном уступе ÷ шаг ВНУТРИ поверхности»;")
    print("     точность и резкость — РАЗНЫЕ вещи, и вторую ни один судья дома не спрашивал")
    _cols = ["внутри", "0.5-1", "1-2", "2-4", "4-1e+09"]
    print(f"   {'шаг px при истинном уступе':<28}" + "".join(f"{c:>10}" for c in _cols))
    for nm in ("истина", "ДО объединения", "вещественное", "комплексное", "продакшен"):
        v = SHARP.get(nm) or {}
        print(f"   {nm:<28}" + "".join(
            f"{float(np.median(v[c])):>10.2f}" if v.get(c) else f"{'—':>10}" for c in _cols))

    print("\n⑫ ГДЕ ЖИВЁТ ПОРЧА — ошибка по РАССТОЯНИЮ до истинного уступа (px источника)")
    print("   ⊙ приёмное поле банка накрывает границу: если так, ошибка обязана быть огромной")
    print("     в полосе шириной с огибающую и мала вдали от неё")
    _cols = sorted(DIST.keys(), key=lambda t: float(t.split("-")[0]))
    print(f"   {'до уступа, px':<16}" + "".join(f"{c:>9}" for c in _cols))
    print(f"   {'медиана |Δd|':<16}" + "".join(f"{float(np.median(DIST[c])):>9.2f}" for c in _cols))
    print(f"   {'доля клеток':<16}" + "".join(f"{float(np.mean(DFRAC[c])):>9.3f}" for c in _cols))
    print("")
    print("   ALG: две алгебры объединения на одном окне, по тем же полосам:")
    for _nm in ("до объед", "вещ", "компл", "медиана", "продакшен"):
        print(f"   {_nm:<16}" + "".join(
            f"{float(np.median(DCMP[c][_nm])):>9.2f}" if DCMP.get(c, {}).get(_nm) else f"{'—':>9}"
            for c in _cols))

    print("\n④ ЦЕНА — медиана |ошибки| px на ОДНОМ окне: вещественное объединение против комплексного")
    print(f"   {'корзина':<12}{'вещественное':>14}{'комплексное':>14}{'продакшен':>12}")
    for bi, (lo, hi) in enumerate(BANDS):
        s = bo == bi
        if s.sum() > 64:
            print(f"   {f'{lo:.0f}-{hi:.0f} м':<12}{np.median(er[s]):>14.2f}"
                  f"{np.median(ec[s]):>14.2f}{np.median(en[s]):>12.2f}")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# marker
