"""seam_space — ЧЕМ ВЕЩЬ ОТДЕЛЯЕТСЯ ОТ СОСЕДА, и при какой ошибке дальности это начинает работать.

⊙ ГЕЙТ ПЕРЕ-СЪЁМКИ. Он отвечает на вопрос, который решает порядок работ: стоит ли строить связность
по пространству СЕЙЧАС или сперва поднимать разрешение. Гонять после всякой смены канала дальности,
сетчатки или размера мира.

РАМКА. Четыре локальных признака на шве непрерывны — мерено 08-19 (цвет 0.625 · дальность 0.546 ·
поток 0.519 · фактура вырождена). Но вещи разделяются не на картинке, а В ПРОСТРАНСТВЕ, и тогда рвать
ничего не надо: надо НЕ СОЕДИНЯТЬ то, что стои́т в разных местах. Правилом роста связности становится
РАЗЛИЧИМОСТЬ дальности — тот же закон, которым дом судит всё остальное:

    соединить(a,b)  ⇔  |z_a − z_b| < σ(a,b),   σ = √(σ_a² + σ_b²)

⊗⊗⊗⊗ И ПЕРВЫЙ ПРОГОН БЫЛ ЗАДАН НЕВЕРНО (Игорь остановил): он мерил механизм НА НЫНЕШНЕЙ ОШИБКЕ, где
σ тракта имеет медиану 18 ВЫСОТ при |Δz| на шве 0.17 — по своей же ошибке канал не различает ничего,
и правило соединило бы всё. **Отрицательный результат на сломанном органе не отрицателен.** ⇒ вопрос
не «работает ли сегодня», а ПРИ КАКОЙ ОШИБКЕ он начинает работать — ровно то, ради чего поднимают
разрешение. Меряется развёрткой: истина мира портится ОТНОСИТЕЛЬНЫМ шумом известного уровня, и σ
берётся честной. Уровни привязаны к ширине кадра (`d = f·b/Z` ⇒ ошибка ∝ 1/ширина):
    27.6% = 512 · 13.8% = 1024 (наш) · 6.9% = 2048 · 3.5% = 4096 · 0% = истина

ЧТО ИЗМЕРЕНО 08-19 (20 кадров `carla_truth`, 190 тыс. пар соседних клеток):

    истина, точечно                       0.8837   ← так вещи разделены В МИРЕ
    истина НА КЛЕТКАХ сетчатки            0.7220   ← −0.16 стоит САМА КЛЕТКА: она накрывает шов
       … ближайшим соседом (order=0)      0.7140     ⊙ интерполяция ни при чём — дело в размере
    истина на клетках ⊕ шум 13.8%         0.5920   ← честный ПОТОЛОК живого канала
    ЖИВОЙ КАНАЛ                           0.5656   ← стои́т почти на нём (−0.024), не «теряет сверх»
    цвет |Δchroma| — лучший ПЛОСКИЙ       0.6339   ← БАР
    ⭐ 2048: сетка гуще ⊕ шум 6.9%         0.7370   ← обходит цвет с запасом

⇒ ПОРЯДОК РАБОТ СЛЕДУЕТ ИЗ ЭТОГО ОДНОЗНАЧНО: сперва разрешение, потом связность. Механизм верен, но
сегодня мёртв не по своей вине — пространство на наших клетках ХУЖЕ цвета, и связностью это не
обойти. ⊙ И две цены разведены числом: КЛЕТКА стоит 0.16, ШУМ 0.20; при удвоении входа падают обе.
⊙ Нормировка на σ даёт чуть МЕНЬШЕ сырой (0.663 против 0.680 при 13.8%), потому что при
относительной ошибке она вырождается в `|Δz|/z`. Но именно она БЕЗРАЗМЕРНА и не требует бара в
единицах мира — а сырая требует. Цена формы названа: ~0.017 AUC.

⚠ ГРАНИЦА, ОБЪЯВЛЕННАЯ ДО СТРОЙКИ: вещи на ОДНОЙ дальности (машина вплотную к стене, два здания в
одной плоскости) не разделятся этим НИКОГДА — там разница тождественно в пределах σ. Это свойство
источника, а не поломка механизма; разнять их может только ВРЕМЯ (вещь уезжает отдельно) или знание.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/seam_space_probe.py [SR_N=20]
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
from scipy.ndimage import label as _label  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()

from adapters.phase_visual import set_retina  # noqa: E402
from process.carla_host import EYE_H_M, nearness, v_design_h  # noqa: E402
from process.scene import Z_MAX  # noqa: E402
from process.video import _pixel_cells, _sample_angles  # noqa: E402

_LAW = {"fov_deg": 90.0, "v_design": v_design_h(EYE_H_M),
        "eye_h": float(EYE_H_M), "horizon_frac": 0.5, "heading_frac": 0.5}
DATA = os.path.join(_ROOT, "media", os.environ.get("RT_SET", "carla_truth"))
N = int(os.environ.get("SR_N", 20))
MIN_FRAC, MAX_FRAC = 2e-4, 0.25          # ⊙ те же ворота вещи, что у `object_truth_probe`


def _auc(pos, neg):
    """AUC = доля пар (положительный выше отрицательного), считанная рангами."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) < 8 or len(neg) < 8:
        return float("nan")
    a = np.concatenate([pos, neg])
    r = np.empty(len(a), float)
    r[np.argsort(a, kind="mergesort")] = np.arange(1, len(a) + 1)
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def _instances(sem, d):
    """ЭТАЛОННЫЕ ВЕЩИ — связные куски одного класса, без НЕБА и без ПОВЕРХНОСТИ ПОД КОЛЁСАМИ.
    Правило то же, что у судьи: небо — где близости нет вовсе, дорога — класс у самого низа."""
    sem = np.asarray(sem)
    inst = np.zeros(sem.shape, np.int32)
    sky_lo = 0.05 * float(np.nanmax(d)) if np.isfinite(d).any() else 0.0
    drive = int(np.median(sem[-4:, sem.shape[1] // 2 - 8:sem.shape[1] // 2 + 8]))
    lo, hi = MIN_FRAC * sem.size, MAX_FRAC * sem.size
    nid = 0
    for cl in np.unique(sem):
        if int(cl) == drive:
            continue
        lbl, n = _label(sem == cl)
        for i in range(1, n + 1):
            reg = lbl == i
            sz = int(reg.sum())
            if sz < lo or sz > hi:
                continue
            if float(np.nanmedian(d[reg])) < sky_lo:      # НЕБО: геометрии нет вовсе
                continue
            nid += 1
            inst[reg] = nid
    return inst


def main() -> int:
    import inspect as _insp

    from api.runtime import Runtime
    fp = os.path.join(DATA, "frames.npy")
    if not os.path.exists(fp):
        print(f"  [SKIP] нет записи в {DATA}")
        return 0
    frames = np.load(fp, mmap_mode="r")
    sems = np.load(os.path.join(DATA, "semantic.npy"), mmap_mode="r")
    deps = np.load(os.path.join(DATA, "depths.npy"), mmap_mode="r")
    rp = os.path.join(DATA, "frames_right.npy")
    rights = np.load(rp, mmap_mode="r") if os.path.exists(rp) else None
    print(f"  запись {os.path.basename(DATA)} · второй глаз {'ЕСТЬ' if rights is not None else 'нет'}")

    rt = Runtime(auto_load=False)
    acc = set(_insp.signature(rt.feed_video_frame).parameters)
    LEV = [0.0, 0.035, 0.069, 0.138, 0.276]
    rng = np.random.default_rng(0)
    acc_n = {e: ([], []) for e in LEV}      # |Δz|/σ  через шов · внутри
    acc_r = {e: ([], []) for e in LEV}      # сырая |Δz|
    liv_n, liv_r, col = ([], []), ([], []), ([], [])
    smp, smp0, smpn = ([], []), ([], []), ([], [])
    hi2, hiG, hiN = ([], []), ([], []), ([], [])   # обе половины ⊕ каждая порознь
    far = ([], [])   # то же БЕЗ зажима Z_MAX
    clamp = []       # ⊙ доля клеток НА ЗАЖИМЕ ⊕ медианы наших дальностей против истины
    err = []         # ⊙ САМА ОШИБКА КАНАЛА — посылка развёртки, её надо ПРОВЕРЯТЬ, а не верить
    n_pairs = 0
    for i in range(min(N, len(frames))):
        fr = np.asarray(frames[i])
        set_retina(fr.shape[1])
        kw = dict(depth_law=_LAW, skip_recall=True, dt=0.06, thin=False)
        if rights is not None and i < len(rights):
            kw["frame_right"] = np.asarray(rights[i])
        rt.feed_video_frame(fr, **{k: v for k, v in kw.items() if k in acc})
        vs = next((getattr(rt, n) for n in dir(rt)
                   if hasattr(getattr(rt, n, None), "_scene")
                   and hasattr(getattr(rt, n, None), "_last_masks")), None)
        sc = getattr(vs, "_scene", None)
        if sc is None or sc.z is None or i < 4:
            continue
        d_m = np.asarray(deps[i], float)
        inst_px = _instances(np.asarray(sems[i]), nearness(d_m))
        jy, jx = _pixel_cells(_LAW, sc.th_y, sc.th_x, fr.shape[:2])
        py = np.zeros(len(sc.th_y), int)
        px = np.zeros(len(sc.th_x), int)
        for c in range(len(sc.th_y)):
            r = np.where(jy == c)[0]
            py[c] = int(r.mean()) if r.size else 0
        for c in range(len(sc.th_x)):
            r = np.where(jx == c)[0]
            px[c] = int(r.mean()) if r.size else 0
        sel = (py[:, None], px[None, :])
        inst = inst_px[sel]
        z_t = (d_m / float(EYE_H_M))[sel]                   # ИСТИНА в высотах глаза
        z_l = np.asarray(sc.z, float)                       # живой канал
        # ⊙ КОНТРОЛЬ ВЫБОРКИ: истина, положенная на углы ТЕМ ЖЕ путём, каким туда кладётся канал.
        # Если строка истины от этого не двигается — разрыв живого канала не от выборки.
        z_s = _sample_angles(d_m / float(EYE_H_M), _LAW, sc.th_y, sc.th_x)
        # ⊙ И ТОТ ЖЕ ПУТЬ БЛИЖАЙШИМ СОСЕДОМ: у дальности на шве нет промежуточного значения —
        # клетка смотрит либо на одну вещь, либо на другую, и доля принадлежности ей противопоказана
        # ровно так же, как маске (`_mask_to_pixels`).
        z_s0 = _sample_angles(d_m / float(EYE_H_M), _LAW, sc.th_y, sc.th_x, order=0)
        z_sn = z_s0 * (1.0 + 0.138 * rng.standard_normal(z_s0.shape))
        # ⭐ ЧТО ДАСТ 2048: сетка вдвое гуще (клетка реже накрывает шов) ⊕ ошибка вдвое меньше.
        # Обе половины меряются на той же истине — пере-съёмка для предсказания не нужна.
        import math as _m2
        from process.eye_field import retina_angles as _ra2
        from process.saccade import fovea_radius as _fr2
        _W2, _H2 = 2048, 1152
        _f2 = 0.5 * _W2 / _m2.tan(_m2.radians(90.0) * 0.5)
        _fd2 = _m2.degrees(_m2.atan(_fr2((_H2, _W2)) / _f2))
        _ty2, _tx2 = _ra2(_fd2, 90.0, _m2.degrees(_m2.atan(1.0 / _f2)),
                          _m2.degrees(_m2.atan(0.5 * _H2 / _f2)),
                          up_deg=_m2.degrees(_m2.atan(0.5 * _H2 / _f2)))
        _z2 = _sample_angles(d_m / float(EYE_H_M), _LAW, _ty2, _tx2)
        _i2 = _sample_angles(inst_px.astype(float), _LAW, _ty2, _tx2, order=0)
        _z2n = _z2 * (1.0 + 0.069 * rng.standard_normal(_z2.shape))
        # ⊙ ПОЛОВИНЫ ПОРОЗНЬ: только СЕТКА (шум прежний, доступно БЕЗ пере-съёмки —
        # достаточно подать кадр крупнее) и только ШУМ (сетка прежняя).
        _z2g = _z2 * (1.0 + 0.138 * rng.standard_normal(_z2.shape))
        _z1n = z_s0 * (1.0 + 0.069 * rng.standard_normal(z_s0.shape))
        conf = np.asarray(sc.conf, float) if sc.conf is not None else np.ones_like(z_l)
        nz = getattr(sc, "_noise", None)
        # ⊙ Ошибка канала живёт в ОБРАТНОЙ дальности; в дальность её переносит якобиан `z²`
        #   (`z = 1/q` ⇒ `σ_z = σ_q·z²`) — смена переменной, а не вторая величина.
        sig_l = ((np.maximum(1.0 - np.clip(conf, 0, 1), 1e-3) if nz is None
                  else np.asarray(nz, float) / np.maximum(conf, 1e-6))
                 * np.square(np.clip(np.asarray(sc.z, float), 0.0, Z_MAX)))
        # ⭐ ПОСЫЛКА РАЗВЁРТКИ ПРОВЕРЯЕТСЯ ЗДЕСЬ ЖЕ: если ошибка канала не падает вдвое при
        # удвоении входа, то и строка «6.9%» ему не принадлежит, и сравнивать с ней нельзя.
        # ⭐ СПЛЮЩЕН ЛИ МИР — И ЧЕМ. Если наши дальности систематически МЕНЬШЕ истинных, это не
        # разброс, а НАСЫЩЕНИЕ: зажим `Z_MAX` схлопывает всё дальнее в одно число.
        _f2 = np.isfinite(z_l) & np.isfinite(z_t) & (z_t > 1e-6)
        if _f2.any():
            _fg = np.asarray(sc.figure, float) if sc.figure is not None else None
            _pr = _f2 & (np.isfinite(_fg) & (_fg > 0.25) if _fg is not None else False)
            clamp.append((float((z_l[_f2] >= Z_MAX - 1e-6).mean()),
                          float((z_t[_f2] >= Z_MAX).mean()),
                          float(np.median(z_l[_f2])), float(np.median(z_t[_f2])),
                          float(np.median(z_l[_pr])) if _pr.any() else np.nan,
                          float(np.median(z_t[_pr])) if _pr.any() else np.nan,
                          float(np.median(np.abs(z_l[_pr] - z_t[_pr]) / z_t[_pr])) if _pr.any() else np.nan,
                          float(_pr.mean())))
        _fin = np.isfinite(z_l) & np.isfinite(z_t) & (z_t > 1e-6) & (z_t < Z_MAX) & (z_l < Z_MAX)
        if _fin.any():
            err.append(np.abs(z_l[_fin] - z_t[_fin]) / z_t[_fin])
        chroma = getattr(sc, "chroma", None)
        for dy, dx in ((0, 1), (1, 0)):
            a = (slice(None, -dy or None), slice(None, -dx or None))
            b = (slice(dy, None), slice(dx, None))
            ia, ib = inst[a], inst[b]
            ok = (ia > 0) & (ib > 0) & np.isfinite(z_t[a]) & np.isfinite(z_t[b])
            ok &= (z_t[a] < Z_MAX) & (z_t[b] < Z_MAX)       # ⊙ дальше горизонта геометрии нет
            across, within = ok & (ia != ib), ok & (ia == ib)
            n_pairs += int(across.sum() + within.sum())
            for e in LEV:
                # ⊙ ОТНОСИТЕЛЬНЫЙ шум, как у настоящего канала: `δZ/Z = δd/d`
                za = z_t[a] * (1.0 + e * rng.standard_normal(z_t[a].shape))
                zb = z_t[b] * (1.0 + e * rng.standard_normal(z_t[b].shape))
                d_ = np.abs(za - zb)
                sg = np.sqrt((e * np.maximum(za, 1e-6)) ** 2 + (e * np.maximum(zb, 1e-6)) ** 2)
                acc_r[e][0].append(d_[across]); acc_r[e][1].append(d_[within])
                if e > 0:
                    acc_n[e][0].append((d_ / (sg + 1e-9))[across])
                    acc_n[e][1].append((d_ / (sg + 1e-9))[within])
            _ds = np.abs(z_s[a] - z_s[b])
            _oks = across & np.isfinite(_ds)
            _okw = within & np.isfinite(_ds)
            smp[0].append(_ds[_oks]); smp[1].append(_ds[_okw])
            for _arr, _acc in ((z_s0, smp0), (z_sn, smpn)):
                _d0 = np.abs(_arr[a] - _arr[b])
                _acc[0].append(_d0[across & np.isfinite(_d0)])
                _acc[1].append(_d0[within & np.isfinite(_d0)])
            _ia2, _ib2 = _i2[a], _i2[b]
            _d2 = np.abs(_z2n[a] - _z2n[b])
            _ok2 = (_ia2 > 0) & (_ib2 > 0) & np.isfinite(_d2) & (_z2[a] < Z_MAX) & (_z2[b] < Z_MAX)
            hi2[0].append(_d2[_ok2 & (_ia2 != _ib2)])
            hi2[1].append(_d2[_ok2 & (_ia2 == _ib2)])
            _dg = np.abs(_z2g[a] - _z2g[b])
            hiG[0].append(_dg[_ok2 & (_ia2 != _ib2)]); hiG[1].append(_dg[_ok2 & (_ia2 == _ib2)])
            _dn = np.abs(_z1n[a] - _z1n[b])
            hiN[0].append(_dn[across & np.isfinite(_dn)])
            hiN[1].append(_dn[within & np.isfinite(_dn)])
            # ⊙ И ЧТО ОТРЕЗАЕТ ЗАЖИМ: те же пары, но БЕЗ условия `z < Z_MAX`
            _okf = (ia > 0) & (ib > 0) & np.isfinite(z_t[a]) & np.isfinite(z_t[b])
            _df = np.abs(z_s0[a] - z_s0[b])
            far[0].append(_df[_okf & (ia != ib) & np.isfinite(_df)])
            far[1].append(_df[_okf & (ia == ib) & np.isfinite(_df)])
            dl = np.abs(z_l[a] - z_l[b])
            sl = np.sqrt(sig_l[a] ** 2 + sig_l[b] ** 2) + 1e-9
            liv_r[0].append(dl[across]); liv_r[1].append(dl[within])
            liv_n[0].append((dl / sl)[across]); liv_n[1].append((dl / sl)[within])
            if chroma is not None and np.ndim(chroma) == 3:
                dc = np.linalg.norm(np.asarray(chroma)[a] - np.asarray(chroma)[b], axis=-1)
                col[0].append(dc[across]); col[1].append(dc[within])
    cat = lambda v: np.concatenate(v) if v else np.zeros(0)  # noqa: E731
    if not n_pairs:
        print("  [ПУСТО] пар не набралось")
        return 1
    print()
    print(f"пар {n_pairs} · через шов {len(cat(liv_r[0]))} · внутри вещи {len(cat(liv_r[1]))}")
    print()
    print("ОШИБКА ДАЛЬНОСТИ →  AUC разделения «разные вещи / одна вещь» у пары СОСЕДЕЙ")
    print("    уровень   ширина      сырая |Δz|     |Δz| / σ")
    _nm = {0.0: "истина", 0.035: "4096", 0.069: "2048", 0.138: "1024 (наш)", 0.276: "512"}
    for e in LEV:
        r = _auc(cat(acc_r[e][0]), cat(acc_r[e][1]))
        n = _auc(cat(acc_n[e][0]), cat(acc_n[e][1])) if e > 0 else float("nan")
        print(f"    {e * 100:5.1f}%   {_nm[e]:<11}  {r:9.4f}    {n:9.4f}")
    print()
    print(f"ЖИВОЙ КАНАЛ (σ тракта)      {_auc(*[cat(x) for x in liv_r]):9.4f}    "
          f"{_auc(*[cat(x) for x in liv_n]):9.4f}")
    print(f"    контроль: ИСТИНА через `_sample_angles`     {_auc(*[cat(x) for x in smp]):9.4f}")
    print(f"    та же, БЛИЖАЙШИМ соседом (order=0)          {_auc(*[cat(x) for x in smp0]):9.4f}")
    print(f"    она же ⊕ шум 13.8% — предел живого канала   {_auc(*[cat(x) for x in smpn]):9.4f}")
    if col[0]:
        print(f"    ТОЛЬКО СЕТКА 2048 (шум прежний 13.8%)       {_auc(*[cat(x) for x in hiG]):9.4f}")
    print(f"    ТОЛЬКО ШУМ 6.9% (сетка прежняя)             {_auc(*[cat(x) for x in hiN]):9.4f}")
    print(f"  ⭐ ПРЕДСКАЗАНИЕ 2048: сетка гуще ⊕ шум 6.9%            {_auc(*[cat(x) for x in hi2]):9.4f}")
    print(f"    БЕЗ зажима Z_MAX (пар {len(cat(far[0])) + len(cat(far[1]))})".ljust(48)
          + f"{_auc(*[cat(x) for x in far]):9.4f}")
    if clamp:
        c = np.asarray(clamp, float)
        print(f"    НА ЗАЖИМЕ `Z_MAX`: наших клеток {c[:, 0].mean() * 100:5.1f}% · "
              f"истинных {c[:, 1].mean() * 100:5.1f}%   ⇐ схлопнуто в ОДНО число")
        print(f"    медиана дальности ВЕЗДЕ:    наша {np.median(c[:, 2]):6.2f} · истина {np.median(c[:, 3]):6.2f} высот")
        print(f"    медиана на ТОРЧАЩЕМ (figure>0.25, {np.nanmedian(c[:, 7]) * 100:.1f}% клеток): "
              f"наша {np.nanmedian(c[:, 4]):6.2f} · истина {np.nanmedian(c[:, 5]):6.2f} высот"
              f"  ⇐ ошибка {np.nanmedian(c[:, 6]) * 100:5.1f}%")
    if err:
        _e = np.concatenate(err)
        print(f"    ОШИБКА КАНАЛА на этой записи: медиана {np.median(_e) * 100:5.1f}% · "
              f"90-й перц {np.percentile(_e, 90) * 100:5.1f}%  ⇐ строка развёртки должна быть ЕЮ")
    print(f"    цвет |Δchroma| — лучший ПЛОСКИЙ признак, бар  {_auc(*[cat(x) for x in col]):9.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
