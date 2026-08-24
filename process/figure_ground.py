"""Пол есть ГРАДИЕНТ, объект — область постоянной глубины.

`фигура = 1 − ход близости / ожидаемый ход ПОЛА`: ноль на полу, единица на фронтальной грани.
Порога в единицах мира нет — это отношение двух ходов. Сколько строк брать, выводится из шума
канала; не хватило кадра — ответ `NaN`, а не «объект».
⚠ Низ объекта глубиной невидим ВСЕГДА (в месте касания разность тождественно ноль) ⇒ достраивается
ВИДОМ. Законы — `docs/vision-field.md`.
"""
from __future__ import annotations

import numpy as np


_SNR = 2.0 * np.sqrt(2.0)




def figure(near, floor_near, noise, with_sigma=False):
    """Насколько клетка НЕ ходит так, как ходил бы пол. 0 = пол · 1 = фронтальная грань · NaN = не
    знаю."""
    n = np.asarray(near, dtype=float)
    fl = np.maximum.accumulate(np.asarray(floor_near, dtype=float).reshape(-1))
    nz = np.asarray(noise, dtype=float)
    h, w = n.shape
    out = np.full((h, w), np.nan)
    sig = np.full((h, w), np.inf)      # ⊙ σ САМОГО ВЕРДИКТА; `inf` = решить нечем
    if np.ndim(nz) == 0:
        nz_row = np.full(h, float(nz))
    else:
        _nz2 = np.asarray(nz, dtype=float).reshape(h, -1)
        with np.errstate(all="ignore"):
            nz_row = np.nanmedian(np.where(np.isfinite(_nz2), _nz2, np.nan), axis=1)
        nz_row = np.where(np.isfinite(nz_row), nz_row, np.inf)
    rows = np.arange(h)
    # ⊙ Последняя строка партнёра снизу не имеет — она и прежде оставалась «не знаю».
    live = rows < h - 1
    above = fl <= 0.0
    if np.ndim(nz) >= 2 and np.shape(nz)[0] == h:
        det = np.asarray(nz, dtype=float)
    elif np.ndim(nz) == 1 and np.shape(nz)[0] == h:
        det = np.asarray(nz, dtype=float)[:, None]
    else:
        det = nz_row[:, None]
    hit = (above & live)[:, None] & np.isfinite(det) & (n > det)
    # ⊙ ВЕТВЬ ОБНАРУЖЕНИЯ: пол на бесконечности ТОЧНО, вычитается один шум из точного нуля, и
    out = np.where(hit, 1.0, out)
    sig = np.where(hit, det / np.maximum(np.abs(n), 1e-9), sig)
    need = _SNR * nz_row                      # разностная ветвь: два шумных измерения
    _BIG = h + 1
    with np.errstate(invalid="ignore"):
        _up = np.searchsorted(fl, fl + need, side="left")
        _dn = np.searchsorted(fl, fl - need, side="right") - 1
    k_up = np.where((_up < h) & (_up > rows), _up - rows, _BIG)
    k_dn = np.where((_dn >= 0) & (_dn < rows), rows - _dn, _BIG)
    take_up = k_up <= k_dn
    kk = np.minimum(k_up, k_dn)
    r2 = np.clip(np.where(take_up, _up, _dn), 0, h - 1)
    # ⊙ `kk == _BIG` значит «ход пола не поднимается над шумом нигде» — честная немота.
    diff = live & (~above) & (kk < _BIG)
    _dfl = fl[r2] - fl
    _s = np.sqrt(2.0) * nz_row / np.maximum(np.abs(_dfl), 1e-12)
    with np.errstate(invalid="ignore", divide="ignore"):
        _fig = 1.0 - (n[r2, :] - n) / np.where(np.abs(_dfl) > 1e-12, _dfl, np.nan)[:, None]
    sig = np.where(diff[:, None], _s[:, None], sig)
    out = np.where(diff[:, None] & (_s[:, None] < 1.0), _fig, out)
    return (out, sig) if with_sigma else out


def regions(fig, near, min_cells=24, edge=None, hard_edge=None, sigma=None,
            q_sigma=None):
    """Связные области, которые НЕ пол, разрезанные по СВОЕЙ глубине. → (метки, число)."""
    from scipy.ndimage import label
    m = np.isfinite(fig) & (fig > (np.asarray(sigma, float)
                                   if sigma is not None and np.shape(sigma) == np.shape(fig)
                                   else 0.5))
    if edge is not None and np.shape(edge) == np.shape(m):
        from process.retina_ops import surface_break
        _brk = (surface_break(near, q_sigma)
                if q_sigma is not None and np.shape(q_sigma) == np.shape(m) else None)
        if _brk is None:
            from scipy.ndimage import maximum_filter, minimum_filter
            _nn = np.nan_to_num(np.asarray(near, dtype=float), nan=0.0)
            _rng = maximum_filter(_nn, 3) - minimum_filter(_nn, 3)
            from process.retina_ops import mad_scale
            _brk = _rng > 3.0 * mad_scale(_rng)
        m = m & ~(np.asarray(edge, bool) & _brk)
    if hard_edge is not None and np.shape(hard_edge) == np.shape(m):
        m = m & ~np.asarray(hard_edge, bool)
    if not m.any():
        return np.zeros(fig.shape, np.int32), 0
    lbl, k = label(m)
    out = np.zeros(fig.shape, np.int32)
    nxt = 0
    for i in range(1, k + 1):
        sel = lbl == i
        if sel.sum() < min_cells:
            continue
        z = np.asarray(near)[sel]
        # ⊙ «примерно одинаковая глубина» меряется РАЗМАХОМ внутри области против её же медианы —
        from process.retina_ops import mad_scale
        med = float(np.median(z))
        spread = mad_scale(z, centre=med)
        nxt += 1
        out[sel & (np.abs(np.asarray(near) - med) <= 3.0 * spread)] = nxt
    return out, nxt


def extend_by_look(lab, unlike, max_rows=None):
    """Достроить область ВНИЗ по виду — туда, где глубина слепа по построению."""
    lab = np.asarray(lab, np.int32).copy()
    u = np.asarray(unlike, dtype=float)
    if u.ndim == 3:
        u = np.linalg.norm(u, axis=2)
    h, w = lab.shape
    lim = int(max_rows if max_rows is not None else h)
    # ⊙ Бар выведен, а не выбран: «ближе к виду подо мной, чем к виду области» — тот же выбор между
    for i in range(1, int(lab.max()) + 1):
        sel = lab == i
        if not sel.any():
            continue
        mine = float(np.median(u[sel]))
        rows = np.where(sel.any(axis=1))[0]
        r0 = int(rows.max())
        for c in np.where(sel[r0])[0]:
            for r in range(r0 + 1, min(r0 + 1 + lim, h)):
                if lab[r, c] or u[r, c] < 0.5 * mine:
                    break                    # вид стал полом — здесь и есть след
                lab[r, c] = i
    return lab


def is_floor(fig, sigma):
    """ПОЛ ТАМ, ГДЕ ВЕРДИКТ НЕ ОТЛИЧИМ ОТ НУЛЯ СВОЕЙ ЖЕ ОШИБКОЙ. → маска.

    Ни бара, ни класса, ни семантики: та же разрешимость, которой дом судит всё. Чтение стояло
    руками в трёх местах (канал · сцена · `floor_of`) — `twice_probe`, 08-26."""
    import numpy as _np
    f = _np.asarray(fig, dtype=float)
    g = _np.asarray(sigma, dtype=float)
    return _np.isfinite(f) & _np.isfinite(g) & (_np.abs(f) < g)


def floor_of(near, law):
    """ГДЕ ПОЛ — одним ответом на оба вопроса: (первая строка пола, маска «это пол»)."""
    import numpy as _np
    from process.retina_ops import _floor_q_rows as _fn
    n = _np.asarray(near, dtype=float)
    if n.ndim != 2 or not law:
        raise ValueError("floor_of: нужен закон источника — без него у органа нет вопроса")
    _fg, _fs = figure(n, _fn(n.shape[0], n.shape[1], law),
                      float(_np.median(_np.abs(_np.diff(n, axis=0)))) or 1e-3, with_sigma=True)
    mask = is_floor(_fg, _fs)
    rows = _np.flatnonzero(mask.any(axis=1))
    return (int(rows[0]) if rows.size else int(n.shape[0] // 2)), mask
