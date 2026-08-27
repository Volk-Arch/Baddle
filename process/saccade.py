"""Куда смотреть: карта заметности, радиус фовеи, удержание взгляда и скан страницы.

Взгляд есть УДЕРЖИВАЕМОЕ состояние, а не argmax по стопке: соперник должен победить держащего в
его же разбросе кадра (`hold_gaze`). Заметность — только холодный старт; в проде побуждает
собственное незнание (`video._gaze_priority`).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter


def _luminance(frame: np.ndarray) -> np.ndarray:
    a = np.asarray(frame, dtype=float)
    if a.ndim == 3:
        a = a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114
    return a


def _saturation(frame: np.ndarray) -> np.ndarray:
    a = np.asarray(frame, dtype=float)
    if a.ndim != 3 or a.shape[2] < 3:
        return np.zeros(a.shape[:2])
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return np.sqrt((r - g) ** 2 + (0.5 * (r + g) - b) ** 2)   # |colour opponency|


def _norm(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=float)
    lo, hi = float(m.min()), float(m.max())
    return (m - lo) / (hi - lo) if hi > lo else np.zeros_like(m)


_CENTRE_BIAS: dict = {}                                # soft-Gaussian centre weight per frame shape (frame-independent)


def _centre_bias(H: int, W: int) -> np.ndarray:
    c = _CENTRE_BIAS.get((H, W))
    if c is None:
        yy, xx = np.mgrid[0:H, 0:W]
        c = np.exp(-(((yy - H / 2) / (H * 0.4)) ** 2 + ((xx - W / 2) / (W * 0.4)) ** 2))
        _CENTRE_BIAS[(H, W)] = c
    return c


def priority_map(frame: np.ndarray, prev: "np.ndarray | None" = None, win: "int | None" = None) -> np.ndarray:
    """Bottom-up attention field: local contrast (edges) + colour saturation + motion (if a prev
    frame is given) + a central bias. Each normalised so none dominates by raw scale. This is the
    cold-start map — WHERE the fovea is drawn before anything is recognised."""
    from adapters.phase_visual import (px as _px, box_filter as _box, _resolve_device,
                                       field as _field, retina_w as _rw)
    import torch
    _pre = np.ndim(frame) >= 2 and np.shape(frame)[1] < 0.75 * _rw()   # кроп/патч — поле не трогает
    frame = _field(frame)
    prev = _field(prev) if prev is not None else None
    if win is None and not _pre:
        win = 9                                      # опорная сетка: окно в её собственных пикселях
    win = _px(9, odd=True) if win is None else int(win)
    L = _luminance(frame)
    if L.max() > 1.0:
        L = L / 255.0
    sat = _saturation(frame / 255.0 if np.asarray(frame).max() > 1.0 else frame)
    mot = None
    if prev is not None:
        pL = _luminance(prev)
        if pL.shape == L.shape:
            mot = np.abs(L - (pL / 255.0 if pL.max() > 1.0 else pL))
    layers = [L * L, L, sat] + ([mot] if mot is not None else [])
    _t = torch.as_tensor(np.stack(layers), dtype=torch.float32, device=_resolve_device())
    _f = _box(_t, win).cpu().numpy()
    contrast = np.sqrt(np.maximum(_f[0] - _f[1] ** 2, 0.0))
    colour = _f[2]
    sal = _norm(contrast) + _norm(colour)
    if mot is not None:
        sal = sal + _norm(_f[3])
    # central bias — the object of interest tends toward the centre of gaze (a soft Gaussian, cached per shape)
    return _norm(sal) * (0.4 + 0.6 * _centre_bias(*L.shape))  # centre-weighted, never fully zero


#: ⭐ ФОВЕЯ ОБЪЯВЛЕНА УГЛОМ — она СВОЙСТВО ГЛАЗА, а не сетки источника (08-26). Прежде стояло
#: `FOVEA_PX = (79, 102)`, кроп в пикселях ИСТОЧНИКА, и оттого угловой размер густого центра был
#: РАЗНЫМ у каждого спрашивающего: 4.41° на источнике 1024, **17.15° на сетке поля 256, 29.36° на
#: 64**, и вдвое у́же (2.21°) при камере 2048. Глаз, у которого фовея зависит от того, какую камеру
#: воткнули, не глаз. Значение выбрано так, чтобы на нынешнем источнике ничего не сдвинулось.
FOVEA_DEG = 4.41                   # угловой РАДИУС густого центра, градусов


def fovea_radius(shape, law) -> float:
    """Радиус фовеи В ПИКСЕЛЯХ этой сетки — ВЫВОД из угла и оптики. `e = hypot(dx,dy)/r`, e = 1
    есть граница фовеи. ⚠ Закон обязателен: без оптики перевод угла в пиксели не определён."""
    import math as _m
    from process.retina_ops import focal_px as _fp
    return max(_fp(law, int(shape[1])) * _m.tan(_m.radians(FOVEA_DEG)), 1.0)


def hold_gaze(prio: np.ndarray, state: dict) -> "tuple[float, float]":
    """ОДНА фовея, которая СТОИТ — соперничество ⊕ усталость ⊕ релаксация, три операции, которые поле
    и так крутит (`wave-operations` §6-7-9). `state` — словарь вызывающего, мутируется на месте:
    `{'gaze': (x,y)|None, 'n': держится тактов, 'max': свой же максимум}`. Координаты НОРМИРОВАНЫ.

    ⊙⊙⊙ Зачем это отдельная функция, а не строки внутри одного из глаз: глаз БЫЛ ДВА. `_select_gaze`
    держал взгляд состоянием (эта самая физика), а `saccade` брал argmax ЗАНОВО каждый кадр и
    склеивал непрерывность гауссианой вокруг прошлого выбора — приём, который сам же и был признан
    подделкой («remove that multiplier and real jumps go 1% → 7%, because the eye had nowhere to
    STAND»). Карту кормил именно второй, бесстанционный. Теперь физика одна и живёт в одном месте."""
    H, W = prio.shape
    py, px = np.unravel_index(int(np.argmax(prio)), prio.shape)
    gx, gy = px / W, py / H                              # сильнейший СОПЕРНИК этого кадра
    pg = state.get("gaze")
    if pg is not None:
        from core.suppression_posterior import HALF_SATURATED
        hy = int(np.clip(pg[1] * H, 0, H - 1))
        hx = int(np.clip(pg[0] * W, 0, W - 1))
        held_drive = float(prio[hy, hx])
        n_held = float(state.get("n", 0.0)) + 1.0
        mx = max(n_held, 0.99 * float(state.get("max", n_held)))
        state["max"] = mx
        awake = HALF_SATURATED + (1.0 - HALF_SATURATED) * (1.0 - min(1.0, n_held / mx))
        if float(prio[py, px]) - held_drive < awake * float(prio.std()):
            gx, gy = pg
            state["n"] = n_held
        else:
            state["n"] = 0.0
    state["gaze"] = (gx, gy)
    return gx, gy


def saccade(frame: np.ndarray, foveate, n_fixations: int = 1,
            prev: "np.ndarray | None" = None,
            fovea_px: "tuple[int, int]" = (79, 102),
            bias: "tuple[float, float, float] | None" = None,
            hold: "dict | None" = None,
            gaze: "tuple[float, float] | None" = None):
    """Jump the fovea across the priority map; foveate (recognise) each fixation;
    inhibit-of-return."""
    a = np.asarray(frame)
    H, W = a.shape[:2]
    fh, fw = max(1, min(int(fovea_px[0]), H)), max(1, min(int(fovea_px[1]), W))
    _chooses = gaze is None or int(n_fixations) > 1
    prio = priority_map(a, prev) if _chooses else None
    ph, pw = (prio.shape[0], prio.shape[1]) if prio is not None else (H, W)
    if bias is not None and prio is not None:
        bx, by, bstr = float(bias[0]), float(bias[1]), max(0.0, float(bias[2]))
        if bstr > 0.0:
            yy, xx = np.ogrid[0:ph, 0:pw]        # ogrid: тяге нужен БРОДКАСТ, не две решётки
            pull = np.exp(-(((yy - by * ph) / (ph * 0.3)) ** 2
                            + ((xx - bx * pw) / (pw * 0.3)) ** 2))
            prio = prio * (1.0 + bstr * pull)
    fixations = []
    for _ in range(max(1, n_fixations)):
        if prio is not None and not np.any(prio > 0):
            break
        if gaze is not None and not fixations:
            gx, gy = float(gaze[0]), float(gaze[1])
        elif hold is not None and not fixations:
            gx, gy = hold_gaze(prio, hold)
        else:
            _py, _px = np.unravel_index(int(np.argmax(prio)), prio.shape)
            gx, gy = _px / max(pw, 1), _py / max(ph, 1)
        px, py = int(round(gx * W)), int(round(gy * H))
        y = int(np.clip(py - fh // 2, 0, max(0, H - fh)))
        x = int(np.clip(px - fw // 2, 0, max(0, W - fw)))
        crop = a[y:y + fh, x:x + fw]          # …остаётся КАРТИНКОЙ для мозаики, не восприятием
        try:
            # ⭐ ФОВЕАЦИЯ ЕСТЬ ВЗГЛЯД, А НЕ ВЫРЕЗКА. Лог-полярной сетчатке кроп не нужен: она сама
            # даёт разрешение там, куда смотрит, и при этом СОХРАНЯЕТ угловой размер вещи, который
            # вырезка меняла. Мерено: буква со смещением ±40% кадра — 27.3% кропом против 75.8%
            # взглядом. Взгляд объявляется долей ПОЛУКАДРА, как всякий моторный канал.
            res = foveate(a, (2.0 * gx - 1.0, -(2.0 * gy - 1.0)))
            concept, score = res[0], res[1]
            feats = res[2] if len(res) > 2 else None      # foveate may return cached features (Gabor dedup)
        except Exception:
            concept, score, feats = None, 0.0, None
        fixations.append({"pos": (int(px), int(py)), "concept": concept,
                          "score": float(score), "foveal": crop, "features": feats})
        # inhibition of return — suppress the foveated region so the next saccade lands elsewhere.
        _ry = max(1, int(0.5 * fh * ph / max(H, 1)))
        _rx = max(1, int(0.5 * fw * pw / max(W, 1)))
        if prio is None:
            break                       # ⊙ одна фовея по названному взгляду — возвращать некуда
        _cy, _cx = int(round(gy * ph)), int(round(gx * pw))
        prio[max(0, _cy - _ry):_cy + _ry, max(0, _cx - _rx):_cx + _rx] = 0.0
    return fixations


def reading_scan(read_map, thr_k: float = 0.5, min_row: int = 5, coarse: float = 3.0):
    """The saccadic READING path over a reading-map (motion-defined letters bright,
    `_read_coherence`)."""
    m = np.asarray(read_map, dtype=float)
    if m.ndim != 2 or m.size == 0:
        return []
    H, W = m.shape
    text = m > (m.mean() + thr_k * m.std())              # substrate-relative: the letters over their own map
    if not text.any():
        return []
    from scipy.ndimage import gaussian_filter, binary_closing, binary_opening
    text = binary_opening(binary_closing(text, iterations=1), iterations=1)
    rowp = gaussian_filter(text.sum(1).astype(float), 1.5)
    active = rowp > rowp.max() * 0.2
    bands, s = [], None
    for y in range(H):
        if active[y] and s is None:
            s = y
        elif not active[y] and s is not None:
            bands.append((s, y)); s = None
    if s is not None:
        bands.append((s, H))
    bands = [(a, b) for a, b in bands if b - a >= min_row]
    fix = []
    prev_band_end = None
    for ri, (y0, y1) in enumerate(bands):
        rh = y1 - y0
        cy = (y0 + y1) // 2
        # ⊙ the LEADING before this line, in line-heights — a paragraph break shows up here as the
        lead = 0.0 if prev_band_end is None else (y0 - prev_band_end) / max(1.0, rh)
        prev_band_end = y1
        raw = text[y0:y1].sum(0).astype(float)
        colp = gaussian_filter(raw, 1.5)
        on = colp > colp.max() * 0.15
        xs = np.where(on)[0]
        if xs.size == 0:
            continue
        _r = max(3, rh // 2)
        _cs = gaussian_filter(raw, max(1.0, float(coarse) * _r))
        _lo = (_cs[1:-1] <= _cs[:-2]) & (_cs[1:-1] <= _cs[2:])
        _mn = np.where(_lo)[0] + 1
        _mn = _mn[(_mn > xs.min()) & (_mn < xs.max())]
        cuts = ([int(np.mean(g)) for g in np.split(_mn, np.where(np.diff(_mn) > 1)[0] + 1) if len(g)]
                if _mn.size else [])
        _br = np.where(np.diff(xs) > _r)[0]                  # …and every gap wider than one fixation
        cuts = sorted(set(cuts) | {int((xs[i] + xs[i + 1]) // 2) for i in _br})
        r = max(3, rh // 2)
        splits = np.where(np.diff(xs) > max(2, int(rh * 0.12)))[0]
        comps = np.split(xs, splits + 1)
        prev_end = None
        for comp in comps:
            if comp.size == 0:
                continue
            c0, c1 = int(comp[0]), int(comp[-1])
            ci = int(np.searchsorted(cuts, (c0 + c1) // 2))   # WHICH WORD — read off the coarse channel
            if prev_end is not None and any(prev_end <= c <= c0 for c in cuts):
                fix.append({"x": (prev_end + c0) // 2, "y": int(cy), "r": r, "row": ri, "space": True})
            width = c1 - c0
            _ = lead                                     # (carried on the row via see_page_words)
            if width <= int(rh * 1.4):                   # one glyph → a single centred fixation (whole letter)
                fix.append({"x": (c0 + c1) // 2, "y": int(cy), "r": r, "row": ri, "comp": ci,
                            "lead": lead,
                            "gap": (0.0 if prev_end is None else (c0 - prev_end) / max(1.0, rh))})
            else:                                        # merged / motion blob → sweep it letter by letter
                x = c0
                first = True
                while x <= c1:
                    fix.append({"x": int(x), "y": int(cy), "r": r, "row": ri, "comp": ci,
                                "lead": lead,
                                "gap": ((0.0 if prev_end is None else (c0 - prev_end) / max(1.0, rh))
                                        if first else 0.0)})
                    first = False
                    x += max(4, int(rh * 0.8))
            prev_end = c1
    return fix
