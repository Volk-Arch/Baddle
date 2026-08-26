"""Операции сетчатки: чтение источника по углам, популяция следа, грань, оптика, σ.

Одно тело на весь дом у каждой операции — здесь они и живут. Законы и цена каждой —
`docs/vision-channel.md` и `docs/vision-field.md`.
"""
from __future__ import annotations

import math
import os

import numpy as np

_ME_KERNELS: dict = {}   # cached spatial Gabor quadrature pairs per (orientation) — frame-independent


def _grey(a):
    """RGB → серый. ОДНО определение живёт в сетчатке (`phase_visual.grey`) — яркость есть её канал
    наравне с полем и цветооппонентностью. Имя оставлено: им зовут из двух десятков мест."""
    from adapters.phase_visual import grey as _g
    return _g(a)

def _block_max(sem, hw):
    """В опорную сетку МАКСИМУМОМ по блоку — для МЕТОК и для БЛИЗОСТИ. Не средним."""
    a = np.asarray(sem)
    H, W = a.shape[0], a.shape[1]
    th, tw = int(hw[0]), int(hw[1])
    if (H, W) == (th, tw):
        return a
    sy, sx = max(1, H // th), max(1, W // tw)
    h, w = th * sy, tw * sx
    return a[:h, :w].reshape(th, sy, tw, sx).max(1).max(2).astype(a.dtype)

def q_per_px(width: int) -> float:
    """СКОЛЬКО ОБРАТНОЙ ДАЛЬНОСТИ В ОДНОМ ПИКСЕЛЕ ДИСПАРИТЕТА — весь перевод канала, одним числом."""
    from adapters.phase_visual import baseline as _base, eye_h as _eye_h, fov_deg as _fov
    f_px = (float(width) * 0.5) / max(math.tan(math.radians(float(_fov())) * 0.5), 1e-6)
    return float(_eye_h()) / max(f_px * float(_base()), 1e-12)

def _disparity_to_q(d):
    """ДИСПАРИТЕТ (px) → ОБРАТНАЯ ДАЛЬНОСТЬ `q` канала. Один множитель, и он же годится ошибке."""
    d = np.asarray(d, dtype=np.float32)
    return np.maximum(d * np.float32(q_per_px(d.shape[1])), np.float32(0.0))

def earned_q(disparity, sigma_px):
    """ДИСПАРИТЕТ ⊕ ЕГО σ → ВЕЛИЧИНА КАНАЛА ⊕ ЕЁ σ. → (q, σ_q), обе на сетке карты.

    Перевод ЛИНЕЕН, поэтому множитель у карты и у ошибки ОДИН — иначе они разъедутся молча.
    ⊗ Стоял в двух руках: ездовой тик и вход `see_object` (`twice_probe`, 08-26). Орган-то один
    (`_earned_disparity`), а перевод его ответа писался дважды."""
    if disparity is None:
        return None, None
    d = np.asarray(disparity)
    k = np.float32(q_per_px(np.shape(d)[1]))
    return (_disparity_to_q(d),
            np.broadcast_to(np.asarray(sigma_px, dtype=np.float32) * k,
                            np.shape(d)).astype(np.float32))


def _floor_q_rows(n_rows: int, n_cols: int, law):
    """ПРОФИЛЬ ПОЛА ПО СТРОКАМ, в величине канала: `q = tan θ = dy/f`. НИ ОДНОГО ОБЪЯВЛЕНИЯ СВЕРХ."""
    law = law or {}
    f_px = focal_px(law, n_cols)
    dy = np.arange(int(n_rows), dtype=float) - float(law["horizon_frac"]) * float(n_rows)
    return np.maximum(dy, 0.0) / max(f_px, 1e-9)

def mad_scale(x, centre=None) -> float:
    """МАСШТАБ РАЗБРОСА ПО МЕДИАНЕ — `median(|x − med|)`, устойчивый к выбросам. → число > 0.

    ⊗ Стоял руками в четырёх местах (`twice_probe`, 08-26): в разрезе областей, в разрыве размаха,
    в границе фактуры. Одна мерка — одно объявление, и `+1e-9` тоже одно."""
    a = np.asarray(x, dtype=float)
    m = float(np.median(a)) if centre is None else float(centre)
    return float(np.median(np.abs(a - m))) + 1e-9


def grey_stack(frames):
    """ОКНО КАДРОВ КАК СЕРАЯ СТОПКА — цветные переводятся, серые берутся как есть. → (T, H, W)."""
    return np.array([_grey(f) if np.ndim(f) == 3 else np.asarray(f, dtype=float) for f in frames],
                    dtype=float)


def _read_coherence(frames):
    """READING map — where TEXT sits, letters BRIGHT. STATIC form is the BASIS (how a human reads — no
    movement needed): dark ink on a light page is a contrast anomaly, seen at a glance. MOTION is an OVERLAY
    (Adelson-Bergen MT), used only where static contrast can't carry the text — a motion-defined captcha, or
    a still text a moving field would swamp. ONE map, the stronger source per pixel: static wins a page,
    motion a captcha (probe 2026-07-13, Igor «а как человек распознаёт без движения?» — статика первична,
    движение надстройка, как в V1: краёв даёт и сетчатка, и MT).

    ONE decision — is the field STILL or MOVING? A still page → STATIC contrast (inverted luminance, dark
    ink → bright). A moving field → MOTION energy (`_motion_energy_coherence`, which covers BOTH a
    motion-defined captcha AND a static text over a moving background — the coherence DIP). You don't read
    contrast off a boiling noise field, and you don't need motion off a still page; the world's own motion
    picks the organ, as in the eye."""
    from scipy.ndimage import gaussian_filter
    if frames is None or len(frames) == 0:
        return None
    full = np.array([(_grey(f) if np.ndim(f) == 3 else np.asarray(f, dtype=float))
                     for f in frames], dtype=float)
    T = full.shape[0]
    moved = (float((full - full.mean((1, 2), keepdims=True)).std(0).mean()) if T > 1 else 0.0)
    if moved > 0.5 and T >= 6:                           # the field MOVES → motion-defined / static-on-moving
        return _motion_energy_coherence(full)
    last = full[-1]                                      # the field is STILL → static contrast (a page)
    inv = 1.0 - last / (float(last.max()) + 1e-9)        # dark ink → bright, light page → ~0
    static = gaussian_filter(np.clip(inv - float(np.median(inv)), 0.0, None), 1.0)
    hi = float(static.max())
    return static / hi if hi > 1e-9 else None

def _feature_edge(d, frame, sigma=None, cue=None):
    """ГРАНИЦА — РАЗРЫВ ТОГО, ЧТО СЕТЧАТКА УЖЕ СЧИТАЕТ, В ЕЁ СОБСТВЕННОЙ ПЛОТНОСТИ."""
    arr = np.asarray(frame, dtype=float)
    if arr.ndim < 2 or arr.size == 0:
        return None
    g = np.asarray(_grey(arr), dtype=float)
    a, b = _opponent_field(arr)
    from scipy.ndimage import sobel
    cues = []
    for x in (g, np.asarray(a, float) + np.asarray(b, float)):
        if x.shape != g.shape:
            continue
        m = np.hypot(sobel(x, axis=1), sobel(x, axis=0))
        med = float(np.median(m))
        cues.append(m / (med + 1e-9))          # свои единицы — иначе громкий источник заглушит тихий
    if not cues:
        return None
    e = cues[0] if len(cues) == 1 else np.maximum(cues[0], cues[1])
    # ⭐ ЕСЛИ БАНК УЖЕ ОТВЕТИЛ — БЕРЁМ ЕГО ОТВЕТ, А НЕ ВЫВОДИМ ЗАНОВО. `cue` есть энергия ТОНКОЙ
    #   октавы, снятая на полном разрешении входа и приведённая на углы Ψ. Здешние `sobel` считают
    #   то же самое по УЖЕ пере-сэмплированному виду — то есть выводят свой вход.
    #   Мерено (AUC против шва класса, те же клетки, допуск 2): банк 0.7606 · этот вывод 0.6409.
    # ⊗ ПОДМЕНЯТЬ ВЫВОД ОТВЕТОМ БАНКА НЕЛЬЗЯ, И ЭТО МЕРЕНО: у банка распределение УЗКОЕ (MAD 1.27
    #   при медиане 3.22), а бар `med + √(2·ln n)·1.4826·MAD` устроен под ТЯЖЁЛЫЙ ХВОСТ — он выходит
    #   11.75 при максимуме энергии 8.57, и грань метит РОВНО НОЛЬ клеток. Свидетельства
    #   ОБЪЕДИНЯЮТСЯ, каждое в своей мере: громко сказал любой — значит граница.
    if cue is not None and np.shape(cue) == np.shape(e):
        _c = np.asarray(cue, float)
        _f = np.isfinite(_c)
        if _f.any():
            _m = float(np.median(_c[_f])) or 1e-9
            e = np.maximum(e, np.where(_f, _c / _m, 0.0))
    med = float(np.median(e))
    mad = float(np.median(np.abs(e - med))) or 1e-9
    _k = math.sqrt(2.0 * math.log(max(e.size, 3)))
    out = e > (med + _k * 1.4826 * mad)        # тот же закон разрыва, что у скалярной ветки
    _dd = np.asarray(d, dtype=float)
    if _dd.shape == out.shape:
        # ⊙ ОБРЫВ СПРАШИВАЕТ ОДНО ТЕЛО — `surface_break`, в единицах СОБСТВЕННОЙ σ клетки.
        if sigma is not None and np.shape(sigma) == _dd.shape:
            _brk = surface_break(_dd, sigma)
        else:
            _dg = np.hypot(sobel(_dd, axis=1), sobel(_dd, axis=0))
            _dm = float(np.median(_dg))
            _dmad = float(np.median(np.abs(_dg - _dm))) or 1e-9
            _brk = _dg > (_dm + _k * 1.4826 * _dmad)
        from scipy.ndimage import binary_dilation as _bd
        out = out & _bd(_brk, iterations=3)
    out = _close_gaps(out, g, d.size)
    if out.shape != d.shape:                   # в сетку глубины — ближайшим, край дискретен
        yi = np.linspace(0, out.shape[0] - 1, d.shape[0]).astype(int)
        xi = np.linspace(0, out.shape[1] - 1, d.shape[1]).astype(int)
        out = out[np.ix_(yi, xi)]
    return out

def _close_gaps(edge, g, frame_px, min_frac: float = 0.006):
    """СО-ЛИНЕЙНОЕ ЗАМЫКАНИЕ: разрыв заполняется, только если по ОБЕ стороны вдоль ОДНОЙ линии есть
    край."""
    from scipy.ndimage import sobel
    E = np.asarray(edge, bool)
    if not E.any():
        return E
    L = max(2, int(round(np.sqrt(min_frac * float(frame_px)) / float(os.environ.get('CLOSE_DIV', 8.0)))))
    gx = sobel(np.asarray(g, dtype=float), axis=1)
    gy = sobel(np.asarray(g, dtype=float), axis=0)
    # ориентация ЛИНИИ (⊥ градиенту), квантованная в четыре направления — столько и различает решётка
    th = (np.arctan2(gy, gx) + np.pi / 2.0) % np.pi
    q = np.round(th / (np.pi / 4.0)).astype(int) % 4
    bridge = np.zeros(E.shape, bool)
    for o, (dy, dx) in enumerate(((0, 1), (1, 1), (1, 0), (1, -1))):
        Eo = E & (q == o)
        if not Eo.any():
            continue
        fwd = np.zeros(E.shape, bool)
        bwd = np.zeros(E.shape, bool)
        for s in range(1, L + 1):
            fwd |= _shift(Eo, s * dy, s * dx)          # линия ПРОДОЛЖАЕТСЯ впереди
            bwd |= _shift(Eo, -s * dy, -s * dx)        # …и позади
        bridge |= fwd & bwd & (q == o)                 # достраиваем ТОЛЬКО между двумя концами одной линии
    return E | bridge

def _opponent_field(rgb):
    """Оппонентные каналы поля — тот же `_opponent`, что несёт грань «цвет»."""
    arr = np.asarray(rgb, dtype=float)
    if arr.ndim != 3 or arr.shape[2] < 3:
        z = np.zeros(arr.shape[:2])
        return z, z
    if float(arr[..., :3].max()) > 1.0:
        arr = arr / 255.0
    from adapters.phase_chromatic import _opponent
    return _opponent(arr[..., :3])

def _up_mask(m, hw):
    """Маска из единиц окна обратно в пиксели кадра — повтором, без интерполяции."""
    a = np.asarray(m)
    th, tw = int(hw[0]), int(hw[1])
    ky = max(1, -(-th // a.shape[0]))
    kx = max(1, -(-tw // a.shape[1]))
    return np.repeat(np.repeat(a, ky, axis=0), kx, axis=1)[:th, :tw]


def _floor_disparity(dy_px, eye_h: float, base_m: float):
    """ТРЕТЬЯ ДВЕРЬ К ТОМУ ЖЕ ТЕЛУ: профиль пола в ДИСПАРИТЕТЕ, а не в близости."""
    return base_m * dy_px / max(float(eye_h), 1e-6)


def _floor_q_angles(th_y):
    """Профиль пола по УГЛУ, в величине канала: `q = tan θ`. Та же физика, что у `_floor_q_rows`,
    записанная без `f` и без номера строки, поэтому переживает сетку, чей шаг непостоянен."""
    return np.maximum(np.tan(np.asarray(th_y, dtype=float)), 0.0)

def _motion_energy_coherence(full, ds: int = 1):
    """MT direction-coherence anomaly (Adelson-Bergen motion-energy, no cv2) — the MOTION half of reading.
    Text where movement-coherence DEVIATES from the field: a motion-defined glyph in noise (a coherence
    PEAK) or a still glyph over a moving field (a DIP). Downsampled for cost; returns a [0,1] map at the
    FULL frame size, or None if the window is still (nothing moves → no motion signal)."""
    from scipy.ndimage import gaussian_filter
    from scipy.signal import fftconvolve
    from PIL import Image
    st = full[:, ::ds, ::ds].astype(float)
    st = st - st.mean((1, 2), keepdims=True)
    T, H, W = st.shape
    if H < 8 or W < 8 or float(st.std()) < 1e-3:         # a still window has no motion to read
        return None
    tt = np.arange(-4, 5)                                # temporal quadrature — fast(odd)/slow(even) → direction
    tcos = (np.exp(-tt ** 2 / 8.0) * np.cos(2 * np.pi * 0.18 * tt))[:, None, None]
    tsin = (np.exp(-tt ** 2 / 8.0) * np.sin(2 * np.pi * 0.18 * tt))[:, None, None]
    if not _ME_KERNELS:
        # Ядро БЕРЁТСЯ У БАНКА, а не пишется второй раз: чётная и нечётная половины суть
        # действительная и мнимая части одного комплексного габора (`twice_probe`, 08-26).
        from adapters.phase_visual import _gabor
        for th in (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
            g = _gabor(th, 0.28, sigma=3.0, size=13)
            _ME_KERNELS[th] = (g.real, g.imag)
    vx = np.zeros((H, W)); vy = np.zeros((H, W)); tot = np.zeros((H, W))
    for th, (ge, go) in _ME_KERNELS.items():
        # ONE batched FFT over the whole stack (axes 1,2 = space), then a batched temporal convolution.
        se = fftconvolve(st, ge[None], mode="same", axes=(1, 2))
        so = fftconvolve(st, go[None], mode="same", axes=(1, 2))
        a = fftconvolve(se, tcos, mode="same", axes=0); b = fftconvolve(so, tsin, mode="same", axes=0)
        c2 = fftconvolve(so, tcos, mode="same", axes=0); d = fftconvolve(se, tsin, mode="same", axes=0)
        e_pos = ((a - b) ** 2 + (c2 + d) ** 2).mean(0)
        e_neg = ((a + b) ** 2 + (c2 - d) ** 2).mean(0)
        net = e_pos - e_neg
        vx += net * np.cos(th); vy += net * np.sin(th)
        tot += e_pos + e_neg
    coh = gaussian_filter(np.sqrt(vx ** 2 + vy ** 2) / (tot + 1e-6), 2.0)
    rm = np.abs(coh - float(np.median(coh)))             # the coherence anomaly (peak OR dip)
    lo, hi = float(rm.min()), float(rm.max())
    if hi <= lo:
        return None
    rm = (rm - lo) / (hi - lo)
    Hf, Wf = full.shape[1], full.shape[2]
    if (H, W) != (Hf, Wf):
        rm = np.asarray(Image.fromarray((rm * 255).astype("uint8")).resize((Wf, Hf), Image.BILINEAR), float) / 255.0
    return rm

def _shift(a, dy, dx):
    """Сдвиг булевой карты без обёртывания — то, чего `np.roll` не умеет."""
    out = np.zeros_like(a)
    H, W = a.shape
    y0, y1 = max(0, dy), min(H, H + dy)
    x0, x1 = max(0, dx), min(W, W + dx)
    if y0 < y1 and x0 < x1:
        out[y0:y1, x0:x1] = a[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
    return out


def fovea_deg() -> float:
    """УГЛОВОЙ РАДИУС ФОВЕИ — СВОЙСТВО ГЛАЗА (`saccade.FOVEA_DEG`), одно на все сетки."""
    from process.saccade import FOVEA_DEG
    return float(FOVEA_DEG)


_OPTIC_MEMO: dict = {}      # (optics, grid size) -> (focal, vanishing point)


def focal_px(law, width) -> float:
    """ФОКУС ИСТОЧНИКА В ПИКСЕЛЯХ — единственное место, где он выводится из поля зрения.

    `width` в пикселях даёт фокус в пикселях; `width = 1` — в ДОЛЯХ ширины, тем же законом.
    ⊗ Вывод стоял в ДВЕНАДЦАТИ местах пяти файлов (`twice_probe`, 08-26) — дублировался не расчёт,
    а его ВХОД, и всякая смена закона расходилась молча."""
    return 0.5 * float(width) / max(math.tan(math.radians(float((law or {})["fov_deg"])) * 0.5), 1e-9)


def optic_frame(law, hw):
    """ОПТИКА ИСТОЧНИКА ОДНИМ ЧТЕНИЕМ — (фокус в пикселях, точка схода: столбец, строка).

    ⭐ ОПТИКА ЕСТЬ СВОЙСТВО ИСТОЧНИКА И СЕТКИ, А НЕ РАСЧЁТ ПОТРЕБИТЕЛЯ (08-26). Мерено
    `redundancy_probe`: у тракта ЧЕТЫРЕ разные оптики (по одной на сетку), а выводились они 248 раз
    за 12 кадров — потребитель возвращался к ЗАКОНУ вместо того, чтобы получить готовое. Здесь они
    объявляются один раз на пару (оптика, размер): вывести их дважды значит завести место, где два
    одинаковых ответа могут разойтись.
    ⊙ Ключ — сами объявленные числа, а не сам словарь: закон приходит новым объектом каждый кадр."""
    h, w = int(hw[0]), int(hw[1])
    law = law or {}
    key = (float(law["fov_deg"]), float(law["heading_frac"]), float(law["horizon_frac"]), h, w)
    got = _OPTIC_MEMO.get(key)
    if got is None:
        if len(_OPTIC_MEMO) > 64:          # источников у дома единицы; расти этому незачем
            _OPTIC_MEMO.clear()
        got = _OPTIC_MEMO[key] = (focal_px(law, w), key[1] * w - 0.5, key[2] * h)
    return got


def footprint_edges(law, th_y, th_x, hw):
    """СЛЕД КЛЕТКИ В ПИКСЕЛЯХ ИСТОЧНИКА — границы, а не центры. Одно тело на всех читателей.
    → `(y0, y1, x0, x1)`: нижняя и верхняя граница по каждой оси, ПОКЛЕТОЧНО.

    ⭐⭐⭐⭐ СЛЕДЫ НАКЛАДЫВАЮТСЯ, И ЭТО ФИЗИКА, А НЕ ДОПУСК. Клетка, чей угловой шаг УЖЕ пикселя,
    читает пиксель, в который попал её центр: источник об этом направлении ЗНАЕТ, и вернуть `nan`
    значит выдумать дыру там, где есть ответ — только грубый. Насколько грубый, говорит `res_view`,
    и потребитель решает сам. Разница между «тихо подставить» и «ответить и пометить» и есть
    паспорт.

    ⊗⊗⊗⊗ ПРЕЖДЕ ЗДЕСЬ СТОЯЛ ОДНОПРОХОДНЫЙ `e[1:] = max(e[1:], e[:-1] + 1)` — попытка дать каждой
    клетке хотя бы пиксель. Он чинил лишь ПЕРВУЮ клетку пробега (сравнение шло с ИСХОДНЫМ соседом,
    а не с уже поправленным), остальные оставлял с нулевой шириной, и финальный зажим к краю кадра
    отнимал даже её. Мерено (`grid_truth`, продакшенный путь, периферия накормлена): **12.9% клеток
    без вида**, и не по краям, а КРЕСТОМ ЧЕРЕЗ ФОВЕЮ — сетка раздельна по осям, поэтому
    фовейно-мелкая строка тянется через все столбцы, и за острым конусом её нечем заполнить.

    ⚠⚠ И РОВНО ЗДЕСЬ РАЗЛИЧАЮТСЯ ДВА «НЕТ», КОТОРЫЕ ЗАЖИМ СЛИВАЛ В ОДНО: **клетка МЕЛЬЧЕ пикселя**
    (внутри кадра — источник знает, отдаёт грубо) и **клетка ВНЕ КАДРА** (не знает вовсе). Первая
    редакция правки зажала `lo` к `n-1` для всех — и клетка за конусом получила КРАЕВОЙ пиксель
    источника. Острая камера, будучи точнее, выиграла отбор по всему полю: периферия 37% → 0%,
    наклон земли 0.956 → 0.629. ⇒ пиксель добирается только тому, чей след КАДР ПЕРЕСЕКАЕТ."""
    h, w = int(hw[0]), int(hw[1])
    f, cx, cy = optic_frame(law, hw)
    xs = f * np.tan(np.asarray(th_x, dtype=float)) + cx
    ys = f * np.tan(np.asarray(th_y, dtype=float)) + cy

    def _e(c, n):
        m = np.empty(len(c) + 1)
        m[1:-1] = 0.5 * (c[1:] + c[:-1])
        m[0] = c[0] - 0.5 * (c[1] - c[0])
        m[-1] = c[-1] + 0.5 * (c[-1] - c[-2])
        m = np.round(m)
        touches = (m[1:] > 0) & (m[:-1] < n)
        lo = np.clip(m[:-1], 0, n).astype(np.int64)
        hi = np.clip(m[1:], 0, n).astype(np.int64)
        lo = np.where(touches, np.minimum(lo, n - 1), lo)
        return lo, np.where(touches, np.maximum(hi, lo + 1), hi)

    return _e(ys, h) + _e(xs, w)


def rect_sums(m, ey0, ey1, ex0, ex1):
    """Суммы по прямоугольным следам — интегральной картиной: один проход, четыре обращения на
    клетку. Ось батча (ориентации, октавы) идёт ПЕРВОЙ и не стоит ничего.
    ⊙ Границы приходят ПАРАМИ, а не одним рядом рёбер: следы соседей МОГУТ НАКЛАДЫВАТЬСЯ, и
    интегральной картине это не стои́т ничего — она читает четыре угла, чьи бы они ни были."""
    a = np.asarray(m)
    fl = a.reshape((-1,) + a.shape[-2:]) if a.ndim > 2 else a[None]
    h, w = fl.shape[-2], fl.shape[-1]
    s = np.zeros(fl.shape[:-2] + (h + 1, w + 1), dtype=fl.dtype)
    np.cumsum(np.cumsum(fl, -2), -1, out=s[..., 1:, 1:])
    out = (s[..., ey1[:, None], ex1[None, :]] - s[..., ey0[:, None], ex1[None, :]]
           - s[..., ey1[:, None], ex0[None, :]] + s[..., ey0[:, None], ex0[None, :]])
    return out.reshape(a.shape[:-2] + out.shape[-2:]) if a.ndim > 2 else out[0]


def gather_angles(field, law, th_y, th_x, weight=None, prior=None, span=None, tune=None):
    """⭐⭐⭐⭐⭐ КЛЕТКА ОТВЕЧАЕТ ПИКОМ СВОЕЙ ПОПУЛЯЦИИ, А НЕ СРЕДНИМ ПО СЛЕДУ."""
    a = np.asarray(field, dtype=np.float32)
    h, w = a.shape[0], a.shape[1]
    ey0, ey1, ex0, ex1 = footprint_edges(law, th_y, th_x, (h, w))
    ok = np.isfinite(a)
    wt = np.where(ok, 1.0 if weight is None else np.nan_to_num(np.asarray(weight, float)), 0.0)
    wt = (np.maximum(wt, 0.0) + 1e-12).astype(np.float32)
    # ⭐⭐⭐⭐ ПОПУЛЯЦИЯ СТРОИТСЯ НА ОСТАТКЕ ОТ ПОВЕРХНОСТИ, А НЕ НА САМОЙ ВЕЛИЧИНЕ.
    pr = None if prior is None else np.nan_to_num(np.asarray(prior, dtype=float))
    if pr is not None:
        pr = np.broadcast_to(pr.reshape(-1, 1) if pr.ndim == 1 else pr, a.shape)
    a = a if pr is None else (a - pr)
    ok = ok & np.isfinite(a)
    _sp = None if span is None else float(span)
    _s = (np.asarray(weight, float) if weight is not None else None)
    _sig = None
    if _s is not None and np.isfinite(_s).any():
        _sig = float(np.nanmedian(1.0 / np.sqrt(np.maximum(_s[np.isfinite(_s) & (_s > 0)], 1e-12))))
    if _sig is None or not np.isfinite(_sig) or _sig <= 0:
        # ⚠ БЕЗ ПАСПОРТА КАНАЛА ШАГ БЕРЁТСЯ ТАК, ЧТОБЫ ДИАПАЗОН НАКРЫЛ САМУ ВЕЛИЧИНУ: настроенные
        _sig = (float(np.nanmax(a[ok]) - np.nanmin(a[ok])) / 24.0) if ok.any() else 1.0
    step = max(_sig, 1e-9)
    nb = 24 if (_sp is None or not np.isfinite(_sp) or _sp <= 0) else int(
        np.clip(round(2.0 * _sp / step), 3, 4096))
    _c0 = 0.0 if pr is not None else (float(np.median(a[ok])) if ok.any() else 0.0)
    lo = _c0 - 0.5 * nb * step               # ⊙ популяция стои́т ВОКРУГ поверхности, а не вокруг кадра
    idx = np.clip(np.floor((np.nan_to_num(a, nan=_c0) - lo) / step).astype(np.int64), 0, nb - 1)

    def _rect(m):
        return rect_sums(np.asarray(m, dtype=np.float32), ey0, ey1, ex0, ex1)

    # ⊙ ОБРАТНЫЙ ХОД — ПИКСЕЛЬ → ЕГО КЛЕТКА, и он обязан быть РАЗБИЕНИЕМ: население строится
    #   счётом, и пиксель, попавший в две корзины, посчитается дважды. Следы накладываются, а
    #   разбиение остаётся по нижним границам — они монотонны, потому что `tan` монотонен.
    _ry = np.clip(np.searchsorted(ey0[1:], np.arange(h), side="right"), 0, len(ey0) - 1)
    _rx = np.clip(np.searchsorted(ex0[1:], np.arange(w), side="right"), 0, len(ex0) - 1)
    _lin = ((_ry[:, None] * len(ex0) + _rx[None, :]) * nb + idx).ravel()
    pop = np.bincount(_lin, weights=wt.ravel().astype(np.float64),
                      minlength=len(ey0) * len(ex0) * nb
                      ).reshape(len(ey0), len(ex0), nb).transpose(2, 0, 1)
    tot = pop.sum(0)
    _tw = 0.0 if tune is None else float(tune) / step        # полуширина лепестка, в корзинах
    act = pop
    if np.isfinite(_tw) and _tw >= 1.0:
        _off = np.arange(-int(_tw), int(_tw) + 1)
        act = np.zeros_like(pop)
        for _j in _off:
            _wj = 0.5 * (1.0 + math.cos(math.pi * float(_j) / _tw))
            if _wj <= 0.0:
                continue
            act[max(0, _j): nb - max(0, -_j)] += _wj * pop[max(0, -_j): nb - max(0, _j)]
    k = np.argmax(act, axis=0)
    _b = np.arange(nb, dtype=float)[:, None, None]
    _lobe = (np.abs(_b - k[None].astype(float)) <= max(_tw, 1.5))
    _lw = np.maximum((act * _lobe).sum(0), 1e-12)
    cen = (act * _lobe * _b).sum(0) / _lw
    val = lo + (cen + 0.5) * step
    if pr is not None:                       # ⊙ поверхность возвращается на место
        val = val + _rect(np.where(ok, pr, 0.0)) / np.maximum(_rect(ok.astype(float)), 1e-12)
    # ⊙ ПУСТО ТЕПЕРЬ ОДНО, А НЕ ДВА. Прежде спрашивалась ещё и нулевая площадь следа — с тех пор
    #   как след не вырождается, вопрос сводится к населению: клетка молчит, когда ей ДОСТАЛОСЬ
    #   ноль пикселей разбиения, а не когда у неё не нашлось следа.
    return np.where(tot <= 0, np.nan, val)


def _box_sum(a, n: int):
    """Сумма по окну `n×n` клеток — двумя `cumsum`, без цикла и без чужой библиотеки."""
    a = np.asarray(a, dtype=np.float64)
    h, w = a.shape[0], a.shape[1]
    r = n // 2
    c = np.zeros((h + 1, w + 1), dtype=np.float64)
    c[1:, 1:] = np.cumsum(np.cumsum(a, axis=0), axis=1)
    y0 = np.clip(np.arange(h) - r, 0, h)[:, None]
    y1 = np.clip(np.arange(h) + r + 1, 0, h)[:, None]
    x0 = np.clip(np.arange(w) - r, 0, w)[None, :]
    x1 = np.clip(np.arange(w) + r + 1, 0, w)[None, :]
    return c[y1, x1] - c[y0, x1] - c[y1, x0] + c[y0, x0]


def own_error(q, sigma_channel, span: int = 17):
    """СОБСТВЕННАЯ ОШИБКА КЛЕТКИ — ЕЁ НЕВЯЗКА С ОКРЕСТНОСТЬЮ, А НЕ ШИРИНА СВОЕЙ НАСТРОЙКИ."""
    q = np.asarray(q, dtype=float)
    ok = np.isfinite(q).astype(float)
    qz = np.where(np.isfinite(q), q, 0.0)
    k = math.sqrt(math.pi / 2.0)

    def _mu(n):
        n = max(3, int(n) | 1)
        return _box_sum(qz, n) / np.maximum(_box_sum(ok, n), 1.0)

    mu1, mu2 = _mu(span), _mu(3 * int(span))
    own = (k * np.abs(q - mu1)) ** 2 + (k * np.abs(mu1 - mu2)) ** 2
    s0 = np.asarray(sigma_channel, dtype=float)
    s0 = np.where(np.isfinite(s0), s0, 0.0)
    return np.sqrt(np.where(np.isfinite(q), own, 0.0) + s0 ** 2)


def surface_break(q, sigma):
    """ОБРЫВ — СОСЕДИ РАСХОДЯТСЯ ЗА СВОЮ σ. Одно тело на весь дом. → маска."""
    q = np.asarray(q, dtype=float)
    sg = np.asarray(sigma, dtype=float)
    if sg.shape != q.shape:
        return np.zeros(q.shape, bool)
    rng = np.zeros(q.shape)
    for a, b in ((q[1:, :], q[:-1, :]), (q[:, 1:], q[:, :-1])):
        d = np.abs(np.nan_to_num(a - b))
        if a.shape[0] < q.shape[0]:
            rng[1:, :] = np.maximum(rng[1:, :], d)
            rng[:-1, :] = np.maximum(rng[:-1, :], d)
        else:
            rng[:, 1:] = np.maximum(rng[:, 1:], d)
            rng[:, :-1] = np.maximum(rng[:, :-1], d)
    with np.errstate(invalid="ignore"):
        return np.isfinite(sg) & (rng > math.sqrt(2.0) * sg)


def resolvability(value, noise):
    """РАЗРЕШИМОСТЬ — «во сколько раз величина крупнее собственной ошибки», в долях 0..1."""
    import numpy as _np
    v = _np.abs(_np.asarray(value, dtype=float))
    e = _np.asarray(noise, dtype=float)
    return _np.clip(1.0 / (1.0 + e / _np.maximum(v, 1e-9)), 0.0, 1.0)

# ⊙ УГЛЫ ОБЪЯВЛЯЕТ СЕТЧАТКА, и теперь они живут здесь же. Прежде объявление стояло в
#   `eye_field` — у ПОЛЯ, — и всякий, кому нужны были углы, шёл за ними к полю.
def _half_axis(thf: float, s0: float, ext: float) -> np.ndarray:
    """ОДНА ПОЛОВИНА ОСИ от фовеи наружу: `θ(u) = thf·(e^{u·k} − 1)`, `k = ln(1 + ext/thf)`."""
    if not (ext > 1e-9) or not (thf > 0.0) or not (s0 > 0.0):
        return np.zeros(0, dtype=float)
    k = math.log1p(ext / thf)
    n = max(1, int(round((thf / s0) * k)))
    v = np.linspace(0.0, 1.0, n + 1)[1:]
    return thf * np.expm1(v * k)


def retina_angles(fovea_deg, step0_deg, ext_l, ext_r, ext_u, ext_d, pose=(0.0, 0.0)):
    """УГЛЫ СЕТЧАТКИ — ЕДИНСТВЕННОЕ МЕСТО, ГДЕ ОНИ ОБЪЯВЛЯЮТСЯ. → (углы строк, углы столбцов)."""
    thf = math.radians(max(float(fovea_deg), 1e-3))
    s0 = math.radians(max(float(step0_deg), 1e-4))
    th_x = np.concatenate([-_half_axis(thf, s0, float(ext_l))[::-1],
                           np.zeros(1), _half_axis(thf, s0, float(ext_r))])
    th_y = np.concatenate([-_half_axis(thf, s0, float(ext_u))[::-1],
                           np.zeros(1), _half_axis(thf, s0, float(ext_d))])
    return th_y + float(pose[0]), th_x + float(pose[1])


def world_x(z, th_x):
    """ПОПЕРЕЧНАЯ КООРДИНАТА КЛЕТКИ — `X = Z·tan θ`, и ЕДИНСТВЕННОЕ её объявление.

    ⊗⊗⊗⊗ ФОРМА СТОЯЛА В ТРЁХ МЕСТАХ И ЛОМАЛАСЬ ВО ВСЕХ ТРЁХ ОДИНАКОВО. Где земля не приходит
    вовсе (горизонт и выше), `Z = inf`, и произведение даёт `inf·0 = nan` в столбце курса и `±inf`
    в прочих. Ни то, ни другое не есть точка мира — а поле усредняло их в луч, и план получал
    точку-nan, на которой `int(nan)` валил построение целиком. При 90° таких клеток мало и обвал
    случался редко; при 150° он стал каждым кадром.
    ⊙ ФИЗИКА, А НЕ ЗАЖИМ: у клетки, до которой земля НЕ ДОХОДИТ, поперечной координаты НЕТ.
    Она возвращается `nan` — и тот, кто её читает, обязан считать такую клетку отсутствующей,
    а не подставлять число.
    """
    _z = np.asarray(z, float)
    if _z.ndim == 1:
        _z = _z[:, None]
    _t = np.tan(np.asarray(th_x, float))[None, :]
    out = np.full(np.broadcast_shapes(_z.shape, _t.shape), np.nan)
    np.multiply(_z, _t, out=out, where=np.isfinite(_z))
    return out

def gather_mean(field, law, th_y, th_x):
    """СРЕДНЕЕ ПО СЛЕДУ КЛЕТКИ — тот же интеграл, что у популяции, но для величин, у которых вопрос
    не «какая мода», а «сколько тут в среднем»: вид, метки, маски.

    ⊗⊗⊗⊗ ВИД БРАЛСЯ ТОЧКОЙ, А ДАЛЬНОСТЬ — ИНТЕГРАЛОМ, то есть на ОДНОЙ сетке жили ДВА закона
    выборки. Рецептивное поле интегрирует; цена точки мерена: медиана 0.5%, p90 12.8%, а на 10°
    эксцентриситета 21.4% — и растёт наружу, ровно туда, где живёт периферия.
    ⊙ `nan` в источнике не участвует и не отравляет: делится на ЧИСЛО КОНЕЧНЫХ в следе, а пустой
    след честно отдаёт `nan`."""
    a = np.asarray(field, dtype=float)
    ey0, ey1, ex0, ex1 = footprint_edges(law, th_y, th_x, a.shape[:2])
    ok = np.isfinite(a)
    num = rect_sums(np.where(ok, a, 0.0).astype(np.float32), ey0, ey1, ex0, ex1)
    den = rect_sums(ok.astype(np.float32), ey0, ey1, ex0, ex1)
    return np.where(den > 0.0, num / np.maximum(den, 1e-9), np.nan)
