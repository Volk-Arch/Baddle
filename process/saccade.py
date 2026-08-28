"""Куда смотреть: карта заметности, радиус фовеи, удержание взгляда и скан страницы.

Взгляд есть УДЕРЖИВАЕМОЕ состояние, а не argmax по стопке: соперник должен победить держащего в
его же разбросе кадра (`hold_gaze`). Заметность — только холодный старт; в проде побуждает
собственное незнание (`video._gaze_priority`).
"""
from __future__ import annotations

import numpy as np


_PRIO_GEOM: dict = {}


def _cell_of_pixel(shape, fov_deg: float = 90.0):
    """ОБРАТНАЯ СЕТЧАТКА: какой клетке принадлежит каждый пиксель. Кэш по форме кадра.

    Это точный обратный ход `Eye._grid`, а не приближение: угол пикселя берётся тем же фокусом,
    кольцо — теми же границами `θ(u) = thf·(e^{uk} − 1)`, спица — тем же шагом меридиана."""
    h, w = int(shape[0]), int(shape[1])
    hit = _PRIO_GEOM.get((h, w, round(float(fov_deg), 3)))
    if hit is not None:
        return hit
    from adapters.eye import default_eye, SPOKES
    eye = default_eye()
    half = np.radians(float(fov_deg)) * 0.5
    f = (w * 0.5) / np.tan(half)
    _, edge = eye._angles()          # углы у ТЕЛА, не у кадра
    yy, xx = np.mgrid[0:h, 0:w]
    tx = np.arctan((xx - w * 0.5) / f)
    ty = np.arctan((h * 0.5 - yy) / f)
    ecc = np.hypot(tx, ty)
    ang = np.arctan2(ty, tx) % (2 * np.pi)
    r = np.clip(np.searchsorted(edge, ecc) - 1, 0, eye.rings - 1)
    sp = (np.round(ang / (2 * np.pi / SPOKES)).astype(int)) % SPOKES
    out = (r, sp)
    if len(_PRIO_GEOM) < 8:
        _PRIO_GEOM[(h, w, round(float(fov_deg), 3))] = out
    return out


def priority_map(frame: np.ndarray, prev: "object | None" = None,
                 sight: "object | None" = None) -> np.ndarray:
    """ЛАНДШАФТ, ПО КОТОРОМУ САККАДНОЕ ПОЛЕ ИЩЕТ СВОЙ ЕДИНСТВЕННЫЙ МИНИМУМ — из мод САМОГО ГЛАЗА.

    ⊗⊗⊗⊗ ЗДЕСЬ СТОЯЛА СМЕСЬ, ПОДОБРАННАЯ РУКОЙ: яркостный контраст ⊕ насыщенность ⊕ движение ⊕
    центральный сдвиг, каждое нормировалось «чтобы никто не давил», и ни одна из четырёх величин не
    принадлежала органу зрения. Это ровно тот класс, ради снятия которого глаз и переписан: четыре
    именованные вещи вместо одного отношения.
    ⊙ Салиентность есть СОБСТВЕННАЯ энергия клетки (Σ|z| по ориентациям) — та самая, которой глаз
    отвечает на всё остальное. Цвет входит сам: оппонентность лежит на тех же клетках.
    ⊙ ДВИЖЕНИЕ — то же БИЕНИЕ, что и у пары глаз, только во ВРЕМЕНИ: `z(t)·conj(z(t−1))`. Отдельного
    органа движения для этого не нужно, и центральный сдвиг не нужен тоже: он был подпоркой под
    равномерную сетчатку, а у лог-полярной центр и так подробнее краёв по построению.
    ⊙ Карта отдаётся В ПИКСЕЛЯХ, потому что ею живут `hold_gaze`, тяга ожидания и торможение
    возврата; перевод — точный обратный ход сетчатки (`_cell_of_pixel`).
    ⊗⊗ И ВЗГЛЯД СЮДА ТЕПЕРЬ ПРИНОСЯТ, А НЕ ВЫВОДЯТ ЗАНОВО. Здесь стояло `eye.look(кадр)` ДВАЖДЫ —
    раз на энергию, раз на биение, — и каждый звал разложение источника с нуля: четыре разложения
    кадра на тик там, где физика требует одного. `sight`/`prev` — уже снятые взгляды этого и
    прошлого кадра; их же берёт сведение как предсаккадную периферию."""
    from adapters.eye import default_eye
    a = np.asarray(frame)
    if a.ndim < 2:
        return np.zeros((1, 1))
    s_now = sight if sight is not None else default_eye().look(a)
    sal = s_now.salience.astype(float)
    if (prev is not None and getattr(prev, "z", None) is not None
            and prev.z.shape == s_now.z.shape):
        sal = sal + np.abs(s_now.z * np.conj(prev.z)).sum(axis=2)   # биение во времени = движение
    r, sp = _cell_of_pixel(a.shape[:2])
    m = sal[r, sp]
    lo, hi = float(m.min()), float(m.max())
    return (m - lo) / (hi - lo) if hi > lo else np.zeros_like(m)


def fovea_radius(shape, law) -> float:
    """Радиус фовеи В ПИКСЕЛЯХ этой сетки — из угла САМОЙ СЕТЧАТКИ, а не из оптики Ψ.

    ⊙ Фовея есть внутренняя треть колец (`_BAND_EDGES`), то есть та же граница, по которой глаз
    делит слот на полосы; брать её у чужого органа значило бы завести вторую фовею."""
    import math as _m
    from adapters.eye import default_eye, focal_px, _BAND_EDGES
    fov = float((law or {}).get("fov_deg", 90.0))
    _, edge = default_eye()._angles()      # углы у ТЕЛА, не у кадра
    f = focal_px(fov, int(shape[1]))       # ⊙ фокус — ОДНИМ телом закона (`adapters/eye`)
    return max(f * _m.tan(float(edge[_BAND_EDGES[1]])), 1.0)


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
            prev: "object | None" = None,
            fovea_px: "tuple[int, int] | None" = None,
            bias: "tuple[float, float, float] | None" = None,
            hold: "dict | None" = None,
            gaze: "tuple[float, float] | None" = None,
            sight: "object | None" = None):
    """Jump the fovea across the priority map; foveate (recognise) each fixation;
    inhibit-of-return."""
    a = np.asarray(frame)
    H, W = a.shape[:2]
    # ⊗⊗⊗⊗ ЗДЕСЬ СТОЯЛО `fovea_px = (79, 102)` УМОЛЧАНИЕМ, И ПЕРЕДАВАТЬ ЕГО НЕ БЫЛО НИКОМУ — то
    # есть ВСЯКИЙ живой скан жил на этой паре. Два назначенных числа в органе, у которого фовея
    # ВЫВОДИТСЯ (`fovea_radius` — угол внутренней трети колец, взятый у самой сетчатки), и они
    # НЕ ДВИГАЛИСЬ ВМЕСТЕ С МИРОМ: 79×102 и на кадре 512, и на 1024, и на 2048.
    #     выведено:  12.87 px на 1024 · 6.44 на 512 · 25.75 на 2048
    #     зашито:    полу-стороны 39.5 и 51 — ВТРОЕ и ВЧЕТВЕРО шире, при любом источнике
    # ⚠⚠ И ЦЕНА НЕ КОСМЕТИЧЕСКАЯ, ПОТОМУ ЧТО ЭТИМ ЖЕ ЧИСЛОМ ЗАДАН РАДИУС ВОЗВРАТНОГО ТОРМОЖЕНИЯ
    # (`_ry`/`_rx` ниже): скан гасил вокруг каждой фиксации область втрое-вчетверо больше фовеи и
    # оттого ПЕРЕПРЫГИВАЛ вещи. Вырезка `crop` — только картинка для мозаики, а IOR — восприятие.
    if fovea_px is None:
        _r = fovea_radius(a.shape, None)
        fovea_px = (int(round(2.0 * _r)), int(round(2.0 * _r)))   # квадратна, как и клетка сетчатки
    fh, fw = max(1, min(int(fovea_px[0]), H)), max(1, min(int(fovea_px[1]), W))
    _chooses = gaze is None or int(n_fixations) > 1
    prio = priority_map(a, prev, sight) if _chooses else None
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
        if prio is None:
            break                       # ⊙ одна фовея по названному взгляду — возвращать некуда
        # ⭐ ВОЗВРАТНОЕ ТОРМОЖЕНИЕ — РАДИУС ВЫВЕДЕН У ОРГАНА (`fovea_radius`), НО ЕДИНИЦА ПИКСЕЛЬНАЯ,
        # И ЭТО ЗНАЧИТ, ЧТО ПАРА «СЕТЧАТКА ⊕ ТОРМОЖЕНИЕ» ДО КОНЦА НЕ РАЗВЯЗАНА (08-28).
        # ⊗⊗ ПРОБОВАНО И ОТВЕРГНУТО ЗАМЕРОМ: объявить торможение В КЛЕТКАХ — гасить ту клетку, на
        #    которую сел глаз, и её соседей по кольцу и спице. Звучит как единственная мера, которая
        #    переезжает вместе с сетчаткой сама, а мерено — **10% ±11 при случайных 10%**, то есть
        #    гейт умер совсем (против 29-30% пиксельного радиуса, 12 сидов).
        #    ПРИЧИНА НАЗВАНА: `_cell_of_pixel` ключуется (h, w, fov) и от ВЗГЛЯДА НЕ ЗАВИСИТ — карта
        #    клеток построена вокруг ЦЕНТРА КАДРА, а не вокруг текущей фиксации. «Та же клетка»
        #    оказывается лог-полярным КЛИНОМ от центра кадра, и гашение выносит целый сектор: скан
        #    прыгает в другой клин и залипает в нём. Клетка — верная единица для гашения только у
        #    карты, СТРОЯЩЕЙСЯ ОТ ВЗГЛЯДА; у пред-саккадной (а она пред-саккадная по смыслу) — нет.
        _ry = max(1, int(0.5 * fh * ph / max(H, 1)))
        _rx = max(1, int(0.5 * fw * pw / max(W, 1)))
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
