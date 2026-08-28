"""Куда смотреть: карта заметности, радиус фовеи, удержание взгляда и скан страницы.

Взгляд есть УДЕРЖИВАЕМОЕ состояние, а не argmax по стопке: соперник должен победить держащего в
его же разбросе кадра (`hold_gaze`). Заметность — только холодный старт; в проде побуждает
собственное незнание (`video._gaze_priority`).
"""
from __future__ import annotations

import numpy as np


def gaze_of_cell(r: int, sp: int, shape, fov_deg: float = 90.0, sight=None):
    """КЛЕТКА → ВЗГЛЯД, долей полукадра. Направление клетки объявляет САМ ГЛАЗ (`ecc` ⊕ `alpha`), а
    доля получается тем же фокусом, каким живёт `gaze_px`.

    ⊗⊗⊗⊗ ЗДЕСЬ СТОЯЛ ОБРАТНЫЙ ХОД — `_cell_of_pixel`, «какой клетке принадлежит каждый пиксель», —
    и им саккадный ландшафт РАСКЛАДЫВАЛСЯ ПО ПИКСЕЛЯМ ОСТРОГО КАДРА. Мерено 08-28 на `carla_full`:
    глаз ВИДИТ 99% своих 550 клеток (острая ⊕ широкая), а прицелиться поле могло в **455 из 550
    (83%)** — те, у кого есть пиксель в остром кадре; **12.4% салиентности лежало вне досягаемости
    выбора**, весь внешний пояс поля тела. То есть широкий кадр доходил до ГЛАЗА и не доходил до
    ВЫБОРА: сетчатка 150°, а выбирать можно было в 90°.
    ⊙ Доля может выйти за ±1 — и это верно: клетка за краем острого кадра есть направление, которое
    покрывает широкая камера, а `gaze_px` переводит долю в угол арктангенсом и края не знает."""
    import numpy as _np
    from adapters.eye import default_eye, focal_px
    eye = default_eye()
    ecc = (sight.ecc if sight is not None else eye.ecc_of())[int(r)]
    al = (sight.alpha if sight is not None else eye._alpha)[int(sp)]
    h, w = int(shape[0]), int(shape[1])
    f = focal_px(float(fov_deg), w)
    gx = 0.5 + f * _np.tan(ecc * _np.cos(al)) / w
    gy = 0.5 - f * _np.tan(ecc * _np.sin(al)) / h
    return float(gx), float(gy)


def saccade_field(frame: np.ndarray, prev: "object | None" = None,
                  sight: "object | None" = None) -> np.ndarray:
    """ЛАНДШАФТ САККАДНОГО ПОЛЯ — (RINGS, SPOKES), В КЛЕТКАХ САМОЙ СЕТЧАТКИ.

    ⊗⊗⊗⊗ ПРЕЖДЕ ОН ОТДАВАЛСЯ В ПИКСЕЛЯХ (`priority_map`), и это стоило поля тела: пиксели есть
    только у ОСТРОГО кадра, значит выбрать взгляд можно было лишь там, куда достаёт 90°, тогда как
    сетчатка размечена на 150° и широкая камера её кормит. Мерено: видит 99% клеток, прицелиться
    может в 83%, вне выбора 12.4% салиентности. Ландшафт — свойство СЕТЧАТКИ, и живёт он на ней.
    ⊙ Салиентность есть СОБСТВЕННАЯ энергия клетки (Σ|z| по ориентациям) — та самая, которой глаз
    отвечает на всё остальное. Цвет входит сам: оппонентность лежит на тех же клетках.
    ⊙ ДВИЖЕНИЕ — то же БИЕНИЕ, что и у пары глаз, только во ВРЕМЕНИ: `z(t)·conj(z(t−1))`.
    ⊙ Взгляд сюда ПРИНОСЯТ (`sight`/`prev` — уже снятые взгляды этого и прошлого кадра), а не
    выводят заново: четыре разложения кадра на тик там, где физика требует одного."""
    from adapters.eye import default_eye
    a = np.asarray(frame)
    if a.ndim < 2:
        return np.zeros((1, 1))
    s_now = sight if sight is not None else default_eye().look(a)
    sal = np.asarray(s_now.salience, dtype=float)
    if (prev is not None and getattr(prev, "z", None) is not None
            and prev.z.shape == s_now.z.shape):
        sal = sal + np.abs(s_now.z * np.conj(prev.z)).sum(axis=2)   # биение во времени = движение
    sal = np.where(np.asarray(s_now.seen, dtype=bool), sal, 0.0)    # чего глаз не видит — не манит
    lo, hi = float(sal.min()), float(sal.max())
    return (sal - lo) / (hi - lo) if hi > lo else np.zeros_like(sal)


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


def hold_gaze(field: np.ndarray, state: dict, shape=(576, 1024), fov_deg: float = 90.0,
              sight=None) -> "tuple[float, float]":
    """ОДНА фовея, которая СТОИТ — соперничество ⊕ усталость ⊕ релаксация, три операции, которые поле
    и так крутит (`wave-operations` §6-7-9). `state` мутируется на месте: `{'cell': (r,sp)|None,
    'n': держится тактов, 'max': свой же максимум}`. Наружу — ВЗГЛЯД долей полукадра.

    ⊙⊙⊙ Зачем это отдельная функция, а не строки внутри одного из глаз: глаз БЫЛ ДВА. `_select_gaze`
    держал взгляд состоянием (эта самая физика), а `saccade` брал argmax ЗАНОВО каждый кадр и
    склеивал непрерывность гауссианой вокруг прошлого выбора — приём, который сам же и был признан
    подделкой. Теперь физика одна и живёт в одном месте.
    ⊙ Держится КЛЕТКА, а не доля кадра: удержание есть свойство сетчатки, и при смене источника
    (острый кадр ⊕ широкий) клетка остаётся собой, а доля — нет."""
    r0, sp0 = np.unravel_index(int(np.argmax(field)), field.shape)
    cell = (int(r0), int(sp0))                           # сильнейший СОПЕРНИК этого кадра
    pc = state.get("cell")
    if pc is not None and 0 <= pc[0] < field.shape[0] and 0 <= pc[1] < field.shape[1]:
        from core.suppression_posterior import HALF_SATURATED
        held_drive = float(field[pc[0], pc[1]])
        n_held = float(state.get("n", 0.0)) + 1.0
        mx = max(n_held, 0.99 * float(state.get("max", n_held)))
        state["max"] = mx
        awake = HALF_SATURATED + (1.0 - HALF_SATURATED) * (1.0 - min(1.0, n_held / mx))
        if float(field[r0, sp0]) - held_drive < awake * float(field.std()):
            cell = tuple(pc)
            state["n"] = n_held
        else:
            state["n"] = 0.0
    state["cell"] = cell
    return gaze_of_cell(cell[0], cell[1], shape, fov_deg, sight)


def saccade(frame: np.ndarray, foveate, n_fixations: int = 1,
            prev: "object | None" = None,
            fovea_px: "tuple[int, int] | None" = None,
            bias: "tuple[float, float, float] | None" = None,
            hold: "dict | None" = None,
            gaze: "tuple[float, float] | None" = None,
            sight: "object | None" = None,
            fov_deg: float = 90.0):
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
    # ⊙ Ныне этим числом задаётся ТОЛЬКО вырезка-картинка для мозаики: торможение живёт в клетках.
    if fovea_px is None:
        _r = fovea_radius(a.shape, None)
        fovea_px = (int(round(2.0 * _r)), int(round(2.0 * _r)))   # квадратна, как и клетка сетчатки
    fh, fw = max(1, min(int(fovea_px[0]), H)), max(1, min(int(fovea_px[1]), W))
    _chooses = gaze is None or int(n_fixations) > 1
    _fov = float(fov_deg)
    prio = saccade_field(a, prev, sight) if _chooses else None
    ph, pw = (prio.shape[0], prio.shape[1]) if prio is not None else (H, W)
    if bias is not None and prio is not None:
        # ⊙ ТЯГА ОЖИДАНИЯ ПРИХОДИТ ДОЛЕЙ КАДРА, А ЛАНДШАФТ ТЕПЕРЬ В КЛЕТКАХ ⇒ тянется та клетка,
        #   чьё НАПРАВЛЕНИЕ ближе к названному, и ширина тяги — в клетках, а не в пикселях.
        bx, by, bstr = float(bias[0]), float(bias[1]), max(0.0, float(bias[2]))
        if bstr > 0.0:
            _cells = np.array([[gaze_of_cell(r, sp, a.shape[:2], _fov, sight)
                                for sp in range(pw)] for r in range(ph)], dtype=float)
            d2 = ((_cells[:, :, 0] - bx) ** 2 + (_cells[:, :, 1] - by) ** 2)
            prio = prio * (1.0 + bstr * np.exp(-d2 / (2.0 * 0.3 ** 2)))
    fixations = []
    for _ in range(max(1, n_fixations)):
        if prio is not None and not np.any(prio > 0):
            break
        cell = None
        if gaze is not None and not fixations:
            gx, gy = float(gaze[0]), float(gaze[1])
        elif hold is not None and not fixations:
            gx, gy = hold_gaze(prio, hold, a.shape[:2], _fov, sight)
            cell = tuple(hold.get("cell", (0, 0)))
        else:
            _r, _sp = np.unravel_index(int(np.argmax(prio)), prio.shape)
            cell = (int(_r), int(_sp))
            gx, gy = gaze_of_cell(_r, _sp, a.shape[:2], _fov, sight)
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
        if prio is None or cell is None:
            break                       # ⊙ одна фовея по названному взгляду — возвращать некуда
        # ⭐⭐⭐⭐ ВОЗВРАТНОЕ ТОРМОЖЕНИЕ ЖИВЁТ ТАМ ЖЕ, ГДЕ ЛАНДШАФТ, — В КЛЕТКАХ СЕТЧАТКИ.
        # ⊗ Прежде гасился прямоугольник в ПИКСЕЛЯХ от `fovea_px`, и 08-28 мерено, что это половина
        #   пары: падение гейта вещи (83% → 29%) возвращается только вместе со старой сетчаткой
        #   (16×16@90° ⊕ 39 px → 80%), порознь ни одно не даёт ничего (18% и 30%). Пиксельный радиус
        #   был настроен под ПРЕЖНИЙ масштаб ландшафта и с сетчаткой не переехал.
        # ⊙ Гасится ТА клетка, на которую сел глаз, и её соседи по кольцу и спице: соседи входят не
        #   по вкусу — габор клетки по построению опирается на них своим же σ.
        # ⚠ Первая попытка объявить торможение в клетках была ОТВЕРГНУТА замером (10% при случайных
        #   10%), и причина названа: тогда ландшафт ещё жил В ПИКСЕЛЯХ, а карта клеток строилась от
        #   ЦЕНТРА КАДРА, так что «та же клетка» была лог-полярным КЛИНОМ. Теперь ландшафт САМ в
        #   клетках, и клетка есть клетка.
        # ⚠ ГАСИТСЯ УГЛОВАЯ ОБЛАСТЬ, А НЕ СОСЕДИ ПО НОМЕРУ. Индексная окрестность на лог-полярной
        #   сетке дико неравномерна: ±1 кольцо у фовеи есть доли градуса, у края — двадцать. Область
        #   внимания — величина УГЛОВАЯ, и её масштаб объявляет сам орган: внешний край ФОВЕАЛЬНОЙ
        #   ПОЛОСЫ (`_BAND_EDGES[1]` — та же граница, по которой глаз делит слот на полосы).
        from adapters.eye import default_eye as _de, _BAND_EDGES as _BE
        _eye = _de()
        _ecc, _edge = _eye._ang
        _al = _eye._alpha
        _r0, _sp0 = cell
        _t0 = np.array([_ecc[_r0] * np.cos(_al[_sp0]), _ecc[_r0] * np.sin(_al[_sp0])])
        _tx = _ecc[:, None] * np.cos(_al)[None, :]
        _ty = _ecc[:, None] * np.sin(_al)[None, :]
        _ang = np.hypot(_tx - _t0[0], _ty - _t0[1])
        prio[_ang <= float(_edge[_BE[1]])] = 0.0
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
