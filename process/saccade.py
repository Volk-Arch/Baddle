"""Saccades — active foveation. The eye does NOT encode the whole frame: a small high-res
FOVEA jumps across a PRIORITY MAP, and the sequence of fixations IS the scene.

Why (probed on real video, catdogs.mp4): a single full-frame envelope drowns the object in
background (cat vs dog ~68%); a foveal crop on the animal resolves it (~97%). But WHERE to look?
- bottom-up saliency (contrast + colour + motion) alone misses the object — the porch edges
  out-shout the animal (vision_pose / saliency probe).
- TOP-DOWN familiarity finds it: the fovea is pulled to whatever RESONATES with a known concept
  (probe _topdown: peak on the animal both frames). Attention is PREDICTIVE, not just reactive.

So the priority map is BOTH: bottom-up saliency + a centre-bias propose candidates (cold-start —
an infant looks at contrast/motion/centre), and top-down recognition re-ranks and HOLDS the
familiar (the «вес к S1» shift as concepts are learned). Inhibition-of-return drives the next
jump, so the fixations are DISTINCT — that sequence is the source of visual co-occurrence (scene
topology, `role_topology`'s star: animal=figure, porch=ground) and of `followed_by` causality —
which a single whole-frame read never had.

Reuse: the foveate callback is the existing vision recognition (feed_image's envelope ⊕ colour),
so saccades add no recogniser — only WHERE the fovea lands. No new engine, just the eye moving.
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
    cold-start map — WHERE the fovea is drawn before anything is recognised.

    ⊙ Окно — в единицах СЕТЧАТКИ (`phase_visual.px`), а не в голых пикселях: на вдвое более широком
    кадре неизменные 9 px считали бы контраст по вдвое меньшему УГЛУ, то есть салиентность стала бы
    другой величиной при том же мире."""
    from adapters.phase_visual import (px as _px, box_filter as _box, _resolve_device,
                                       field as _field, retina_w as _rw)
    import torch
    # ⊙⊙⊙⊙ ВНИМАНИЕ СЧИТАЕТСЯ НА ОПОРНОМ ШАГЕ, А НЕ НА ПЛОТНОСТИ ИСТОЧНИКА — тот же закон, что у
    # банка Gabor, и карта внимания просто выпала из его формулировки. Окно здесь УЖЕ угловое
    # (`px(9)` растёт вместе с кадром), значит на плотном источнике те же 16× отсчётов дают ТОТ ЖЕ
    # ответ дороже: салиентность — это где КОНТРАСТНО в углу, а не в пикселях.
    # ⚠ Мерено при 1024 (scale=4): карта 57.5 → 2.5 мс (23×), а ТОЧКА ВЗГЛЯДА уезжает на медиану
    # 3 px, максимум 7 — при радиусе фовеи ~80-100 px, то есть взгляд садится на то же самое.
    # ⊙ Почему это важнее своей цены: взгляд стоит В НАЧАЛЕ тика и тянет за собой фовеальный кроп и
    # всё, что на нём. Ошибка плотности здесь не остаётся здесь.
    # ⊙⊙⊙⊙ ВЫБОРКА В ОПОРНУЮ СЕТКУ ТЕПЕРЬ ОДНА НА ВЕСЬ КОНВЕЙЕР (`phase_visual.field`), и карта
    # берёт её, а не понижает кадр СВОИМ понижателем. Своих было три (здесь, в `_prep_raw` и в
    # `video._lum`), каждый ходил за полным кадром, и здешний стоил 12-36 мс за тик один.
    # ⊙ И `_up` обратно в координаты кадра БОЛЬШЕ НЕТ: карта отдаёт свою величину на своей
    # плотности. Разгоняли её ровно затем, чтобы вызывающий взял argmax точки — а точка нормирована.
    _pre = np.ndim(frame) >= 2 and np.shape(frame)[1] < 0.75 * _rw()   # кроп/патч — поле не трогает
    frame = _field(frame)
    prev = _field(prev) if prev is not None else None
    if win is None and not _pre:
        win = 9                                      # опорная сетка: окно в её собственных пикселях
    win = _px(9, odd=True) if win is None else int(win)
    L = _luminance(frame)
    if L.max() > 1.0:
        L = L / 255.0
    # ⊙⊙ ЧЕТЫРЕ ФИЛЬТРА С ОДНИМ ОКНОМ — ЭТО СТОПКА, А НЕ ЧЕТЫРЕ ПРОХОДА. Контраст просит два
    # (⟨L²⟩ и ⟨L⟩), цвет один, движение один, и окно у всех одно и то же. По отдельности на CPU при
    # 1024×576 это 54 мс тика на восемь вызовов — больше, чем весь фронт-энд глаза.
    # ⚠ Величина та же: `box_filter` воспроизводит `uniform_filter(mode='reflect')` дословно, включая
    # несимметричное окно при чётном размере (сверено при переносе банка: 9.2e-08 на float32).
    sat = _saturation(frame / 255.0 if np.asarray(frame).max() > 1.0 else frame)
    mot = None
    if prev is not None:
        pL = _luminance(prev)
        if pL.shape == L.shape:
            mot = np.abs(L - (pL / 255.0 if pL.max() > 1.0 else pL))
    layers = [L * L, L, sat] + ([mot] if mot is not None else [])
    # ⊙ float32, и это ЕДИНСТВЕННОЕ место, где смена dtype в тике вообще платится: карта приоритета
    # зовётся раз на тонкий тик и стоила 2.42 мс из 8.17 (~30%), тогда как орган глубины и плотный
    # банк — носители девяти из двадцати одного float64 — в тике не зовутся НИ РАЗУ.
    # ⚠ Точность здесь уже сверена соседним замером: `box_filter` воспроизводит
    # `uniform_filter(mode='reflect')` с 9.2e-08 ИМЕННО на float32 (см. комментарий выше).
    _t = torch.as_tensor(np.stack(layers), dtype=torch.float32, device=_resolve_device())
    _f = _box(_t, win).cpu().numpy()
    contrast = np.sqrt(np.maximum(_f[0] - _f[1] ** 2, 0.0))
    colour = _f[2]
    sal = _norm(contrast) + _norm(colour)
    if mot is not None:
        sal = sal + _norm(_f[3])
    # central bias — the object of interest tends toward the centre of gaze (a soft Gaussian, cached per shape)
    return _norm(sal) * (0.4 + 0.6 * _centre_bias(*L.shape))  # centre-weighted, never fully zero


# ⊙⊙⊙⊙ ФОВЕЯ ОБЪЯВЛЕНА В ПИКСЕЛЯХ, А НЕ В ДОЛЕ КАДРА — и это делает её угловой размер СВОЙСТВОМ
# СЕНСОРА, а не нашего вкуса (Igor 07-30: «угловые размеры не соответствуют человеку» · «человек не
# смотрит на буквы с 10 см, он отдаляет на 30-40»).
#
# Считанное: аппетит органа букв — 16 px на глиф (при 12 слова слипаются, при 8-10 читает, но
# навязывает знакомое слово). Человеческая фовея 5° вмещает ~10 букв. ⇒ фовея должна быть
# ~100-160 px ПОПЕРЁК, и ровно столько кроп и есть уже сегодня (79×102).
# Неверен был не РАЗМЕР, а то, что он задан ДОЛЕЙ: на плотном источнике доля оставляет фовею в 30°,
# тогда как в пикселях она сжимается в угле САМА:
#     источник  256 → 79×102 px = 30°×36°   (всё, что позволяет грубый шаг 21 угл.мин/px)
#     источник 1024 → 79×102 px = 7.4°×9.0°  (уже почти человеческая макула)
#     источник 2048 → 79×102 px = 3.7°×4.5°  (человеческая фовея)
# ⊙ И цена узнавания при этом ПОСТОЯННА — через банк всегда идут те же ~8 тысяч пикселей. Именно
# так фовея и дёшева у человека: густо, но МАЛО, а не густо ВЕЗДЕ.
# ⚠ Смена плотности источника меняет СОДЕРЖИМОЕ фовеального признака ⇒ выученные прототипы (буквы,
# формы) относятся к той плотности, на которой посажены. Менять источник = пере-учивать, не «просто
# число». Проба учит алфавит заново каждый прогон, поэтому её гейт это переживает; тёплый снапшот — нет.
FOVEA_PX = (79, 102)               # высота × ширина кропа в пикселях ИСТОЧНИКА


def fovea_radius(shape) -> float:
    """Радиус фовеи в ПИКСЕЛЯХ — вписанный круг фовеального кропа. Эксцентриситет считается ИМ:
    `e = hypot(dx, dy) / r`, и e = 1 есть граница фовеи.

    ⚠⚠ ИЗОТРОПНО, И ЭТО ПОПРАВКА (Igor 07-30: «угловые размеры не соответствуют человеку»).
    Сперва здесь стояли ПОЛУОСИ, а анизотропия 1.29:1 бралась из аспекта кропа (0.40·W против 0.55·H)
    со ссылкой на «остров зрения». Это смешение двух РАЗНЫХ вещей: у человека анизотропно ПОЛЕ — где
    оно КОНЧАЕТСЯ (~200° по горизонтали против ~130° по вертикали), — а спад остроты от эксцентриситета
    радиально симметричен, и фовея КРУГЛАЯ. Аспект кропа к «острову» отношения не имеет вовсе.
    ⊙ Пиксели квадратные, значит равные углы = равные пиксели у центра ⇒ один радиус И ЕСТЬ изотропия
    в углах. Вытянутость поля уже выражена тем, что кадр шире, чем выше (90° против 59°), — её не надо
    подмешивать в закон спада. Поправка УБИРАЕТ константу, а не добавляет."""
    H, W = shape[0], shape[1]
    return 0.5 * min(FOVEA_PX[0], FOVEA_PX[1], H, W)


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
        # ⚠ Не МНОЖИТЕЛЬ на держащего: соперник — это argmax, его драйв по определению не меньше.
        # Занятость поля даёт держащему ЗАПАС в собственном разбросе кадра: свежее удержание
        # сдвинуть трудно, уставшее почти не сопротивляется — это и есть саккада.
        if float(prio[py, px]) - held_drive < awake * float(prio.std()):
            gx, gy = pg
            state["n"] = n_held
        else:
            state["n"] = 0.0
    state["gaze"] = (gx, gy)
    return gx, gy


def saccade(frame: np.ndarray, foveate, n_fixations: int = 1,
            prev: "np.ndarray | None" = None,
            fovea_px: "tuple[int, int]" = FOVEA_PX,
            bias: "tuple[float, float, float] | None" = None,
            hold: "dict | None" = None,
            gaze: "tuple[float, float] | None" = None):
    """Jump the fovea across the priority map; foveate (recognise) each fixation; inhibit-of-return.

    `foveate(crop) -> (concept|None, score)` is the existing vision recognition — saccades only
    choose WHERE it looks. Returns the fixation sequence, each: {pos, concept, score, foveal}.
    Sequence order = scan order, so consecutive recognised concepts are a co-occurrence /
    followed_by pair (scene topology).

    `bias=(x, y, strength)` — the TOP-DOWN re-rank, now explicit (it used to be claimed «implicit»,
    which meant it did not exist): the caller's STANDING expectation of what comes next, aimed at
    where that thing has been seen (SpatialMap.where). It MULTIPLIES the bottom-up field rather than
    replacing it — salience still wins on a loud surprise — and `strength` is the prediction's own
    confidence, so a sure expectation pulls the gaze and a vague one barely tilts it. This is what
    makes the eye SAMPLE its prediction (active inference) instead of only judging it afterwards."""
    a = np.asarray(frame)
    H, W = a.shape[:2]
    fh, fw = max(1, min(int(fovea_px[0]), H)), max(1, min(int(fovea_px[1]), W))
    # ⊙⊙⊙⊙ ДВЕ СИСТЕМЫ КООРДИНАТ, И ТОЧКА ПУТЕШЕСТВУЕТ МЕЖДУ НИМИ НОРМИРОВАННОЙ. Карта живёт на
    # ОПОРНОЙ сетке (её величина угловая), кроп — в пикселях ИСТОЧНИКА (там фовея и есть фовея).
    # Прежде обе считались одним и тем же: `pull` строился по кадру, argmax по карте читался как
    # пиксель кадра, подавление возврата резало карту фовеей в единицах кадра. Пока карта
    # возвращалась разогнанной до кадра, это совпадало; как только она стала отдавать свою
    # плотность — сломалось ЯВНО (broadcast (144,256) против (576,1024)), и это удача: молчаливое
    # расхождение единиц выглядело бы как «глаз стал хуже смотреть».
    # ⊗⊗⊗⊗ КАРТА ЗАМЕТНОСТИ СЧИТАЕТСЯ ТОЛЬКО ТАМ, ГДЕ ЕЮ И ПРАВДА ВЫБИРАЮТ (08-24). Мерено на
    # живом пути: угловой акт взгляда (скученность сверх хода пола) есть в **24 кадрах из 24**,
    # то есть взгляд назван ВСЕГДА и приходит сюда готовым — а `priority_map` всё равно считался
    # 8 раз, полным проходом по кадру, и в выборе НЕ УЧАСТВОВАЛ: ветвь `gaze is not None` берёт
    # готовую точку. От него оставался лишь сторож `any(prio > 0)`, то есть «посмотрю ли я вообще»
    # зависело от карты, которая ничего не выбирает, — и подавление возврата, писавшееся в массив,
    # который тут же выбрасывался.
    # ⊙ Это не «оптимизация»: снизу-вверх заметность есть ВТОРОЕ ПОБУЖДЕНИЕ взгляда рядом с актом,
    #   а дом уже убивал второй глаз 08-15 — тогда свели УДЕРЖАНИЕ, но не ПОБУЖДЕНИЕ. Теперь
    #   побуждение одно, а эта карта остаётся ровно для холодного старта, где акта ещё нет.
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
            # ⭐⭐⭐⭐⭐ ВЫБОР ДЕЛАЕТСЯ ОДИН РАЗ ЗА КАДР, И ЕСЛИ ОН УЖЕ СДЕЛАН — ЗДЕСЬ ЕГО ПРИНИМАЮТ.
            # ⊗ Прежде выбирали дважды: ездовой тик ставил фовею своей картой приоритета, а затем
            # САМ ЖЕ звал перцептивный вход, и тот выбирал заново своей. Две фиксации на одном кадре
            # — это два глаза, даже когда физика удержания у них общая. У человека саккад 3-4 в
            # СЕКУНДУ, то есть меньше одной за тик: два выбора за кадр невозможны анатомически.
            # ⊙ Кто первый на кадре, тот и объявляет; второй принимает — ровно как сцена принимает
            # углы сетчатки, а не объявляет свои.
            gx, gy = float(gaze[0]), float(gaze[1])
        elif hold is not None and not fixations:
            # ⊙⊙⊙ ПЕРВАЯ фиксация — это НЕ выбор, это СОСТОЯНИЕ: глаз стоит там, где стоял, пока
            # соперник не перекроет его запас. Всё, что дальше в цикле, — старый режим сканирования
            # (n_fixations > 1), и по умолчанию его больше нет: у глаза одна фовея.
            gx, gy = hold_gaze(prio, hold)
        else:
            _py, _px = np.unravel_index(int(np.argmax(prio)), prio.shape)
            gx, gy = _px / max(pw, 1), _py / max(ph, 1)
        # в пиксели ИСТОЧНИКА — через нормированную точку. ⚠ ОКРУГЛЕНИЕ, не отсечение: при масштабе
        # 1 обратный ход `_px/pw·W` даёт ровно `_px` лишь в точной арифметике, а `int()` от
        # `_px − ε` вернул бы `_px − 1` — тихая единица смещения фовеи там, где её быть не должно.
        px, py = int(round(gx * W)), int(round(gy * H))
        y = int(np.clip(py - fh // 2, 0, max(0, H - fh)))
        x = int(np.clip(px - fw // 2, 0, max(0, W - fw)))
        crop = a[y:y + fh, x:x + fw]
        try:
            res = foveate(crop)
            concept, score = res[0], res[1]
            feats = res[2] if len(res) > 2 else None      # foveate may return cached features (Gabor dedup)
        except Exception:
            concept, score, feats = None, 0.0, None
        fixations.append({"pos": (int(px), int(py)), "concept": concept,
                          "score": float(score), "foveal": crop, "features": feats})
        # inhibition of return — suppress the foveated region so the next saccade lands elsewhere.
        # ⊙ Фовея объявлена в пикселях ИСТОЧНИКА, поэтому в единицы карты она переводится долей.
        _ry = max(1, int(0.5 * fh * ph / max(H, 1)))
        _rx = max(1, int(0.5 * fw * pw / max(W, 1)))
        if prio is None:
            break                       # ⊙ одна фовея по названному взгляду — возвращать некуда
        _cy, _cx = int(round(gy * ph)), int(round(gx * pw))
        prio[max(0, _cy - _ry):_cy + _ry, max(0, _cx - _rx):_cx + _rx] = 0.0
    return fixations


def reading_scan(read_map, thr_k: float = 0.5, min_row: int = 5, coarse: float = 3.0):
    """The saccadic READING path over a reading-map (motion-defined letters bright, `_read_coherence`).

    Reading is not object-saccades: the letters don't SEGMENT (they're one motion field, no gaps between
    them — probe 2026-07-13), so there is nothing to inhibit-of-return between. Instead the eye SWEEPS a
    line. Find text ROWS (a Y-projection of the bright text mask → contiguous bands), then within each row
    the fovea steps LEFT→RIGHT by ~the row height (a letter is about as wide as the line is tall). The
    fovea is SIZED to the row, not a fixed frame fraction — so on small text it doesn't swallow a whole
    word (Igor #1: the 30%-fovea was smaller than a world object yet bigger than a letter). Rows top→bottom,
    columns left→right = the reading order. Returns [{x, y, r, row}] fixations (px, r = fovea radius).

    No recogniser here — just WHERE the reading eye lands; the caller foveal-encodes each fixation."""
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
        # same kind of outlier a sentence break is between words. One quantity, three floors.
        lead = 0.0 if prev_band_end is None else (y0 - prev_band_end) / max(1.0, rh)
        prev_band_end = y1
        raw = text[y0:y1].sum(0).astype(float)
        colp = gaussian_filter(raw, 1.5)
        on = colp > colp.max() * 0.15
        xs = np.where(on)[0]
        if xs.size == 0:
            continue
        # ⊙⊙ WHERE A WORD ENDS IS READ BY THE COARSE CHANNEL, NOT BY A GAP THRESHOLD (Igor 07-25:
        # «у человека нет чернильных разделений — есть волны и органы, которые дают границы»). A
        # reader does not measure spaces. The parafovea sees the line THROUGH A COARSER FILTER: at
        # that scale the letters of a word FUSE into one blob and only the space between words
        # survives — as a MINIMUM of the blurred ink profile. So the boundary is a property of the
        # filter, not a bar on a measured quantity, and nothing has to be tuned: the coarse scale is
        # the fovea's own (r ≈ half the row) times the parafoveal acuity fall-off (~3×).
        # ⊙ Measured on the photographed page, 17 lines, 108 printed words: the ink bar cut 135
        # «words» (and glued the whole bold TITLE into ONE), these minima cut 109 — mean error per
        # line 1.59 → 1.00. Two constants leave with it (the 0.12·rh component split no longer
        # decides what a WORD is, and the 0.55·rh «this is a space» rule is gone entirely).
        # ⊙ TWO PROPERTIES OF ONE EYE, and neither is a tuned fraction:
        #   · the parafoveal FUSION scale — how coarse the outer field is (fovea radius × the ~3×
        #     acuity fall-off); at it the letters of a word melt together and only the between-word
        #     space is left standing, as a MINIMUM of the blurred profile;
        #   · the foveal APERTURE itself — a gap wider than one fixation covers cannot be bridged by
        #     looking; the eye HAS to saccade across it, and that is a word break by construction.
        # The page needs the first (its letters leave no gaps at all to threshold), coarse motion-text
        # needs the second (few, wide blobs, where a blur that fuses letters would swallow the line).
        # ⊙ `coarse` IS THE ACUITY FALL-OFF, and it is not a constant of the page — it is where the
        # thing is being looked AT. Text passing through the outer field is blurred ~3× (that is the
        # parafovea, and it is what gives the word boundary on a first pass); text the eye has gone
        # BACK to sits in the fovea, where that fall-off is 1 and the same organ sees finer.
        _r = max(3, rh // 2)
        _cs = gaussian_filter(raw, max(1.0, float(coarse) * _r))
        _lo = (_cs[1:-1] <= _cs[:-2]) & (_cs[1:-1] <= _cs[2:])
        _mn = np.where(_lo)[0] + 1
        _mn = _mn[(_mn > xs.min()) & (_mn < xs.max())]
        cuts = ([int(np.mean(g)) for g in np.split(_mn, np.where(np.diff(_mn) > 1)[0] + 1) if len(g)]
                if _mn.size else [])
        _br = np.where(np.diff(xs) > _r)[0]                  # …and every gap wider than one fixation
        cuts = sorted(set(cuts) | {int((xs[i] + xs[i + 1]) // 2) for i in _br})
        # The FINE channel then says WHERE TO LOOK inside the word — a clean page separates letters by
        # small gaps, so each glyph is its own blob and the eye lands ONE fixation on its CENTRE (whole
        # glyph, as a human fixates), which recognises far better than an off-centre sweep slice (probe:
        # 67% swept → ~100% centred). A wide blob (motion-defined text where letters don't separate) is
        # SWEPT left-to-right — motion text genuinely reads coarser, one honest mechanism for both.
        # ⊙ The two channels do DIFFERENT jobs and neither is a bar on the other: coarse = «which word»,
        # fine = «where to land». That is the eye's own division of labour, not a segmentation engine.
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
                # ⊘ Sizing the crop to the GLYPH's own width instead of the row was tried (07-25) and
                # is WRONG: it reads plausible for proportional type, but the hand's own strokes are
                # not laid out like print, and drawing recall fell to 19% while word reading did not
                # improve. The row-height crop is shared by print and handwriting; that is why it wins.
                fix.append({"x": (c0 + c1) // 2, "y": int(cy), "r": r, "row": ri, "comp": ci,
                            "lead": lead,
                            "gap": (0.0 if prev_end is None else (c0 - prev_end) / max(1.0, rh))})
            else:                                        # merged / motion blob → sweep it letter by letter
                # ⊙ The sweep keeps saying WHICH component it is walking. A printed word is one
                # component (its letter gaps fall under the split), so «which component» IS «which
                # word» — the boundary the reader needs to know where one word ends, and the only
                # place it is still known. Nothing is segmented here that was not already computed.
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
