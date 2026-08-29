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


def gaze_frac(rad, shape, fov_deg: float = 90.0):
    """УГОЛ (рад от оси источника) → ВЗГЛЯД ДОЛЕЙ КАДРА. Тот же закон, каким `gaze_of_cell` делает
    долю из направления клетки, — просто взятый от произвольного угла, а не от клетки."""
    import numpy as _np
    from adapters.eye import focal_px
    h, w = int(shape[0]), int(shape[1])
    f = focal_px(float(fov_deg), w)
    return (0.5 + f * _np.tan(float(rad[0])) / w, 0.5 - f * _np.tan(float(rad[1])) / h)


def saccade_field(frame: np.ndarray, prev: "object | None" = None,
                  sight: "object | None" = None, field: "object | None" = None,
                  back=(0.0, 0.0)) -> np.ndarray:
    """ЛАНДШАФТ САККАДНОГО ПОЛЯ — (RINGS, SPOKES), В КЛЕТКАХ САМОЙ СЕТЧАТКИ.

    ⭐⭐⭐⭐⭐ ЛАНДШАФТ ЕСТЬ ОСТАТОК: «ГДЕ МИР НЕ СОШЁЛСЯ С ТЕМ, ЧТО Я ЖДАЛ». Стоячее поле
    (`adapters/inner_eye`) держит предсказание; манит то, чего оно не объяснило. Это НЕ вторая
    формула рядом с заметностью, а ТА ЖЕ: у пустого поля предсказание есть ноль, и остаток
    `|z − 0|` тождественно равен собственной энергии клетки. Мерено — попадание в вещь совпадает
    до сотых (2.26° у обоих на 33 буквах × 3 эксцентриситета).

    ⭐⭐⭐ И ВОЗВРАТНОЕ ТОРМОЖЕНИЕ ВЫХОДИТ ОТСЮДА САМО. Объяснённое перестаёт манить по построению:
    после того как взгляд вещь фовеировал и поле её впитало, максимум ландшафта УХОДИТ (+2.67°),
    тогда как у заметности он не двигается вовсе (+0.00° — ей объяснённость безразлична).
    ⚠ Мерить это надо на ТРЕТЬЕМ взгляде: первый находит вещь в периферии, второй её фовеирует, и
      остаток там ВЫСОК по построению — фовея вскрывает деталь, которой грубая периферия держать
      не могла. Объяснённой вещь становится только после впитывания.

    ⊗ И ОТДЕЛЬНОГО ЧЛЕНА ДВИЖЕНИЯ БОЛЬШЕ НЕТ. Он был `z(t)·conj(z(t−1))` — биение с ПРОШЛЫМ
    КАДРОМ; теперь движение есть ровно то, чего ПЕРЕНОС не объяснил, и оно уже внутри остатка,
    причём вычтя собственный ход. `prev` оставлен только как совместимость зовущих.

    ⊗⊗⊗⊗ ПРЕЖДЕ ЛАНДШАФТ ОТДАВАЛСЯ В ПИКСЕЛЯХ (`priority_map`), и это стоило поля тела: пиксели
    есть только у ОСТРОГО кадра, значит выбрать взгляд можно было лишь там, куда достаёт 90°, тогда
    как сетчатка размечена на 150°. Мерено: видит 99% клеток, прицелиться может в 83%, вне выбора
    12.4% салиентности. Ландшафт — свойство СЕТЧАТКИ, и живёт он на ней.
    ⊙ Взгляд сюда ПРИНОСЯТ (`sight` — уже снятый взгляд этого кадра), а не выводят заново."""
    from adapters.eye import default_eye
    a = np.asarray(frame)
    if a.ndim < 2:
        return np.zeros((1, 1))
    s_now = sight if sight is not None else default_eye().look(a)
    z = np.asarray(s_now.z)
    # ⚠⚠ СРАВНИВАТЬ НАДО В ОДНОЙ СИСТЕМЕ. Ландшафт живёт в ПРЕДСАККАДНОМ взгляде (`sight` снят
    # один раз на кадр), а поле — в системе ПОСЛЕДНЕЙ фиксации: оно только что впитало её. Пока
    # это не разведено, остаток остаётся высоким везде и скан ЗАЦИКЛИВАЕТСЯ — мерено, четыре
    # фиксации подряд в одну и ту же точку. `back` есть ход НАЗАД, к системе ландшафта.
    pred = 0.0
    if field is not None and getattr(field, "n", 0) and getattr(field, "V", None) is not None             and field.V.shape == z.shape:
        pred = field.predict((float(back[0]), float(back[1])))
    sal = np.abs(z - pred).sum(axis=2)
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
            fov_deg: float = 90.0,
            field: "object | None" = None,
            frames_obj: "object | None" = None):
    """Jump the fovea across the priority map; foveate (recognise) each fixation;
    возвратное торможение НЕ ПИШЕТСЯ — оно выходит из остатка (см. ниже)."""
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
    from adapters.eye import focal_px as _fpx
    _focal = _fpx(_fov, W)
    prio = saccade_field(a, prev, sight, field=field) if _chooses else None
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
    # ⭐⭐⭐⭐⭐ СКАН ИДЁТ ОТ ТЕКУЩЕГО ВЗГЛЯДА, А НЕ ПО КАРТЕ, СНЯТОЙ ОДИН РАЗ. Ландшафт есть
    # ОСТАТОК стоячего поля, и остаток этот — величина ТОГО МЕСТА, ОТКУДА СМОТРИШЬ: глаз видит
    # оттуда, где стои́т, и следующая саккада есть ОТНОСИТЕЛЬНОЕ движение, а не адрес на карте.
    # ⊗ Прежде ландшафт снимался ОДИН РАЗ с предсаккадного взгляда, а его клетки читались как
    #   АБСОЛЮТНЫЕ направления. Пока торможение писалось рукой, это сходило; стоило заменить его
    #   остатком — и скан ЗАЦИКЛИЛСЯ (мерено: четыре фиксации подряд в одну точку), потому что
    #   поле живёт в системе последней фиксации, а ландшафт сравнивался с предсаккадным видом.
    #   Сравнивалось неподобное.
    # ⊙ ⇒ ВОЗВРАТНОЕ ТОРМОЖЕНИЕ БОЛЬШЕ НЕ НАПИСАНО. Оно выходит само: `foveate` впитывает фиксацию
    #   в поле, и объяснённое перестаёт манить — ровно настолько, насколько объяснено. Ни радиуса
    #   внимания, ни обнуления окрестности; размер зоны никто снаружи не объявляет.
    from adapters.eye import default_eye as _de
    _eye = _de()
    # ⊙ РАЗЛОЖЕННЫЙ КАДР НУЖЕН СКАНУ, а не зовущему: следующий взгляд читается ПРИ НЫНЕШНЕМ, значит
    #   вид берётся на каждой фиксации. Подали — берём поданный (взгляды по нему ходят даром);
    #   не подали — раскладываем сами. Это не запасная ветвь, а добыча того же самого.
    # ⊗ Первая редакция вместо этого ОБРЫВАЛА скан, если кадр не подан, — и судья дальности,
    #   зовущий `saccade` напрямую, тихо получал ОДНУ фиксацию вместо четырнадцати: целей биения
    #   стало 3 вместо 44. Выглядело регрессией мира, а было моим `break`.
    if frames_obj is None:
        frames_obj = _eye.frames(a, fov_deg=_fov)
    _ecc = np.asarray(sight.ecc if sight is not None else _eye.ecc_of(), dtype=float)
    _alp = np.asarray(sight.alpha if sight is not None else _eye._alpha, dtype=float)

    def _cell_rad(r, sp):
        return (float(_ecc[r]) * np.cos(float(_alp[sp])), float(_ecc[r]) * np.sin(float(_alp[sp])))

    g_rad = (0.0, 0.0)                       # где глаз стои́т СЕЙЧАС, рад от оси источника
    if gaze is not None:
        gx0, gy0 = float(gaze[0]), float(gaze[1])
        g_rad = (np.arctan((gx0 - 0.5) * W / max(_focal, 1e-9)),
                 -np.arctan((gy0 - 0.5) * H / max(_focal, 1e-9)))
    elif hold is not None and prio is not None:
        hold_gaze(prio, hold, a.shape[:2], _fov, sight)
        g_rad = _cell_rad(*tuple(hold.get("cell", (0, 0))))

    fixations = []
    for k in range(max(1, n_fixations)):
        gx, gy = gaze_frac(g_rad, a.shape[:2], _fov)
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
            feats = res[2] if len(res) > 2 else None      # foveate may return cached features
        except Exception:
            concept, score, feats = None, 0.0, None
        fixations.append({"pos": (int(px), int(py)), "concept": concept,
                          "score": float(score), "foveal": crop, "features": feats})
        if not _chooses or k + 1 >= max(1, n_fixations):
            break
        # ⊙ СЛЕДУЮЩИЙ ВЗГЛЯД ЧИТАЕТСЯ ОТСЮДА: вид берётся ПРИ НЫНЕШНЕМ взгляде, остаток считается
        #   в ЕГО системе, и максимум даёт направление ОТНОСИТЕЛЬНО него.
        s_here = _eye.look(frames_obj, gaze=g_rad)
        prio = saccade_field(a, sight=s_here, field=field)
        if bias is not None and float(bias[2]) > 0.0:
            bx, by, bstr = float(bias[0]), float(bias[1]), float(bias[2])
            _cx = np.array([[gaze_frac(_cell_rad(r, sp), a.shape[:2], _fov)
                             for sp in range(prio.shape[1])] for r in range(prio.shape[0])])
            d2 = ((_cx[:, :, 0] - bx) ** 2 + (_cx[:, :, 1] - by) ** 2)
            prio = prio * (1.0 + bstr * np.exp(-d2 / (2.0 * 0.3 ** 2)))
        if not np.any(prio > 0):
            break
        _r, _sp = np.unravel_index(int(np.argmax(prio)), prio.shape)
        # ⭐⭐⭐⭐⭐ ПРАВИЛА ОСТАНОВКИ НЕ БЫВАЕТ — БЫВАЕТ ПРАВИЛО УХОДА, и оно уже здесь.
        # Игорь 08-29, глядя на себя как на эталон: «саккадами я почти не управляю. Либо они
        # фиксируются на чём-то, когда оно МЕНЯЕТСЯ, либо, если просто смотреть, скачут сами:
        # кончилась новизна — перескочило, автоматом. За фовеей ВСЕГДА есть что интересное, потому
        # что прямо сейчас ты этого НЕ ВИДИШЬ; увидел — отвёл взгляд — снова не видишь, можно и
        # вернуться. Объекты обходишь по КОНТУРАМ, смотришь поверхности — и становится неинтересно».
        # ⇒ ⓐ никакого «скан кончился» нет: невиданное новО по построению, и остаток вне фовеи
        #     ненулевой всегда, потому что поле держит те места лишь ГРУБО;
        #   ⓑ уход происходит сам — впитал, здесь объяснено, максимум ушёл;
        #   ⓒ ВОЗВРАТ разрешён и не требует правила: отвёл взгляд — держится грубая версия, и
        #     через время она снова удивляет;
        #   ⓓ значит `n_fixations` есть БЮДЖЕТ ВРЕМЕНИ ТИКА, а не решение о вещи. Свойство вещи —
        #     сколько нового она успевает отдать за этот бюджет, и его никто не объявляет.
        # ⊗ ТРИ ПОПЫТКИ ПОСТАВИТЬ ОСТАНОВКУ ОТВЕРГНУТЫ, и все три мерены: новизна против ПОВТОРА
        #   (повтор предсказан почти точно ⇒ пол ≈ 0, потолок 5.00 на обеих вещах) · пик против
        #   ФОВЕАЛЬНОГО кольца (после впитывания «здесь» объяснено лучше всего ⇒ 6 из 6) · любой
        #   БАР по величине (выбранное число). Вопрос был поставлен неверно, а не решён неудачно.
        d = _cell_rad(int(_r), int(_sp))
        g_rad = (g_rad[0] + d[0], g_rad[1] + d[1])        # саккада ОТНОСИТЕЛЬНА, как у зверя
    return fixations


# ⊗ `reading_scan` СНЯТ 08-28 вместе с чтением: саккадный ход ПО СТРОКЕ есть
#   поведение чтения, а не физика поля с одним минимумом. Вернётся от обычного зрения.
