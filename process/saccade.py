"""Куда смотреть: ландшафт саккадного поля, радиус фовеи, удержание взгляда и скан.

Взгляд есть УДЕРЖИВАЕМОЕ состояние, а не argmax по стопке: соперник должен победить держащего в
его же разбросе кадра (`hold_gaze`).
⊗ ЗАМЕТНОСТИ КАК ЛАНДШАФТА БОЛЬШЕ НЕТ: манит ОСТАТОК стоячего поля (`saccade_field`), то есть
собственное незнание, — и это одна формула, а не две. Прежний `video._gaze_priority` ушёл вместе
с модулем `process/video`.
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


def saccade_field(frame: np.ndarray, sight: "object | None" = None,
                  field: "object | None" = None) -> np.ndarray:
    """ЛАНДШАФТ САККАДНОГО ПОЛЯ — (RINGS, SPOKES), В КЛЕТКАХ САМОЙ СЕТЧАТКИ.

    ⭐⭐⭐⭐⭐ ЛАНДШАФТ ЕСТЬ ОСТАТОК: «ГДЕ МИР НЕ СОШЁЛСЯ С ТЕМ, ЧТО Я ЖДАЛ». Стоячее поле
    (`adapters/inner_eye`) держит предсказание в системе ГОЛОВЫ; манит то, чего оно при этом
    взгляде не объяснило, и не манит то, что уже ОСМОТРЕНО (`InnerEye.landscape`). Это НЕ вторая
    формула рядом с заметностью, а ТА ЖЕ: у пустого поля предсказание есть ноль, и остаток
    `|z − 0|` тождественно равен собственной энергии клетки. Мерено — попадание в вещь совпадает
    до сотых (2.26° у обоих на 33 буквах × 3 эксцентриситета).

    ⊗⊗⊗⊗ ЗДЕСЬ СТОЯЛО «ВОЗВРАТНОЕ ТОРМОЖЕНИЕ ВЫХОДИТ ИЗ ОСТАТКА САМО», и это верно ТОЛЬКО ПРИ
    ТЕКУЩЕМ ВЗГЛЯДЕ (третий взгляд уходил на +2.67°). Через саккаду — нет, и мерено 09-03
    (`field_carry_probe`): поле, перенесённое собственной саккадой, после ухода на 1…10° читало
    старую фовею как необъяснённую (0.9…1.0), и скан по заметности возвращался в пределы фовеи
    прежней посадки 1.42 раза за шесть фиксаций. Полосы клеток не перекрываются, тонкое содержимое
    фиксации у поля не хранится ни при каком сборе. ⇒ поле больше не носится актом (оно стои́т на
    голове и переносится ходом мира), а торможение возврата есть память об АКТЕ: фиксация метит
    направление осмотренным шириной фовеи, метка едет с миром и тает его же остатком.

    ⊗ И ОТДЕЛЬНОГО ЧЛЕНА ДВИЖЕНИЯ НЕТ. Движение есть ровно то, чего ПЕРЕНОС ходом мира не
    объяснил, и оно уже внутри остатка прямого взгляда.

    ⊗⊗⊗⊗ ПРЕЖДЕ ЛАНДШАФТ ОТДАВАЛСЯ В ПИКСЕЛЯХ (`priority_map`), и это стоило поля тела: пиксели
    есть только у ОСТРОГО кадра, значит выбрать взгляд можно было лишь там, куда достаёт 90°, тогда
    как сетчатка размечена на 150°. Мерено: видит 99% клеток, прицелиться может в 83%, вне выбора
    12.4% салиентности. Ландшафт — свойство СЕТЧАТКИ, и живёт он на ней.
    ⊙ Взгляд сюда ПРИНОСЯТ (`sight` — уже снятый взгляд этого кадра), а не выводят заново.
    ⭐⭐⭐⭐ ЛАНДШАФТ БЕЗРАЗМЕРЕН СВОЕЙ ЖЕ ЭНЕРГИЕЙ, А НЕ СВОИМ РАЗМАХОМ: нормировка размахом
    выбрасывала «сколько мира ещё не объяснено» и была скрытой подстройкой усиления на каждый кадр.
    Остаток и энергия суть одно и то же в модулях мод, их отношение есть ДОЛЯ необъяснённого."""
    from adapters.eye import default_eye
    a = np.asarray(frame)
    if a.ndim < 2:
        return np.zeros((1, 1))
    s_now = sight if sight is not None else default_eye().look(a)
    if field is not None and getattr(field, "n", 0):
        return np.asarray(field.landscape(s_now), dtype=float)
    z = np.asarray(s_now.z)
    seen = np.asarray(s_now.seen, dtype=bool)
    sal = np.where(seen, np.abs(z).sum(axis=2), 0.0)               # чего глаз не видит — не манит
    e = float(np.abs(z).sum(axis=2)[seen].mean()) if seen.any() else 0.0
    return sal / e if e > 1e-12 else np.zeros_like(sal)


def settle_landing(prio: np.ndarray, start, ecc, alpha, edge, kernel: "float | None" = None,
                   max_iter: int = 8) -> tuple:
    """ПОСАДКА ЕСТЬ ОСЕДАНИЕ ЛАНДШАФТА, А НЕ ЕГО МАКСИМУМ (③, 09-03). Из клетки-победителя взгляд
    съезжает к центру тяжести ландшафта В МАСШТАБЕ КЛЕТКИ, в которой стои́т, и повторяет это до
    неподвижной точки — mean shift по ландшафту, сглаженному шириной своей клетки. У зверя это бугорок
    в верхних бугорках: саккада садится в центр тяжести близких целей (global effect), а не в самую
    яркую точку. Мера направления клетки — ЯКОБИАН лог-полярной сетки (ширина кольца × шаг спицы):
    сотни клеток фовеи без него тянули бы посадку к себе счётом, а не площадью.
    ⊗ Прежде — `argmax` по клеткам: садился на КРАЙ вещи и там стоял (1.7° от центра буквы в 4°,
      узнавание без слова 9%), потому что энергия живёт на краях. Посадка в центр тяжести была
      построена 09-02 и снята только за отсутствием торможения возврата (без него скан садился в ту
      же точку мира шесть раз); торможение с 09-03 есть — память об акте в стоячем поле.
    ⊙ `kernel` — масштаб, заданный снаружи (поправка посадки идёт в масштабе ЗАПУСКА); без него
      масштаб есть ширина кольца, в котором точка стои́т. Наружу — (x, y, масштаб первого шага).
    ⚠ `max_iter` и допуск в десятую ширины — учёт сходимости, не физика."""
    R, S = prio.shape
    ecc = np.asarray(ecc, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    edge = np.asarray(edge, dtype=float)
    width = np.diff(edge)
    cx = ecc[:, None] * np.cos(alpha)[None, :]
    cy = ecc[:, None] * np.sin(alpha)[None, :]
    area = (width * ecc * (2.0 * np.pi / S))[:, None] * np.ones((1, S))
    w0 = np.clip(np.asarray(prio, dtype=float), 0.0, None) * area
    p = np.array([float(start[0]), float(start[1])])
    sig0 = None
    for _ in range(max(1, int(max_iter))):
        if kernel is not None:
            sig = max(float(kernel), 1e-9)
        else:
            r = int(np.clip(np.searchsorted(edge, float(np.hypot(p[0], p[1])), side="right") - 1, 0, R - 1))
            sig = max(float(width[r]), 1e-9)
        if sig0 is None:
            sig0 = sig
        w = w0 * np.exp(-((cx - p[0]) ** 2 + (cy - p[1]) ** 2) / (2.0 * sig * sig))
        tot = float(w.sum())
        if tot <= 1e-12:
            break
        q = np.array([float((w * cx).sum() / tot), float((w * cy).sum() / tot)])
        moved = float(np.hypot(q[0] - p[0], q[1] - p[1]))
        p = q
        if moved < 0.1 * sig:
            break
    return float(p[0]), float(p[1]), float(sig0 if sig0 is not None else 0.0)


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
    prio = saccade_field(a, sight, field=field) if _chooses else None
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
    # ОСТАТОК стоячего поля ПРИ ЭТОМ ВЗГЛЯДЕ: глаз видит оттуда, где стои́т, и следующая саккада
    # есть ОТНОСИТЕЛЬНОЕ движение, а не адрес на карте. Поле при этом стои́т на голове и читается
    # каждым взглядом своей сеткой (`InnerEye.read`), так что сравнивается подобное.
    # ⊙ ВОЗВРАТНОЕ ТОРМОЖЕНИЕ ЗДЕСЬ НЕ ПИШЕТСЯ — оно есть память поля об АКТЕ: `foveate` метит
    #   фиксацию осмотренной (`InnerEye.inspect`), и осмотренное не манит шириной фовеи, пока мир
    #   там не удивит снова. Ни радиуса внимания, ни обнуления окрестности, ни часов.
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
    _edg = np.asarray(sight.edge if sight is not None and getattr(sight, "edge", None) is not None
                      else _eye._ang[1], dtype=float)

    def _cell_rad(r, sp):
        return (float(_ecc[r]) * np.cos(float(_alp[sp])), float(_ecc[r]) * np.sin(float(_alp[sp])))

    def _land(prio_, start, g_from):
        """ПОСАДКА = ОСЕДАНИЕ ОТ ПОБЕДИТЕЛЯ ⊕ ПОПРАВКА В МАСШТАБЕ ЗАПУСКА. Первичная саккада садится
        по грубым клеткам и промахивается на долю их ширины (мерено: 1.3…2° при вещи в 4° на 20°,
        наружу — грубые клетки по обе стороны вещи отвечают почти поровну); у зверя её достраивает
        КОРРЕКТИВНАЯ саккада. Здесь то же: приземлившись, глаз смотрит и съезжает к центру тяжести
        энергии в масштабе ТОЙ клетки, что вещь нашла, — по тонким клеткам, уже накрывшим вещь.
        Без метки осмотра: поправка есть завершение того же выбора, а не новый."""
        dx_, dy_, sig0 = settle_landing(prio_, start, _ecc, _alp, _edg)
        g_new = (g_from[0] + dx_, g_from[1] + dy_)
        if sig0 > 0.0:
            s_land = _eye.look(frames_obj, gaze=g_new)
            ox, oy, _ = settle_landing(saccade_field(a, sight=s_land), (0.0, 0.0), _ecc, _alp, _edg,
                                       kernel=sig0)
            g_new = (g_new[0] + ox, g_new[1] + oy)
        return g_new

    g_rad = (0.0, 0.0)                       # где глаз стои́т СЕЙЧАС, рад от оси источника
    if gaze is not None:
        gx0, gy0 = float(gaze[0]), float(gaze[1])
        g_rad = (np.arctan((gx0 - 0.5) * W / max(_focal, 1e-9)),
                 -np.arctan((gy0 - 0.5) * H / max(_focal, 1e-9)))
    elif hold is not None and prio is not None:
        hold_gaze(prio, hold, a.shape[:2], _fov, sight)
        g_rad = _land(prio, _cell_rad(*tuple(hold.get("cell", (0, 0)))), (0.0, 0.0))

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
        # ⭐⭐⭐ АКТ ПУБЛИКУЕТСЯ, А НЕ ПЕРЕ-ВЫВОДИТСЯ. Скан уже держит взгляд в радианах
        # (`g_rad`) — и до сих пор всякий потребитель добывал его обратно из ОКРУГЛЁННЫХ пикселей
        # `pos`, то есть выводил собственный вход и терял на округлении (`feed_visual_field` для
        # моторного слота · `object_chunk_probe` для кода вещи). Судьям он нужен целиком: они живут
        # в тех же радианах, что и `look(gaze=…)`, и округление до пикселя — их собственный шум.
        # ⊙ НУЛЕВАЯ ФИКСАЦИЯ — УНАСЛЕДОВАННЫЙ ВЗГЛЯД, ВЫБОРА В НЕЙ НЕТ: глаз смотрит оттуда, где
        # стоял. Выбор начинается с первой, и отсчёт ВЕЩИ начинается там же.
        fixations.append({"pos": (int(px), int(py)), "act": (float(g_rad[0]), float(g_rad[1])),
                          "concept": concept,
                          "score": float(score), "foveal": crop, "features": feats})
        if not _chooses or k + 1 >= max(1, n_fixations):
            break
        # ⊙ СЛЕДУЮЩИЙ ВЗГЛЯД ЧИТАЕТСЯ ОТСЮДА: вид берётся ПРИ НЫНЕШНЕМ взгляде, поле читается его
        #   сеткой, и максимум остатка даёт направление ОТНОСИТЕЛЬНО него.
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
        # ⊙ ПОСАДКА — ОСЕДАНИЕ ЛАНДШАФТА ОТ ПОБЕДИТЕЛЯ (`settle_landing`): в центр тяжести в масштабе
        #   клетки, а не на самую яркую клетку. `argmax` остаётся тем, чем ему позволено быть, —
        #   записью, откуда оседание началось.
        _r, _sp = np.unravel_index(int(np.argmax(prio)), prio.shape)
        g_rad = _land(prio, _cell_rad(int(_r), int(_sp)), g_rad)   # саккада ОТНОСИТЕЛЬНА, как у зверя
    return fixations


# ⊗ `reading_scan` СНЯТ 08-28 вместе с чтением: саккадный ход ПО СТРОКЕ есть
#   поведение чтения, а не физика поля с одним минимумом. Вернётся от обычного зрения.
