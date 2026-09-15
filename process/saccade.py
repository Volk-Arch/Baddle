"""Куда смотреть: ландшафт саккадного поля, посадка, радиус фовеи, удержание взгляда и скан.

Манит остаток стоячего поля (`saccade_field`) — собственное незнание. Взгляд — удерживаемое состояние, а не argmax
по кадру: соперник должен победить держащего в разбросе кадра (`hold_gaze`).
"""
from __future__ import annotations

import numpy as np


def gaze_of_cell(r: int, sp: int, shape, fov_deg: float = 90.0, sight=None):
    """Клетка (r, sp) → взгляд долей кадра (x, y; 0.5 — центр). Направление клетки объявляет сам глаз (`ecc` ⊕
    `alpha`), доля получается тем же фокусом, что у `gaze_px`. Доля может выйти за [0, 1]: клетка за краем
    острого кадра — направление, которое покрывает широкая камера."""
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
    """Угол (x, y; рад от оси источника) → взгляд долей кадра — закон `gaze_of_cell` от произвольного угла."""
    import numpy as _np
    from adapters.eye import focal_px
    h, w = int(shape[0]), int(shape[1])
    f = focal_px(float(fov_deg), w)
    return (0.5 + f * _np.tan(float(rad[0])) / w, 0.5 - f * _np.tan(float(rad[1])) / h)


def saccade_field(frame: np.ndarray, sight: "object | None" = None,
                  field: "object | None" = None, spare=None) -> np.ndarray:
    """Ландшафт саккадного поля (RINGS, SPOKES) в клетках сетчатки, не в пикселях: пиксели есть только у острого
    кадра, а сетчатка шире. Ландшафт — остаток стоячего поля (`adapters/inner_eye`) при этом взгляде: манит, где мир
    не сошёлся с ожиданием, осмотренное не манит (`InnerEye.landscape`); движение уже внутри остатка. Без поля —
    энергия видимых клеток, делённая на их среднюю (у пустого поля остаток равен энергии): доля необъяснённого, не
    размах — нормировка размахом скрыто подстраивала бы усиление на каждый кадр. `sight` — уже снятый взгляд этого
    кадра; `spare` — направление идущей фиксации (рад, система головы): её собственные метки осмотра её не тормозят
    (`InnerEye.inspected`)."""
    from adapters.eye import default_eye
    a = np.asarray(frame)
    if a.ndim < 2:
        return np.zeros((1, 1))
    s_now = sight if sight is not None else default_eye().look(a)
    if field is not None and field.n:
        return np.asarray(field.landscape(s_now, spare=spare), dtype=float)
    z = np.asarray(s_now.z)
    seen = np.asarray(s_now.seen, dtype=bool)
    sal = np.where(seen, np.abs(z).sum(axis=2), 0.0)               # чего глаз не видит — не манит
    e = float(np.abs(z).sum(axis=2)[seen].mean()) if seen.any() else 0.0
    return sal / e if e > 1e-12 else np.zeros_like(sal)


def settle_landing(prio: np.ndarray, start, ecc, alpha, edge, kernel: "float | None" = None) -> tuple:
    """Посадка — оседание ландшафта, а не его максимум: из `start` (рад) взгляд съезжает к центру тяжести ландшафта
    в масштабе клетки, в которой стоит, до неподвижной точки (mean shift; у зверя — global effect верхних бугорков).
    `argmax` сел бы на край вещи: энергия живёт на краях. Вес клетки — якобиан лог-полярной сетки (ширина кольца ×
    шаг спицы), иначе сотни клеток фовеи тянули бы посадку счётом, а не площадью. `kernel` — масштаб снаружи
    (поправка идёт в масштабе запуска); без него — ширина кольца под точкой. Кончается, когда сдвиг тоньше десятой
    масштаба или перестаёт сжиматься. → (x, y рад, масштаб первого шага)."""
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
    sig0, last = None, None
    while True:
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
        if moved < 0.1 * sig or (last is not None and moved >= last):
            break
        last = moved
    return float(p[0]), float(p[1]), float(sig0 if sig0 is not None else 0.0)


def land_step(eye, frames_obj, arr, gaze_dir, kernel: float) -> tuple:
    """Один корректирующий взгляд посадки — общий скану застывшего кадра (`_land`) и потоку (`Stream._select_gaze`):
    взгляд с места, где глаз стоит, читает только форму (цвет посадке не нужен), оседает к центру тяжести своего
    ландшафта в масштабе запуска `kernel` и там же мерит протяжённость найденного. → (поправка x, поправка y,
    протяжённость), рад."""
    s_land = eye.look(frames_obj, gaze=gaze_dir, colour=False)
    p_land = saccade_field(arr, sight=s_land)
    ox, oy, _ = settle_landing(p_land, (0.0, 0.0), s_land.ecc, s_land.alpha, s_land.edge, kernel=kernel)
    ext = found_extent(p_land, (0.0, 0.0), s_land.ecc, s_land.alpha, s_land.edge, kernel)
    return float(ox), float(oy), float(ext)


def found_extent(prio: np.ndarray, at, ecc, alpha, edge, sig: float) -> float:
    """Протяжённость найденного — среднеквадратичный радиус ландшафта вокруг `at` (рад, в системе того взгляда, чей
    ландшафт) в гауссовом окне `sig` (масштаб запуска); вес — якобиан сетки. Ноль — нечего мерить. На равномерной
    энергии (шум) это √2·sig — мера окна, а не вещи."""
    ecc = np.asarray(ecc, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    edge = np.asarray(edge, dtype=float)
    if sig <= 0.0:
        return 0.0
    cx = ecc[:, None] * np.cos(alpha)[None, :]
    cy = ecc[:, None] * np.sin(alpha)[None, :]
    area = (np.diff(edge) * ecc * (2.0 * np.pi / len(alpha)))[:, None] * np.ones((1, len(alpha)))
    r2 = (cx - float(at[0])) ** 2 + (cy - float(at[1])) ** 2
    w = np.clip(np.asarray(prio, dtype=float), 0.0, None) * area * np.exp(-r2 / (2.0 * sig * sig))
    t = float(w.sum())
    return float(np.sqrt((w * r2).sum() / t)) if t > 1e-12 else 0.0


def bias_field(prio: np.ndarray, bias, shape, fov_deg: float = 90.0, sight=None) -> np.ndarray:
    """Тяга ожидания на ландшафте: `bias` = (x, y долей кадра, сила). Тянется клетка, чьё направление — взгляд
    `sight` ⊕ смещение клетки, не одно смещение — ближе к названной точке, шириной 0.3 кадра; ландшафт умножается,
    так что громкая неожиданность берёт своё."""
    from adapters.eye import default_eye, focal_px
    bx, by, bstr = float(bias[0]), float(bias[1]), max(0.0, float(bias[2]))
    if bstr <= 0.0:
        return prio
    eye = default_eye()
    ecc = np.asarray(sight.ecc if sight is not None else eye.ecc_of(), dtype=float)
    al = np.asarray(sight.alpha if sight is not None else eye._alpha, dtype=float)
    g0 = sight.gaze if sight is not None else (0.0, 0.0)
    h, w = int(shape[0]), int(shape[1])
    f = focal_px(float(fov_deg), w)
    gx = 0.5 + f * np.tan(float(g0[0]) + ecc[:, None] * np.cos(al)[None, :]) / w
    gy = 0.5 - f * np.tan(float(g0[1]) + ecc[:, None] * np.sin(al)[None, :]) / h
    d2 = (gx - bx) ** 2 + (gy - by) ** 2
    return prio * (1.0 + bstr * np.exp(-d2 / (2.0 * 0.3 ** 2)))


def fovea_radius(shape, fov_deg: "float | None" = None) -> float:
    """Радиус фовеи в пикселях сетки `shape` — из угла самой сетчатки: граница первой полосы колец (`_BAND_EDGES`),
    та же, по которой глаз делит слот на полосы."""
    import math as _m
    from adapters.eye import SHARP_CAM, default_eye, focal_px, _BAND_EDGES
    fov = float(SHARP_CAM[1] if fov_deg is None else fov_deg)
    _, edge = default_eye()._angles()      # углы у тела, не у кадра
    f = focal_px(fov, int(shape[1]))       # фокус — тот же закон, что у глаза
    return max(f * _m.tan(float(edge[_BAND_EDGES[1]])), 1.0)


#: за сколько секунд мира тает свой рекорд удержания — время, не число вызовов
_HOLD_RECORD_S = 5.0


def hold_gaze(field: np.ndarray, state: dict, shape, fov_deg: float, sight, *, dt: float) -> "tuple[float, float]":
    """Удержание взгляда: соперничество ⊕ усталость ⊕ релаксация (`docs/wave-operations.ru.md` §6-7-9). `state`
    мутируется на месте: `{'cell': (r, sp) | None, 'held_s': сколько секунд мира держится, 'max': свой рекорд
    удержания}`; `dt` — секунды мира с прошлого взгляда. Держится клетка, а не доля кадра: при смене источника
    (острый ⊕ широкий) клетка остаётся собой. → взгляд долей кадра (`gaze_of_cell`)."""
    r0, sp0 = np.unravel_index(int(np.argmax(field)), field.shape)
    cell = (int(r0), int(sp0))                           # сильнейший соперник этого кадра
    pc = state["cell"]
    if pc is not None and 0 <= pc[0] < field.shape[0] and 0 <= pc[1] < field.shape[1]:
        from core.suppression_posterior import HALF_SATURATED
        held_drive = float(field[pc[0], pc[1]])
        held = float(state["held_s"]) + float(dt)
        mx = max(held, float(state["max"]) * float(np.exp(-float(dt) / _HOLD_RECORD_S)))
        state["max"] = mx
        # усталость: чем ближе удержание к своему рекорду, тем легче сопернику (бодрость от единицы к половине)
        awake = HALF_SATURATED + (1.0 - HALF_SATURATED) * (1.0 - min(1.0, held / mx)) if mx > 0.0 else 1.0
        if float(field[r0, sp0]) - held_drive < awake * float(field.std()):
            cell = tuple(pc)
            state["held_s"] = held
        else:
            state["held_s"] = 0.0
    state["cell"] = cell
    return gaze_of_cell(cell[0], cell[1], shape, fov_deg, sight)


def saccade(frame: np.ndarray, foveate, n_fixations: int = 1,
            bias: "tuple[float, float, float] | None" = None,
            hold: "dict | None" = None,
            gaze: "tuple[float, float] | None" = None,
            sight: "object | None" = None,
            fov_deg: float = 90.0,
            field: "object | None" = None,
            frames_obj: "object | None" = None):
    """Jump the fovea across the saccade landscape; foveate (recognise) each fixation.
    → [{pos: px, act: взгляд в рад от оси источника, features, scale}]; нулевая фиксация — унаследованный взгляд.
    `n_fixations` — бюджет времени тика, а не решение о вещи."""
    a = np.asarray(frame)
    H, W = a.shape[:2]
    _chooses = gaze is None or int(n_fixations) > 1
    _fov = float(fov_deg)
    from adapters.eye import focal_px as _fpx
    _focal = _fpx(_fov, W)
    prio = saccade_field(a, sight, field=field) if _chooses else None
    if bias is not None and prio is not None:
        prio = bias_field(prio, bias, a.shape[:2], _fov, sight)
    # скан идёт от текущего взгляда, а не по карте, снятой один раз: ландшафт — остаток поля при этом взгляде
    # (`InnerEye.read`), следующая саккада — относительное движение. Возвратное торможение здесь не пишется:
    # `foveate` метит фиксацию осмотренной (`InnerEye.inspect`), и осмотренное не манит, пока мир там не удивит снова.
    from adapters.eye import default_eye as _de
    _eye = _de()
    # разложенный кадр нужен скану на каждой фиксации: поданный берётся даром, иначе раскладываем сами
    if frames_obj is None:
        frames_obj = _eye.frames(a, fov_deg=_fov)
    _ecc = np.asarray(sight.ecc if sight is not None else _eye.ecc_of(), dtype=float)
    _alp = np.asarray(sight.alpha if sight is not None else _eye._alpha, dtype=float)
    _edg = np.asarray(sight.edge if sight is not None and sight.edge is not None
                      else _eye._ang[1], dtype=float)

    def _cell_rad(r, sp):
        return (float(_ecc[r]) * np.cos(float(_alp[sp])), float(_ecc[r]) * np.sin(float(_alp[sp])))

    def _land(prio_, start, g_from):
        """Посадка: оседание от победителя ⊕ корректирующие взгляды, пока поправка сжимается и толще фовеи.
        Первичная саккада по грубым клеткам перелетает (клетки за вещью крупнее, энергия размазана наружу); глаз
        смотрит с места посадки и оседает снова в масштабе запуска — у зверя это вторичная корректирующая саккада.
        Цена: на коротких саккадах поправки могут увести по гребню в осмотренную полосу. Поправка — завершение того
        же выбора, поэтому метку осмотра не ставит. Отвергнутые формы — `planning/rejected.md`."""
        dx_, dy_, sig0 = settle_landing(prio_, start, _ecc, _alp, _edg)
        g_new = (g_from[0] + dx_, g_from[1] + dy_)
        # протяжённость найденного — размах энергии в окне запуска с места посадки (`found_extent`); ноль — у
        # унаследованного взгляда
        _scale[0] = 0.0
        last = None
        while sig0 > 0.0:                            # поправки идут, пока сжимаются и толще фовеи — как у потока
            ox, oy, _scale[0] = land_step(_eye, frames_obj, a, g_new, sig0)
            step = float(np.hypot(ox, oy))
            if last is not None and (step < float(_eye.thf) or step >= last):
                break
            g_new = (g_new[0] + ox, g_new[1] + oy)
            last = step
        return g_new

    _scale = [0.0]                           # [размах найденного] текущей фиксации (0 — унаследованный взгляд)
    g_rad = (0.0, 0.0)                       # где глаз стои́т сейчас, рад от оси источника
    if gaze is not None:
        gx0, gy0 = float(gaze[0]), float(gaze[1])
        g_rad = (np.arctan((gx0 - 0.5) * W / max(_focal, 1e-9)),
                 -np.arctan((gy0 - 0.5) * H / max(_focal, 1e-9)))
    elif hold is not None and prio is not None:
        hold_gaze(prio, hold, a.shape[:2], _fov, sight, dt=0.0)   # застывший кадр: время мира между взглядами скана не идёт
        g_rad = _land(prio, _cell_rad(*tuple(hold["cell"])), (0.0, 0.0))

    fixations = []
    for k in range(max(1, n_fixations)):
        gx, gy = gaze_frac(g_rad, a.shape[:2], _fov)
        px, py = int(round(gx * W)), int(round(gy * H))
        try:
            # фовеация — взгляд, а не вырезка: лог-полярная сетчатка сама даёт разрешение там, куда смотрит, и
            # сохраняет угловой размер вещи; взгляд — долей полукадра, как всякий моторный канал
            feats = foveate(a, (2.0 * gx - 1.0, -(2.0 * gy - 1.0)))   # признаки взгляда (или None)
        except Exception:
            feats = None
        # `act` — взгляд в радианах, как у `look(gaze=…)`: потребители не выводят его обратно из округлённых `pos`
        fixations.append({"pos": (int(px), int(py)), "act": (float(g_rad[0]), float(g_rad[1])),
                          "features": feats, "scale": float(_scale[0])})
        if not _chooses or k + 1 >= max(1, n_fixations):
            break
        # следующий взгляд читается отсюда: вид при нынешнем взгляде, максимум остатка — направление относительно него
        s_here = _eye.look(frames_obj, gaze=g_rad)
        prio = saccade_field(a, sight=s_here, field=field)
        if bias is not None:
            prio = bias_field(prio, bias, a.shape[:2], _fov, s_here)
        if not np.any(prio > 0):
            break
        # правила остановки нет: остаток вне фовеи ненулевой всегда (поле держит те места грубо); уход происходит
        # сам — осмотренное объяснено, максимум ушёл; возврат разрешён — отведённый взгляд оставляет грубую версию,
        # и она снова удивит. `argmax` — лишь откуда начинается оседание (`_land`)
        _r, _sp = np.unravel_index(int(np.argmax(prio)), prio.shape)
        g_rad = _land(prio, _cell_rad(int(_r), int(_sp)), g_rad)   # саккада относительна, как у зверя
    return fixations
