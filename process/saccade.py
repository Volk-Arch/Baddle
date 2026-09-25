"""Куда смотреть: ландшафт саккадного поля, посадка, радиус фовеи и взгляд как процесс.

Манит остаток стоячего поля (`saccade_field`) — собственное незнание. Взгляд — процесс, не выбор (`gaze_process`): мысль
ведёт его, саккады рождаются накоплением до порога, и он стоит на том, на что сел.
"""
from __future__ import annotations

import numpy as np


def gaze_frac(rad, shape, fov_deg: float = 90.0):
    """Угол (x, y; рад от оси источника) → взгляд долей кадра: тот же фокус, каким глаз переводит пиксель в
    угол (`adapters.eye.gaze_px`), в обратную сторону. Доля может выйти за [0, 1] — направление за краем острого
    кадра покрывает широкая камера."""
    import numpy as _np
    from adapters.eye import focal_px
    h, w = int(shape[0]), int(shape[1])
    f = focal_px(float(fov_deg), w)
    return (0.5 + f * _np.tan(float(rad[0])) / w, 0.5 - f * _np.tan(float(rad[1])) / h)


def saccade_field(frame: np.ndarray, sight, field: "object | None" = None, spare=None, want=None) -> np.ndarray:
    """Ландшафт саккадного поля (RINGS, SPOKES) в клетках сетчатки, не в пикселях: пиксели есть только у острого
    кадра, а сетчатка шире. Ландшафт — остаток стоячего поля (`adapters/inner_eye`) при этом взгляде: манит, где мир
    не сошёлся с ожиданием, осмотренное не манит (`InnerEye.landscape`); движение уже внутри остатка; `want` —
    ожидаемая раскладка места впереди, входит остатком против памяти. Без поля — энергия видимых клеток, делённая на
    их среднюю (у пустого поля остаток равен энергии): доля необъяснённого, не размах — нормировка размахом скрыто
    подстраивала бы усиление на каждый кадр. `sight` — снятый взгляд этого кадра, `spare` — направление идущей
    фиксации (рад, система головы): её собственные метки осмотра её не тормозят (`InnerEye.inspected`)."""
    a = np.asarray(frame)
    if a.ndim < 2:
        return np.zeros((1, 1))
    s_now = sight
    if field is not None and field.n:
        return np.asarray(field.landscape(s_now, spare=spare, want=want), dtype=float)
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
    from adapters.eye import cell_dirs
    R, S = prio.shape
    ecc = np.asarray(ecc, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    edge = np.asarray(edge, dtype=float)
    width = np.diff(edge)
    cx, cy = cell_dirs(ecc, alpha)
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
    from adapters.eye import cell_dirs
    ecc = np.asarray(ecc, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    edge = np.asarray(edge, dtype=float)
    if sig <= 0.0:
        return 0.0
    cx, cy = cell_dirs(ecc, alpha)
    area = (np.diff(edge) * ecc * (2.0 * np.pi / len(alpha)))[:, None] * np.ones((1, len(alpha)))
    r2 = (cx - float(at[0])) ** 2 + (cy - float(at[1])) ** 2
    w = np.clip(np.asarray(prio, dtype=float), 0.0, None) * area * np.exp(-r2 / (2.0 * sig * sig))
    t = float(w.sum())
    return float(np.sqrt((w * r2).sum() / t)) if t > 1e-12 else 0.0


def bias_field(prio: np.ndarray, pulls, shape, fov_deg: float = 90.0, sight=None) -> np.ndarray:
    """Тяги ожидания на ландшафте: `pulls` = [(x, y долей кадра, сила), …]. Тянется клетка, чьё направление — взгляд
    `sight` ⊕ смещение клетки, не одно смещение — ближе к названной точке, шириной 0.3 кадра; тяги складываются, ландшафт
    умножается на единицу ⊕ их сумму, так что громкая неожиданность берёт своё."""
    from adapters.eye import cell_dirs, default_eye, focal_px
    pulls = [(float(p[0]), float(p[1]), max(0.0, float(p[2]))) for p in pulls]
    if not any(p[2] > 0.0 for p in pulls):
        return prio
    eye = default_eye()
    ecc = np.asarray(sight.ecc if sight is not None else eye.ecc_of(), dtype=float)
    al = np.asarray(sight.alpha if sight is not None else eye._alpha, dtype=float)
    g0 = sight.gaze if sight is not None else (0.0, 0.0)
    h, w = int(shape[0]), int(shape[1])
    f = focal_px(float(fov_deg), w)
    ax, ay = cell_dirs(ecc, al, g0)
    gx = 0.5 + f * np.tan(ax) / w
    gy = 0.5 - f * np.tan(ay) / h
    pull = sum(s * np.exp(-((gx - bx) ** 2 + (gy - by) ** 2) / (2.0 * 0.3 ** 2)) for bx, by, s in pulls)
    return prio * (1.0 + pull)


def fovea_radius(shape, fov_deg: "float | None" = None) -> float:
    """Радиус фовеи в пикселях сетки `shape` — из угла самой сетчатки: граница первой полосы колец (`_BAND_EDGES`),
    та же, по которой глаз делит слот на полосы."""
    import math as _m
    from adapters.eye import SHARP_CAM, default_eye, focal_px, _BAND_EDGES
    fov = float(SHARP_CAM[1] if fov_deg is None else fov_deg)
    _, edge = default_eye()._angles()      # углы у тела, не у кадра
    f = focal_px(fov, int(shape[1]))       # фокус — тот же закон, что у глаза
    return max(f * _m.tan(float(edge[_BAND_EDGES[1]])), 1.0)


def gaze_process(drive: np.ndarray, rest, state: dict, region, dirs, *, dt: float, moment: float) -> "tuple | None":
    """ВЗГЛЯД — ПРОЦЕСС, а не выбор (Игорь 09-25: «это процесс, его грани; никаких аргмаксов»). Одно поле накопления над
    клетками прямого взгляда, три грани: (1) ВЕДЁТ МЫСЛЬ — держимая мыслью вещь и путь тела входят в побуждение сверху
    (`bias_field`, `Stream._select_gaze`); (2) САККАДЫ САМИ — каждое место копит за миг `moment`, насколько его побуждение
    выше того, что держит фиксация (накопление до порога — нейроны накопления верхних бугорков: Carpenter & Williams 1995,
    LATER; Trappenberg и др. 2001), и место, накопившее обычное побуждение поля (среднее по видимым клеткам), зажигает
    саккаду — взгляд уходит в популяционный вектор накопленного сверх порога (Lee, Rohrer & Sparks 1988: саккада — среднее
    популяции, не победитель). Клетка карты — её нейрон: популяция считается клетками, и центр, как у сетчатки и бугорков,
    увеличен (⊗ телесным углом, 09-25: пятно пути у фовеи весило горсть клеток против периферии — взгляд у пути 1% тиков);
    (3) ВЗГЛЯД СТОИТ на том, на что сел: держимое (фовея ⊕ протяжённость найденного)
    держит своё побуждение, бодрость его спадает от единицы к половине за время торможения возврата (`IOR_TAU_S`), — в мире,
    который объяснён, идущий и думающий смотрит, куда смотрел, и накоплению не из чего расти. ПОКОЙ ВЗГЛЯДА — путь тела
    (`rest`): его тяга входит в то, что предлагает место, но держимое её не устаёт — отдыхать не значит всматриваться; взгляд,
    ушедший к вещи, устаёт и возвращается к пути.
    `drive` — побуждение (RINGS, SPOKES); `rest` — тяга покоя (та же форма; нули — покоя нет); `region` — клетки держимого или
    None (фиксации нет); `dirs` — (x, y) клеток, рад.
    `state` мутируется: `build` — накопленное, `held_s` — сколько секунд мира держится фиксация.
    → направление саккады (x, y), рад, или None — взгляд держит.
    ⊗ Держать клетку и соперник-argmax (до 09-25): посадка оседала с вершины на соседнюю клетку, вершина тут же её
    побеждала — на записи кольца 10.9 ухода в секунду, фиксация держалась один тик (p50); ⊗ соперник в разбросе кадра и
    усталость против своего рекорда удержания — рекорд, прожитый короткими фиксациями, сам их укорачивал (храповик)."""
    from adapters.inner_eye import IOR_TAU_S
    from core.suppression_posterior import HALF_SATURATED
    r = np.clip(np.asarray(rest, dtype=float), 0.0, None)
    d = np.clip(np.asarray(drive, dtype=float), 0.0, None)
    a = (d > 0.0).astype(float)                                   # видящие клетки — нейроны карты
    if not a.sum() > 0.0:
        state["build"] = None
        return None
    ordinary = float((d * a).sum() / a.sum())                    # обычное побуждение поля
    ax, ay = np.asarray(dirs[0], dtype=float), np.asarray(dirs[1], dtype=float)
    if region is None:
        # держать нечего: взгляд садится в популяционный вектор того, что места предлагают сверх обычного
        w = np.clip(d + r - ordinary, 0.0, None) * a
        state["build"], state["held_s"] = None, 0.0
        return (float((w * ax).sum() / w.sum()), float((w * ay).sum() / w.sum())) if w.sum() > 0.0 else None
    held = np.asarray(region, dtype=bool)
    awake = HALF_SATURATED + (1.0 - HALF_SATURATED) * float(np.exp(-float(state["held_s"]) / IOR_TAU_S))
    ha = a[held].sum()
    hold = (awake * float((d[held] * a[held]).sum() / ha) + float((r[held] * a[held]).sum() / ha)
            if ha > 0.0 else 0.0)                                                   # что держит фиксация
    excess = np.where(held, 0.0, np.clip(d + r - hold, 0.0, None))
    build = state["build"] if state["build"] is not None and state["build"].shape == d.shape else np.zeros_like(d)
    build = build + (excess - build) * min(1.0, float(dt) / float(moment))
    over = np.clip(build - ordinary, 0.0, None) * a
    if not over.sum() > 0.0:
        state["build"], state["held_s"] = build, float(state["held_s"]) + float(dt)
        return None
    state["build"], state["held_s"] = None, 0.0                  # вспышка тратит накопленное; новая фиксация свежа
    return float((over * ax).sum() / over.sum()), float((over * ay).sum() / over.sum())
