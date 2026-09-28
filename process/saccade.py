"""Куда смотреть: ландшафт саккадного поля, память актов взгляда, посадка и взгляд как процесс.

Манит остаток стоячего поля (`saccade_field`) — собственное незнание; осмотренное не манит (`Marks` — метки осмотра едут с миром
чтениями поля). Взгляд — процесс, не выбор (`gaze_process`): мысль ведёт его, саккады рождаются накоплением до порога, и он
стоит на том, на что сел.
"""
from __future__ import annotations

import numpy as np


#: торможение возврата тает и ВРЕМЕНЕМ, с мира: у человека IOR появляется через ~300 мс после ухода внимания и сходит
#: за ~3 с (Posner & Cohen 1984; Klein 2000, обзор; Samuel & Kat 2003, ход во времени) — метка, тающая лишь остатком
#: мира, на ровной дороге не таяла вовсе, и глазу было некуда вернуться, пока файл вещи жив (роадмап 47)
IOR_TAU_S = 1.0


class Marks:
    """МЕТКИ ОСМОТРА — торможение возврата как память об акте взгляда: фиксация метит своё направление осмотренным — в
    координатах акта (система головы), шириной фовеи, а не полем на клетках: в периферии клетки шире метки. Метка едет с миром
    (`carry` — ходом мира в её направлении, чтением стоячего поля), тает там, где мир снова удивил, и тает временем
    (`IOR_TAU_S`)."""

    def __init__(self):
        self.acts: list = []          # осмотренные направления: [x, y, след]

    def inspect(self, gaze) -> None:
        """Фиксация метит своё направление осмотренным."""
        self.acts.append([float(gaze[0]), float(gaze[1]), 1.0])

    def carry(self, shift_at, unexplained_at, dt: float) -> None:
        """Шаг мира: метки едут с содержимым своим местным ходом (`shift_at` — ход мира в направлениях, чтение поля), тают там,
        где мир снова удивил (`unexplained_at` — необъяснённое у клетки, что держит направление), и тают временем — торможение
        возврата у зверя держится секунды, не пока мир не удивит. `dt` — секунд мира шага."""
        if not self.acts:
            return
        a = np.asarray(self.acts, dtype=float)
        a[:, :2] += shift_at(a[:, :2])
        a[:, 2] *= (1.0 - unexplained_at(a[:, :2])) * float(np.exp(-max(0.0, float(dt)) / IOR_TAU_S))
        for m, row in zip(self.acts, a.tolist()):            # метка — тот же предмет: едет и тает на месте
            m[:] = row
        self.acts = [m for m in self.acts if m[2] > 1e-2]     # учёт, не физика: истаявшее не хранится

    def covered(self, sight, spare=None) -> np.ndarray:
        """(RINGS, SPOKES) — доля направления каждой клетки взгляда `sight`, уже накрытая осмотром: след акта на всём, что легло
        в его фовею (фовея сетчатки), и ничего вне её; сумма по актам, зажатая единицей. `spare` — направление идущей фиксации
        (система головы, рад): метки в фовее вокруг него не в счёт — торможение тормозит возврат, а не взгляд, который ещё стоит
        (иначе в потоке фиксация сбрасывала бы себя с вещи на следующем кадре)."""
        from adapters.eye import cell_dirs, default_eye
        ecc, alpha = np.asarray(sight.ecc, dtype=float), np.asarray(sight.alpha, dtype=float)
        if not self.acts:
            return np.zeros((ecc.size, alpha.size), dtype=np.float32)
        fovea = float(default_eye().thf)
        a = np.asarray(self.acts, dtype=float)
        if spare is not None:
            a = a[np.hypot(a[:, 0] - float(spare[0]), a[:, 1] - float(spare[1])) > fovea]
            if a.shape[0] == 0:
                return np.zeros((ecc.size, alpha.size), dtype=np.float32)
        cx, cy = cell_dirs(ecc, alpha, sight.gaze)
        d = np.hypot(cx[..., None] - a[None, None, :, 0], cy[..., None] - a[None, None, :, 1])
        f = (a[None, None, :, 2] * (d <= fovea)).sum(axis=2)
        return np.minimum(f, 1.0).astype(np.float32)


def saccade_field(sight, field: "object | None" = None, marks: "Marks | None" = None, spare=None, mem=None) -> np.ndarray:
    """Ландшафт саккадного поля (RINGS, SPOKES) в клетках сетчатки: пикселей у взгляда нет. Ландшафт при этом взгляде — что
    манит фовею: остаток стоячего поля (`InnerEye.residual`: чего поле здесь не объяснило; ландшафт читают тем же взглядом,
    каким поле шагнуло — после саккады весь взгляд новое, и манит энергия) ⊕ энергия клетки как есть (что фовея досмотрит:
    тонкого остатка грубая клетка знать не может) ⊕ остаток против ПАМЯТИ (`mem` — на клетку взгляда, `Gaze.want_cells`: где
    раскладка на карте головы расходится с ожидаемой, там мир меняется в место, и туда тянет; ожидание входит предсказанием в
    тех же единицах энергии, а не множителем на ландшафт), без осмотренного (`marks` — метки осмотра; `spare` — направление
    идущей фиксации, рад, система головы: её собственные метки её не тормозят); безразмерно энергией вида. Без поля — энергия
    видимых клеток, делённая на их среднюю (у пустого поля остаток равен энергии): доля необъяснённого, не размах —
    нормировка размахом скрыто подстраивала бы усиление на каждый кадр."""
    s_now = sight
    if field is not None and field.n:
        z = np.asarray(s_now.z)
        seen = np.asarray(s_now.seen, dtype=bool)
        sal = np.where(seen, field.residual() + np.abs(z).sum(axis=2), 0.0)
        if mem is not None:
            sal = sal + np.where(seen, mem, 0.0)
        e = float(np.abs(z).sum(axis=2)[seen].mean()) if seen.any() else 0.0
        if e <= 1e-12:
            return np.zeros_like(sal)
        return np.asarray((sal / e) * (1.0 - (marks.covered(s_now, spare) if marks is not None
                                               else np.zeros(sal.shape, dtype=np.float32))), dtype=float)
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


def land_step(seen, kernel: float) -> tuple:
    """Поправка посадки из взгляда, которым глаз сел (`seen` — взгляд этого мига, его крупные клетки): оседание к центру
    тяжести его ландшафта в масштабе запуска `kernel` и протяжённость найденного там же. → (поправка x, поправка y,
    протяжённость), рад — от точки, куда смотрел тот взгляд."""
    s_land = seen
    p_land = saccade_field(s_land)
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


def spot(sight, at) -> np.ndarray:
    """ЦЕЛЬ СВЕРХУ — ПОПУЛЯЦИЯ КАРТЫ (RINGS, SPOKES): точка `at` (x, y, рад в системе головы) входит в карту пятном шириной
    клетки карты у этой точки — не шире фовеи вблизи взгляда и шириной своего кольца дальше. Пятно цели на карте бугорков
    одного размера в самой карте (лог-полярной), а не в градусах поля: далёкая цель зовёт столько же нейронов, сколько близкая
    (⊗ до 09-28 — пятно в градусах: путь шириной фовеи на 40° от взгляда попадал в одну клетку периферии и почти не голосовал;
    вещь — шириной 0.3 острого кадра, 34° × 19° в долях 16:9)."""
    from adapters.eye import cell_dirs, default_eye
    ecc = np.asarray(sight.ecc, dtype=float)
    edge = np.asarray(sight.edge, dtype=float)
    cx, cy = cell_dirs(ecc, np.asarray(sight.alpha, dtype=float), sight.gaze)
    far = float(np.hypot(float(at[0]) - float(sight.gaze[0]), float(at[1]) - float(sight.gaze[1])))
    r = int(np.clip(np.searchsorted(edge, far, side="right") - 1, 0, ecc.size - 1))
    sig = max(float(default_eye().thf), float(edge[r + 1] - edge[r]))
    return np.exp(-((cx - float(at[0])) ** 2 + (cy - float(at[1])) ** 2) / (2.0 * sig * sig))


def bias_field(prio: np.ndarray, pulls, sight) -> np.ndarray:
    """Тяги ожидания на ландшафте: `pulls` = [(x, y рад в системе головы, сила), …]. Каждая цель — пятно карты (`spot`); тяги
    складываются, ландшафт умножается на единицу ⊕ их сумму, так что громкая неожиданность берёт своё."""
    pulls = [(float(p[0]), float(p[1]), max(0.0, float(p[2]))) for p in pulls]
    if not any(p[2] > 0.0 for p in pulls):
        return prio
    pull = sum(s * spot(sight, (bx, by)) for bx, by, s in pulls)
    return prio * (1.0 + pull)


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
