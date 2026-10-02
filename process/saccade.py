"""Куда смотреть: ландшафт саккадного поля, память актов взгляда и взгляд как процесс.

ДВЕ ВОЛНЫ (Игорь 10-01): поле само несёт текущую волну своим ходом, и ожидание по умолчанию — продолжение; глаз блуждает
по тому, что фовея досмотрит (`saccade_field`: энергия ⊕ память места), и идёт туда, где продолжение порвалось (разрыв —
остаток поля из ряда вон этого шага); осмотренное не манит (`Marks` — метки осмотра едут с миром чтениями поля). Взгляд —
процесс, не выбор (`gaze_process`): мысль ведёт его, саккады рождаются накоплением до порога, и он стоит на том, на что сел;
саккада садится туда, куда зовёт популяция, и протяжённость найденного меряется там же (`found_extent`).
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


def saccade_field(sight, field: "object | None" = None, marks: "Marks | None" = None, spare=None, mem=None) -> tuple:
    """Два ландшафта (RINGS, SPOKES) в клетках сетчатки этого взгляда, без осмотренного (`marks`; `spare` — направление идущей
    фиксации, рад, система головы: её собственные метки её не тормозят) → (БЛУЖДАНИЕ, РАЗРЫВ).
    БЛУЖДАНИЕ — энергия формы (что фовея досмотрит: тонкого остатка грубая клетка знать не может), в мере её плотности у фовеи
    ⊕ остаток против
    ПАМЯТИ (`mem`, `Gaze.want_cells`: где раскладка расходится с ожидаемой, мир меняется в место), каждое долей своего среднего
    по видимым клеткам — доля, не размах. РАЗРЫВ — где продолжение порвалось: остаток стоячего поля (`InnerEye.residual`; шаг, на
    котором магно молчало, не судил ничего и не рвётся) сверх обычного остатка ЭТОГО шага (медиана ⊕ два робастных разброса
    видимых клеток), в мере его среднего — делительная нормировка: вспышка на неподвижном столе в десятки раз выше обычного, на
    ходу та же вспышка тонет в течении мира (слепота к изменению под общим мельканием — Rensink, O'Regan & Clark 1997). Разрыв —
    свой канал, не слагаемое блуждания: держимое им не держится, и тяги покоя, мерянные самым заметным в блуждании, с ним не
    растут."""
    z = np.asarray(sight.z)
    seen = np.asarray(sight.seen, dtype=bool)
    zz = np.abs(z).sum(axis=2)
    # СТАТИЧЕСКАЯ ФОРМА ЗОВЁТ ЛИШЬ У ФОВЕИ: энергия клетки в мере плотности формы на её эксцентриситете — тем же законом, что
    #   чистота цвета (E₂/(E₂ + e), Lennie, Haake & Williams 1991); периферия зовёт ПЕРЕМЕНОЙ — памятью места и разрывом
    from adapters.eye import default_eye
    thf = float(default_eye().thf)
    near = thf / (thf + np.asarray(sight.ecc, dtype=float))[:, None]
    form = zz * near
    # каждое — долей своего среднего по видимым клеткам: форма — взвешенной энергии, остаток памяти — энергии, в которой его мерили
    e = float(form[seen].mean()) if seen.any() else 0.0
    er = float(zz[seen].mean()) if seen.any() else 0.0
    if e <= 1e-12:
        return np.zeros_like(zz), np.zeros_like(zz)
    sal = np.where(seen, form / e, 0.0)                             # чего глаз не видит — не манит
    if mem is not None:
        sal = sal + np.where(seen, mem / er, 0.0)
    free = 1.0 - (marks.covered(sight, spare) if marks is not None else 0.0)
    if field is None or not field.n:
        return sal * free, np.zeros_like(sal)
    r = np.where(seen, field.residual(), 0.0)
    v = r[seen]
    med = float(np.median(v))
    bar = med + 2.0 * 1.4826 * float(np.median(np.abs(v - med)))
    m = float(v.mean())
    return sal * free, (np.clip(r - bar, 0.0, None) / m * free if m > 1e-12 else np.zeros_like(r))


def found_extent(prio: np.ndarray, at, ecc, alpha, edge, sig: float) -> float:
    """Протяжённость найденного — среднеквадратичный радиус ландшафта вокруг `at` (рад, в системе того взгляда, чей
    ландшафт) в гауссовом окне `sig` (масштаб клетки под целью); вес — якобиан сетки. Ноль — нечего мерить. На равномерной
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
    одного размера в самой карте (лог-полярной), а не в градусах поля: далёкая цель зовёт столько же нейронов, сколько близкая."""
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


def gaze_process(drive: np.ndarray, rest, state: dict, region, dirs, *, dt: float, moment: float,
                 taken, broke) -> "tuple | None":
    """ВЗГЛЯД — ПРОЦЕСС, а не выбор (Игорь 09-25: «это процесс, его грани; никаких аргмаксов»). Одно поле накопления над
    клетками прямого взгляда, три грани: (1) ВЕДЁТ МЫСЛЬ — держимая мыслью вещь и путь тела входят в побуждение сверху
    (`bias_field`, `Stream._select_gaze`); (2) САККАДЫ САМИ — каждое место копит за миг `moment`, насколько его побуждение
    выше того, что держит фиксация (накопление до порога — нейроны накопления верхних бугорков: Carpenter & Williams 1995,
    LATER; Trappenberg и др. 2001), и копит в меру того, сколько вида фиксации поле уже взяло (`taken`: после саккады
    1 − Π(1 − μ держимого) по шагам — вид впитывается законом поля; Игорь 09-29: «время на одном месте завязано на физику,
    за сколько поле обновляется»; мерено 09-29 на кольце: необъяснённое фовеи оседает ~0.3 с, взгляд уходил через 0.1 с):
    глаз не хочет в другое место, пока не взял этот вид; и место, накопившее обычное побуждение поля (среднее по видимым
    клеткам), зажигает
    саккаду — взгляд уходит в популяционный вектор накопленного сверх порога (Lee, Rohrer & Sparks 1988: саккада — среднее
    популяции, не победитель). Клетка карты — её нейрон: популяция считается клетками, и центр, как у сетчатки и бугорков,
    увеличен;
    (3) ВЗГЛЯД СТОИТ на том, на что сел: держимое (фовея ⊕ протяжённость найденного)
    держит своё побуждение, бодрость его спадает от единицы к половине за время торможения возврата (`IOR_TAU_S`), — в мире,
    который объяснён, идущий и думающий смотрит, куда смотрел, и накоплению не из чего расти. ПОКОЙ ВЗГЛЯДА — путь тела
    (`rest`): его тяга входит в то, что предлагает место, но держимое её не устаёт — отдыхать не значит всматриваться; взгляд,
    ушедший к вещи, устаёт и возвращается к пути.
    `drive` — побуждение (RINGS, SPOKES); `rest` — тяга покоя (та же форма; нули — покоя нет); `region` — клетки держимого или
    None (фиксации нет); `dirs` — (x, y) клеток, рад.
    `taken` — как быстро поле обновилось у каждого места (0…1, та же форма): у держимого — доля вида фиксации, которую поле уже
    впитало, у места, где мир только что порвал продолжение, — его необъяснённое этого шага; `broke` — разрыв (`saccade_field`):
    копится рядом с побуждением, но держимое им не держится — что дрожит под взглядом, взгляд не держит.
    `state` мутируется: `build` — накопленное, `held_s` — сколько секунд мира держится фиксация.
    → направление саккады (x, y), рад, или None — взгляд держит.
    """
    from core.suppression_posterior import HALF_SATURATED
    r = np.clip(np.asarray(rest, dtype=float), 0.0, None)
    d = np.clip(np.asarray(drive, dtype=float), 0.0, None)
    b = np.clip(np.asarray(broke, dtype=float), 0.0, None)
    a = (d > 0.0).astype(float)                                   # видящие клетки — нейроны карты
    if not a.sum() > 0.0:
        state["build"] = None
        return None
    ordinary = float(((d + b) * a).sum() / a.sum())              # обычное побуждение поля
    ax, ay = np.asarray(dirs[0], dtype=float), np.asarray(dirs[1], dtype=float)
    if region is None:
        # держать нечего: взгляд садится в популяционный вектор того, что места предлагают сверх обычного
        w = np.clip(d + b + r - ordinary, 0.0, None) * a
        state["build"], state["held_s"] = None, 0.0
        return (float((w * ax).sum() / w.sum()), float((w * ay).sum() / w.sum())) if w.sum() > 0.0 else None
    held = np.asarray(region, dtype=bool)
    awake = HALF_SATURATED + (1.0 - HALF_SATURATED) * float(np.exp(-float(state["held_s"]) / IOR_TAU_S))
    ha = a[held].sum()
    hold = (awake * float((d[held] * a[held]).sum() / ha) + float((r[held] * a[held]).sum() / ha)
            if ha > 0.0 else 0.0)                                                   # что держит фиксация
    excess = np.where(held, 0.0, np.clip(d + b + r - hold, 0.0, None))
    build = state["build"] if state["build"] is not None and state["build"].shape == d.shape else np.zeros_like(d)
    build = build + (excess - build) * min(1.0, float(dt) / float(moment)) * np.asarray(taken, dtype=float)
    over = np.clip(build - ordinary, 0.0, None) * a
    if not over.sum() > 0.0:
        state["build"], state["held_s"] = build, float(state["held_s"]) + float(dt)
        return None
    state["build"], state["held_s"] = None, 0.0                  # вспышка тратит накопленное; новая фиксация свежа
    return float((over * ax).sum() / over.sum()), float((over * ay).sum() / over.sum())
