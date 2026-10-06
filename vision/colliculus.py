"""Куда смотреть: ландшафт саккадного поля, метки осмотра, взгляд как процесс. Две волны: глаз блуждает по тому, что фовея
досмотрит, и идёт туда, где продолжение порвалось; осмотренное не манит."""
from __future__ import annotations

import numpy as np

from house.laws import out_of_ordinary


#: таяние торможения возврата, с мира — названо биологией: IOR сходит за ~3 с (Posner & Cohen 1984; Klein 2000;
#: Samuel & Kat 2003)
IOR_TAU_S = 1.0


class Marks:
    """Метки осмотра — торможение возврата: направление акта в системе головы шириной фовеи; едет с миром, тает удивлением
    и временем."""

    def __init__(self):
        self.acts: list = []          # [x, y, след]

    def inspect(self, gaze) -> None:
        """Фиксация метит своё направление осмотренным."""
        self.acts.append([float(gaze[0]), float(gaze[1]), 1.0])

    def carry(self, shift_at, unexplained_at, dt: float) -> None:
        """Метки едут местным ходом, тают необъяснённым и временем (`dt`, с)."""
        if not self.acts:
            return
        a = np.asarray(self.acts, dtype=float)
        a[:, :2] += shift_at(a[:, :2])
        a[:, 2] *= (1.0 - unexplained_at(a[:, :2])) * float(np.exp(-max(0.0, float(dt)) / IOR_TAU_S))
        for m, row in zip(self.acts, a.tolist()):            # едет и тает на месте
            m[:] = row
        self.acts = [m for m in self.acts if m[2] > 1e-2]     # учёт, не физика: истаявшее не хранится

    def covered(self, sight, spare=None) -> np.ndarray:
        """(RINGS, SPOKES) — доля клетки, накрытая фовеями актов, ≤ 1; метки в фовее идущей фиксации (`spare`, рад) не в
        счёт: тормозится возврат, не взгляд, который ещё стоит."""
        from vision.eye import cell_dirs, default_eye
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
    """→ (блуждание, разрыв), (RINGS, SPOKES), без осмотренного. Блуждание — энергия формы у фовеи ⊕ остаток против памяти
    места (`mem`), долями средних по видимым клеткам. Разрыв — остаток поля сверх обычного этого шага (медиана ⊕ два
    робастных разброса), долей среднего — делительная нормировка: на ходу вспышка тонет в течении мира (Rensink, O'Regan &
    Clark 1997); свой канал: держимое им не держится, тяги покоя с ним не растут."""
    z = np.asarray(sight.z)
    seen = np.asarray(sight.seen, dtype=bool)
    zz = np.abs(z).sum(axis=2)
    # форма зовёт лишь у фовеи: E₂/(E₂ + e), как чистота цвета (Lennie, Haake & Williams 1991); периферия — переменой
    from vision.eye import default_eye
    thf = float(default_eye().thf)
    near = thf / (thf + np.asarray(sight.ecc, dtype=float))[:, None]
    form = zz * near
    # форма — долей своего среднего, остаток памяти — долей энергии, в которой его мерили
    e = float(form[seen].mean()) if seen.any() else 0.0
    er = float(zz[seen].mean()) if seen.any() else 0.0
    if e <= 1e-12:
        return np.zeros_like(zz), np.zeros_like(zz)
    sal = np.where(seen, form / e, 0.0)                             # невидимое не манит
    if mem is not None:
        sal = sal + np.where(seen, mem / er, 0.0)
    free = 1.0 - (marks.covered(sight, spare) if marks is not None else 0.0)
    if field is None or not field.n:
        return sal * free, np.zeros_like(sal)
    r = np.where(seen, field.residual(), 0.0)
    v = r[seen]
    bar = out_of_ordinary(v)
    m = float(v.mean())
    return sal * free, (np.clip(r - bar, 0.0, None) / m * free if m > 1e-12 else np.zeros_like(r))


def found_extent(prio: np.ndarray, at, ecc, alpha, edge, sig: float) -> float:
    """Протяжённость найденного, рад — ср.-кв. радиус ландшафта вокруг `at` (рад, в системе его взгляда) в гауссовом окне
    `sig`, вес — якобиан сетки; 0 — нечего мерить; на шуме → √2·sig — мера окна, не вещи."""
    from vision.eye import cell_dirs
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
    """(RINGS, SPOKES) — пятно цели `at` (рад, система головы) на лог-полярной карте шириной её клетки, не уже фовеи:
    далёкая цель зовёт столько же нейронов, сколько близкая."""
    from vision.eye import cell_dirs, default_eye
    ecc = np.asarray(sight.ecc, dtype=float)
    edge = np.asarray(sight.edge, dtype=float)
    cx, cy = cell_dirs(ecc, np.asarray(sight.alpha, dtype=float), sight.gaze)
    far = float(np.hypot(float(at[0]) - float(sight.gaze[0]), float(at[1]) - float(sight.gaze[1])))
    r = int(np.clip(np.searchsorted(edge, far, side="right") - 1, 0, ecc.size - 1))
    sig = max(float(default_eye().thf), float(edge[r + 1] - edge[r]))
    return np.exp(-((cx - float(at[0])) ** 2 + (cy - float(at[1])) ** 2) / (2.0 * sig * sig))


def bias_field(prio: np.ndarray, pulls, sight) -> np.ndarray:
    """Тяги `pulls` = [(x, y рад, сила), …] пятнами (`spot`): ландшафт × (1 ⊕ сумма)."""
    pulls = [(float(p[0]), float(p[1]), max(0.0, float(p[2]))) for p in pulls]
    if not any(p[2] > 0.0 for p in pulls):
        return prio
    pull = sum(s * spot(sight, (bx, by)) for bx, by, s in pulls)
    return prio * (1.0 + pull)


def gaze_process(drive: np.ndarray, rest, state: dict, region, dirs, *, dt: float, moment: float,
                 taken, broke) -> "tuple | None":
    """Взгляд — процесс, не выбор (никаких аргмаксов): место копит за миг `moment` превышение побуждения (`drive`, (RINGS,
    SPOKES)) над держимым в меру `taken` (0…1 — сколько вида поле впитало; накопление до порога: Carpenter & Williams 1995;
    Trappenberg и др. 2001); накопленное сверх обычного побуждения поля зажигает саккаду в популяционный вектор — среднее
    популяции, не победитель (Lee, Rohrer & Sparks 1988). Держимое (`region`; None — фиксации нет) держит, бодрость 1 → ½ с τ
    `IOR_TAU_S`; покой (`rest`) не устаёт; разрыв (`broke`) копится, но не держит. `dirs` — (x, y) клеток, рад. `state`
    мутируется: `build` — накопленное, `held_s` — с мира фиксации. → (x, y) рад или None — взгляд держит."""
    from house.laws import HALF_SATURATED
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
        # держать нечего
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
    state["build"], state["held_s"] = None, 0.0                  # вспышка тратит накопленное
    return float((over * ax).sum() / over.sum()), float((over * ay).sum() / over.sum())
