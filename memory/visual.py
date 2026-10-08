"""Объектные файлы в системе головы (едут с миром, живут его объяснённостью) — указатели внимания: куда смотрит глаз и
сколько. Что это за вещь, решает среда мысли — волной вида (`BeliefCore.see`); альбома видов нет. Отвергнутые формы —
`planning/rejected.md`.
"""
from __future__ import annotations


import numpy as np

from house.laws import NIGHT_FACTOR, NIGHT_FLOOR
from house.laws import HALF_SATURATED


class ObjectFiles:
    """Объектные файлы (Kahneman & Treisman; указатели Пылышина): `where` (m × 2, рад, система головы; везёт ход мира),
    `trace` (след внимания, тает за τ), `extent`, `lived`. Видов не хранят: «тот же взгляд» — непрерывность файла, «та же вещь» — среда; индекс устойчив."""

    __slots__ = ("band", "where", "trace", "lived", "extent")

    def __init__(self, band: float):
        self.band = float(band)                                   # фовея глаза, рад
        self.where = np.zeros((0, 2), dtype=float)
        self.trace = np.zeros(0, dtype=float)
        self.lived = np.zeros(0, dtype=float)
        self.extent = np.zeros(0, dtype=float)

    @property
    def n_wells(self) -> int:
        return int((self.lived > 0.0).sum())

    def alive(self) -> np.ndarray:
        return np.flatnonzero(self.lived > 0.0)

    def open(self, at=None, extent: float = 0.0) -> int:
        """Новый файл под взглядом → индекс."""
        w = int(self.where.shape[0])
        self.where = np.vstack([self.where, np.full((1, 2), np.nan)])
        self.trace = np.append(self.trace, 0.0)
        self.lived = np.append(self.lived, 0.0)
        self.extent = np.append(self.extent, 0.0)
        self.attend(w, at, extent)
        return w

    def attend(self, w: int, at=None, extent: float = 0.0) -> None:
        """Файл `w` под взглядом: направление, полный след, протяжённость, прожитое."""
        if at is not None and np.all(np.isfinite(np.asarray(at, dtype=float)[:2])):
            self.where[w] = (float(at[0]), float(at[1]))
            self.trace[w] = 1.0
            self.extent[w] = max(float(self.extent[w]), float(extent or 0.0))
        self.lived[w] += 1.0

    def step(self, shift_of, dt: float, attended: "int | None" = None) -> None:
        """Файлы едут с миром (`shift_of` — ход мира за кадр, как у стоячего поля) — где вещь, держит стоячее поле, не
        кадр; след тает за τ среды (`dt`, с мира), взгляд освежает его до полного (`attended`): вернувшийся за секунду взгляд —
        та же встреча (⊗ жизнь объяснённостью «сейчас», 1 − μ, до 10-08: в едущей машине мир на месте вещи не объяснён —
        файл умирал за кадр, 517 встреч за круг, одна фиксация на встречу)."""
        if self.where.shape[0] == 0:
            return
        from memory.field import TAU_S
        fin = np.isfinite(self.where).all(axis=1) & (self.trace > 0.0)
        if fin.any():
            self.where[fin] += np.asarray(shift_of(self.where[fin]), dtype=float).reshape(-1, 2)
        self.trace *= float(np.exp(-float(dt) / TAU_S))
        if attended is not None and 0 <= int(attended) < self.trace.size and self.trace[int(attended)] > 0.0:
            self.trace[int(attended)] = 1.0

    def at_well(self, at) -> "int | None":
        """Самый живой файл над `at` в своей протяжённости (≥ фовеи), след > ½; иначе None."""
        if self.where.shape[0] == 0 or at is None:
            return None
        d = np.hypot(self.where[:, 0] - float(at[0]), self.where[:, 1] - float(at[1]))
        ok = (d <= np.maximum(self.band, self.extent)) & (self.trace > HALF_SATURATED) & (self.lived > 0.0)
        if not ok.any():
            return None
        return int(np.flatnonzero(ok)[np.argmax(self.trace[ok])])

    def night(self, factor: float = NIGHT_FACTOR, floor: float = NIGHT_FLOOR) -> list:
        """Прожитое ослабевает (`downscaled`); файл ниже пола уходит. → ушедшие."""
        if self.lived.size == 0:
            return []
        from house.laws import downscaled
        self.lived = downscaled(self.lived, factor, floor)
        gone = [int(w) for w in np.flatnonzero((self.lived > 0.0) & (self.lived < float(floor)))]
        self.lived[gone] = 0.0
        self.trace[gone] = 0.0
        return gone

    def mass(self) -> float:
        return float(self.lived.sum()) if self.lived.size else 0.0

    def to_dict(self) -> dict:
        """Без направлений и следов: направление — в системе головы позы, которой после сна нет (рабочая память, Kahneman,
        Treisman & Gibbs 1992)."""
        return {"band": self.band, "lived": self.lived.tolist(), "extent": self.extent.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "ObjectFiles":
        t = cls(float(d["band"]))
        t.lived = np.asarray(d["lived"], dtype=float)
        t.extent = np.asarray(d["extent"], dtype=float)
        t.where = np.full((t.lived.size, 2), np.nan)
        t.trace = np.zeros(t.lived.size)
        return t
