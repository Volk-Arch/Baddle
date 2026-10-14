"""Объектные файлы в системе головы — указатели внимания: куда смотрит глаз и сколько (Kahneman, Treisman & Gibbs 1992;
Pylyshyn 1989). Файл живёт СЛЕДОМ внимания: выше ½ — видим, едет с миром, его находят снова; на ½ и ниже его нет — не едет,
не находится, не оживает; держимое вниманием цело. Номера уникальны до сна — сон гасит указатели (долгая память вещи —
узел среды). Что это за вещь, решает среда мысли — волной вида (`BeliefCore.see`); альбома видов нет. Отвергнутые формы —
`planning/rejected.md`.
"""
from __future__ import annotations

import numpy as np

from house.laws import HALF_SATURATED


class ObjectFiles:
    """Объектные файлы: `where` (m × 2, рад, система головы; везёт ход мира), `trace` (след внимания, тает за τ среды),
    `extent` (протяжённость, рад). Видов не хранят: «тот же взгляд» — непрерывность файла, «та же вещь» — среда."""

    __slots__ = ("band", "where", "trace", "extent")

    def __init__(self, band: float):
        self.band = float(band)                                   # фовея глаза, рад
        self.where = np.zeros((0, 2), dtype=float)
        self.trace = np.zeros(0, dtype=float)
        self.extent = np.zeros(0, dtype=float)

    def alive(self) -> np.ndarray:
        """Файлы, что есть: след выше ½."""
        return np.flatnonzero(self.trace > HALF_SATURATED)

    def open(self, at) -> int:
        """Новый файл под взглядом `at` (x, y, протяжённость — рад) → номер."""
        w = int(self.trace.size)
        self.where = np.vstack([self.where, np.zeros((1, 2))])
        self.trace = np.append(self.trace, 0.0)
        self.extent = np.append(self.extent, 0.0)
        self.attend(w, at)
        return w

    def attend(self, w: int, at=None) -> None:
        """Файл `w` под вниманием — след полон; под взглядом `at` (x, y, протяжённость — рад) — где он и сколь широк."""
        self.trace[w] = 1.0
        if at is not None:
            self.where[w] = (float(at[0]), float(at[1]))
            self.extent[w] = max(float(self.extent[w]), float(at[2]))

    def step(self, shift_of, dt: float, attended: "int | None" = None) -> None:
        """Файлы, что есть, едут с миром (`shift_of` — ход мира за кадр, как у стоячего поля) — где вещь, держит стоячее поле,
        не кадр; след тает за τ среды (`dt`, с мира), держимое вниманием (`attended`) цело: вернувшийся за секунду взгляд —
        та же встреча (⊗ жизнь объяснённостью «сейчас», 1 − μ, до 10-08: в едущей машине мир на месте вещи не объяснён —
        файл умирал за кадр, 517 встреч за круг, одна фиксация на встречу)."""
        from memory.field import TAU_S
        live = self.trace > HALF_SATURATED
        if live.any():
            self.where[live] += np.asarray(shift_of(self.where[live]), dtype=float).reshape(-1, 2)
        self.trace *= float(np.exp(-float(dt) / TAU_S))
        if attended is not None:
            self.trace[int(attended)] = 1.0

    def at_well(self, at) -> "int | None":
        """Самый живой файл над `at` в своей протяжённости (≥ фовеи), след > ½; иначе None."""
        d = np.hypot(self.where[:, 0] - float(at[0]), self.where[:, 1] - float(at[1]))
        ok = (d <= np.maximum(self.band, self.extent)) & (self.trace > HALF_SATURATED)
        if not ok.any():
            return None
        return int(np.flatnonzero(ok)[np.argmax(self.trace[ok])])
