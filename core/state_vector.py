"""State vector S — chem axes + aux + body phases."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


CHEM_AXES = ("gain", "hyst", "aperture", "plasticity", "damping")  # DA, 5HT, NE, ACh, GABA
AUX_AXES = ("valence", "agency", "burnout")
BODY_PHASES = ("breath", "hr", "typing")

#: Химия живёт внутри [0.05, 1.45] — ни одна ось не пришпилена к нулю (субстрат жив в каждой; тот же
#: коридор, в который `denoising_step` зажимает шаг диффузии).
CHEM_LO, CHEM_HI = 0.05, 1.45


def nudge(chem: np.ndarray, axis: int, delta: float) -> float:
    """ТОЛЧОК ОДНОЙ ОСИ ХИМИИ на месте — прибавка и зажим в коридор живого. Один закон для всякого, кто
    толкает химию событием (аппрайзал входа, просодия голоса, чужой голос, ошибка ответа, голубое пятно);
    прежде каждый писал свой `clip(chem[i] + d, 0.05, 1.45)` (восемь копий, 09-16). → новое значение."""
    v = float(min(CHEM_HI, max(CHEM_LO, float(chem[axis]) + float(delta))))
    chem[axis] = v
    return v


@dataclass
class StateVector:
    """S = chem (5) + aux (3) + body phases (3, в радианах).

    `n_units()` is the flat width chem | aux | cos(body) | sin(body) — 14 — the size of the
    `bias_force` vector `denoising_step` reads its chem + aux slots from.
    """

    chem: np.ndarray = field(default_factory=lambda: np.full(5, 0.5))
    aux: np.ndarray = field(default_factory=lambda: np.zeros(3))
    body: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @classmethod
    def n_units(cls) -> int:
        return len(CHEM_AXES) + len(AUX_AXES) + 2 * len(BODY_PHASES)
