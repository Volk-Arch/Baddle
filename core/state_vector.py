"""State vector S — chem axes ⊕ the felt valence."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


CHEM_AXES = ("gain", "hyst", "aperture", "plasticity")  # DA, 5HT, NE, ACh

#: коридор живой химии: ни одна ось не пришпилена к нулю; в него же `denoising_step` зажимает шаг диффузии
CHEM_LO, CHEM_HI = 0.05, 1.45


def nudge(chem: np.ndarray, axis: int, delta: float) -> float:
    """Толчок одной оси химии на месте: прибавка и зажим в коридор [CHEM_LO, CHEM_HI] → новое значение.
    Один закон для всех, кто толкает химию событием."""
    v = float(min(CHEM_HI, max(CHEM_LO, float(chem[axis]) + float(delta))))
    chem[axis] = v
    return v


@dataclass
class StateVector:
    """S = chem (4) ⊕ valence — быстрое чувство: диффузия тянет его к точке покоя, нагрузка тела — вниз."""

    chem: np.ndarray = field(default_factory=lambda: np.full(len(CHEM_AXES), 0.5))
    valence: float = 0.0
