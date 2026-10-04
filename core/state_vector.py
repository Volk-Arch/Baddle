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


def _near(x, target):
    """Fuzzy «x около target»: a triangle ∈ [0, 1], 1 at target, 0 at distance 0.5. Scalar or ndarray."""
    return np.maximum(0.0, 1.0 - 2.0 * np.abs(np.asarray(x) - float(target)))


def flow(chem) -> float:
    """Поток ∈ [0, 1] — насколько мысль держит ум: DA и ACh высоко, NE и 5HT около 0.6 (произведение нечётких
    множителей). Им остывает окно и слабеет шаг мысли (`Runtime._moment`: 0.85 + 0.15·поток)."""
    c = np.asarray(chem, dtype=float)
    return float(c[0] * c[3] * _near(c[2], 0.6) * _near(c[1], 0.6))
