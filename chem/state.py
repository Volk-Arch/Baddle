"""State vector S — chem axes ⊕ the felt valence."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


CHEM_AXES = ("gain", "hyst", "aperture", "plasticity")  # DA, 5HT, NE, ACh

#: коридор живой химии: ни одна ось не пришпилена к нулю; в него же `denoising_step` зажимает шаг диффузии
CHEM_LO, CHEM_HI = 0.05, 1.45


def nudge(chem: np.ndarray, axis: int, delta: float) -> float:
    """Толчок оси на месте, в коридоре → новое значение. Один закон всем, кто толкает химию событием."""
    v = float(min(CHEM_HI, max(CHEM_LO, float(chem[axis]) + float(delta))))
    chem[axis] = v
    return v


@dataclass
class StateVector:
    """S = chem (4) ⊕ valence — быстрое чувство: диффузия тянет его к точке покоя, нагрузка тела — вниз."""

    chem: np.ndarray = field(default_factory=lambda: np.full(len(CHEM_AXES), 0.5))
    valence: float = 0.0


def _near(x, target):
    """Fuzzy «около»: 1 at target, 0 at distance 0.5."""
    return np.maximum(0.0, 1.0 - 2.0 * np.abs(np.asarray(x) - float(target)))


def flow(chem) -> float:
    """Поток ≥ 0 — насколько мысль держит ум: DA и ACh высоко, NE и 5HT около 0.6 (произведение нечётких множителей).
    Окно и шаг мысли множатся на 0.85 + 0.15·поток (`Runtime._moment`): поток держит их дольше."""
    c = np.asarray(chem, dtype=float)
    return float(c[0] * c[3] * _near(c[2], 0.6) * _near(c[1], 0.6))
