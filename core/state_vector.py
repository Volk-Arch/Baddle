"""State vector S — chem axes + aux + body phases."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


CHEM_AXES = ("gain", "hyst", "aperture", "plasticity", "damping")  # DA, 5HT, NE, ACh, GABA
AUX_AXES = ("valence", "agency", "burnout")
BODY_PHASES = ("breath", "hr", "typing")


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
