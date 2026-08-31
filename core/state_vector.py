"""State vector S — Hopfield-like units (chem axes + aux + body phases)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


CHEM_AXES = ("gain", "hyst", "aperture", "plasticity", "damping")  # DA, 5HT, NE, ACh, GABA
AUX_AXES = ("valence", "agency", "burnout")
BODY_PHASES = ("breath", "hr", "typing")


@dataclass
class StateVector:
    """S = chem (5) + aux (3) + body phases (3, в радианах).

    Body phases differentiable form (cos/sin pair) для Langevin gradient.
    Flat layout: chem | aux | cos(body) | sin(body) — total 14 units.
    """

    chem: np.ndarray = field(default_factory=lambda: np.full(5, 0.5))
    aux: np.ndarray = field(default_factory=lambda: np.zeros(3))
    body: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @property
    def units(self) -> np.ndarray:
        body_real = np.cos(self.body)
        body_imag = np.sin(self.body)
        return np.concatenate([self.chem, self.aux, body_real, body_imag])

    @classmethod
    def n_units(cls) -> int:
        return len(CHEM_AXES) + len(AUX_AXES) + 2 * len(BODY_PHASES)

