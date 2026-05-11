"""Energy landscape U(S | context) — Hopfield/Ising form."""

from __future__ import annotations

import numpy as np

from .couplings import CouplingMatrix
from .state_vector import StateVector


def energy(state: StateVector, couplings: CouplingMatrix) -> float:
    """E(S) = -½ · units · w · units."""
    u = state.units
    return float(-0.5 * u @ couplings.w @ u)


def gradient(state: StateVector, couplings: CouplingMatrix) -> np.ndarray:
    """∇U(S) = -w · units (для Langevin step)."""
    return -couplings.w @ state.units
