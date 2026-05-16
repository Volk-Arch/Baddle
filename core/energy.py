"""Energy landscape U(S | context) — Hopfield/Ising form с bias + anchor.

E(S) = -½·u·w·u - b·u + ½·α·||u||²

Где:
- w_ij — learned couplings (Hebbian / STDP)
- b_i — bias field (от posteriors на axes)
- α — anchor strength (quadratic stabilizer; α=1 → equilibrium u ≈ (I-w)⁻¹·b)

**α=1 IS load-bearing — empirically validated 2026-05-15.** Roadmap had
flagged α=1 as «pragmatic, может быть лишним». Tested by dropping default
to α=0 (3 tests failed, state saturated к clamps as expected for an
unbounded-below energy) и к α=0.5 (2 tests failed, equilibria shifted
since calibration assumes α=1). Stability requires α > spectral radius
of w; biology_init couplings put that radius just below 1. The «pragmatic»
1.0 is the safe-side calibrated value — classify as (b), not (c). Don't
re-attempt deprecation without re-deriving the coupling spectrum first.

Inhibitory paradigm — bias reshapes U landscape; state settles в new attractor.
"""

from __future__ import annotations

import numpy as np

from .couplings import CouplingMatrix
from .state_vector import StateVector


def energy(
    state: StateVector,
    couplings: CouplingMatrix,
    bias: np.ndarray | None = None,
    anchor: float = 1.0,
) -> float:
    """E(S) = -½·u·w·u - b·u + ½·α·||u||²"""
    u = state.units
    e = -0.5 * u @ couplings.w @ u + 0.5 * anchor * float(u @ u)
    if bias is not None:
        e -= float(bias @ u)
    return float(e)


def gradient(
    state: StateVector,
    couplings: CouplingMatrix,
    bias: np.ndarray | None = None,
    anchor: float = 1.0,
) -> np.ndarray:
    """∇U(S) = -w·u + α·u - b"""
    u = state.units
    g = -couplings.w @ u + anchor * u
    if bias is not None:
        g -= bias
    return g
