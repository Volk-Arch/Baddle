"""Langevin SDE step (Euler-Maruyama).

dS/dt = -∇U(S | context) + σ · dW

Inhibitory paradigm — observations reshape U через couplings/bias updates,
не push S directly. State settles в landscape via gradient descent + noise.
"""

from __future__ import annotations

import numpy as np

from .couplings import CouplingMatrix
from .energy import gradient
from .state_vector import StateVector


def langevin_step(
    state: StateVector,
    couplings: CouplingMatrix,
    bias: np.ndarray | None = None,
    anchor: float = 1.0,
    dt: float = 0.01,
    sigma: float = 0.1,
    rng: np.random.Generator | None = None,
) -> StateVector:
    """One Euler-Maruyama step: S(t+dt) = S(t) - ∇U·dt + σ·√dt·N(0,I)."""
    if rng is None:
        rng = np.random.default_rng()
    grad = gradient(state, couplings, bias=bias, anchor=anchor)
    noise = sigma * np.sqrt(dt) * rng.standard_normal(grad.shape)
    new_units = state.units - grad * dt + noise
    return StateVector.from_units(new_units)
