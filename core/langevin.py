"""Langevin SDE step (Euler-Maruyama).

dS/dt = -∇U(S | context) + σ · dW

Inhibitory paradigm — observations reshape U через couplings/bias updates,
не push S directly. State settles в landscape via gradient descent + noise.

**Body phases on unit-circle:** body cos/sin units (indices [n_chem+n_aux:])
not updated by Langevin — they are phase oscillators living на unit circle,
evolved separately via `evolve_body_phases` (Kuramoto). Anchor term -α·u
would otherwise pull cos/sin к 0 (amplitude decay), destroying phase signal.
Hopfield drive `-w·u` still includes body indices в computing gradient for
chem/aux (cross-substrate coupling preserved), но body slots themselves
are frozen в Langevin step.
"""

from __future__ import annotations

import numpy as np

from .couplings import CouplingMatrix
from .energy import gradient
from .state_vector import AUX_AXES, CHEM_AXES, StateVector


# Indices [0, _N_AMP) = chem + aux (amplitude units, subject to Langevin).
# Indices [_N_AMP, n_units) = body cos/sin (phase units, evolved via Kuramoto).
_N_AMP = len(CHEM_AXES) + len(AUX_AXES)


_N_CHEM = len(CHEM_AXES)  # 5
_N_AUX = len(AUX_AXES)    # 3


def langevin_step(
    state: StateVector,
    couplings: CouplingMatrix,
    bias: np.ndarray | None = None,
    anchor: float = 1.0,
    dt: float = 0.01,
    sigma: float = 0.1,
    rng: np.random.Generator | None = None,
) -> StateVector:
    """One Euler-Maruyama step: S(t+dt) = S(t) - ∇U·dt + σ·√dt·N(0,I).

    Body phase units excluded — see module docstring. Amplitudes (chem/aux)
    clamped к bounded ranges after step к prevent positive-feedback runaway
    (Hebbian w·u can exceed anchor when coupling strength + state magnitude
    accumulate over continuous ticking). NaN-guard resets blew-up state
    к neutral defaults.
    """
    if rng is None:
        rng = np.random.default_rng()
    grad = gradient(state, couplings, bias=bias, anchor=anchor)
    noise = sigma * np.sqrt(dt) * rng.standard_normal(grad.shape)
    # Freeze body cos/sin units — phases evolve via Kuramoto (evolve_body_phases),
    # не amplitude Langevin.
    grad[_N_AMP:] = 0.0
    noise[_N_AMP:] = 0.0
    new_units = state.units - grad * dt + noise

    # NaN/Inf guard — reset substrate к neutral if blew up
    if not np.all(np.isfinite(new_units)):
        new_units = np.concatenate([
            np.full(_N_CHEM, 0.5),
            np.zeros(_N_AUX),
            np.cos(state.body), np.sin(state.body),  # preserve body phases
        ])

    # Clamp amplitudes (chem and aux к bounded biological ranges).
    # Body cos/sin slots are pure trig functions of state.body radians,
    # already bounded к [-1, 1] by from_units / reconstruction.
    np.clip(new_units[:_N_CHEM], 0.0, 1.5, out=new_units[:_N_CHEM])
    np.clip(
        new_units[_N_CHEM:_N_CHEM + _N_AUX], -1.0, 1.5,
        out=new_units[_N_CHEM:_N_CHEM + _N_AUX],
    )
    return StateVector.from_units(new_units)
