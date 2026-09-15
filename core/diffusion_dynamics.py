"""Diffusion dynamics — the denoising step of chem ⊕ valence (`docs/fep-subtractive-derivation.ru.md`):

    du/dt = (baseline − u)·γ − ∇i_θ(u) + bias + σ·dW

The chem baseline follows the body's day (the circadian phase); the valence relaxes to a constant set-point and the
body's load pulls it down (`bias`). ∇i_θ — the suppression kernels (`SuppressionPosterior`, chem only) push chem off
learned regions. No coupling matrix and no gain knob: the kernels carry the structure and their weights saturate at 1.
"""

from __future__ import annotations

import math

import numpy as np

from .state_vector import CHEM_AXES, CHEM_HI, CHEM_LO, StateVector

VALENCE_BIAS: float = 0.1              # точка покоя чувства — лёгкий гедонический пол


def circadian_baseline(circadian_phase: float, amplitude: float = 0.15) -> np.ndarray:
    """Chem baseline over the day: each axis `0.5 + amplitude·cos(2π·(hour − peak)/24)`.
    `circadian_phase` ∈ [0, 2π): 0 = midnight, π = noon (`TimeWaves.phases()[0]`)."""
    hour = (float(circadian_phase) / (2 * math.pi)) * 24.0 % 24.0
    peaks = (9.0, 20.0, 13.0, 11.0)  # gain, hyst, aperture, plasticity
    return np.array([0.5 + amplitude * math.cos(2 * math.pi * (hour - peak) / 24.0) for peak in peaks], dtype=float)


def denoising_step(state: StateVector, posteriors: dict, gamma: float, dt: float, sigma: float,
                   rng: np.random.Generator, baseline_chem: np.ndarray, valence_bias: float = 0.0) -> StateVector:
    """One Euler–Maruyama step of chem ⊕ valence → a new `StateVector`.

    posteriors: `{axis: SuppressionPosterior}` of the chem axes (the valence has no bank); gamma: relax rate, 1/s;
    dt: step, s; sigma: noise std per √s; baseline_chem: the chem set-points; valence_bias: the body's load on the
    valence, per second."""
    # inhibition gradient — push away from posterior kernel centres (Langevin sampling of q ∝ exp(−i),
    #   fep-subtractive-derivation § 2.2, § 5.3); chem only
    grad = np.array([posteriors[axis].inhibition_gradient(state.chem[i]) for i, axis in enumerate(CHEM_AXES)],
                    dtype=float)
    noise = sigma * np.sqrt(dt) * rng.standard_normal(len(CHEM_AXES) + 1)
    chem = state.chem + ((baseline_chem - state.chem) * gamma - grad) * dt + noise[:-1]
    valence = (float(state.valence) + ((VALENCE_BIAS - float(state.valence)) * gamma + float(valence_bias)) * dt
               + float(noise[-1]))
    if not (np.all(np.isfinite(chem)) and math.isfinite(valence)):   # шаг разнесло — назад к точке покоя
        chem, valence = baseline_chem.copy(), VALENCE_BIAS
    np.clip(chem, CHEM_LO, CHEM_HI, out=chem)
    return StateVector(chem=chem, valence=min(1.45, max(-0.95, valence)))
