"""Phase dynamics — Kuramoto coupling на phase oscillators.

dθ_i/dt = ω_i + Σ_j K_ij · sin(θ_j - θ_i) + σ · dW

Phase oscillators living в state_vector.body[]. Updated separately от Langevin
step on amplitudes (chem, aux) — phases не Hopfield-style (unit circle, не
amplitude in [0,1]).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .state_vector import BODY_PHASES, StateVector


# Kuramoto convention: ω_i ~ N(0, 1) / √(2π) — dimensionless «inverse coupling diameter».
DEFAULT_INTRINSIC_SCALE = 1.0 / math.sqrt(2.0 * math.pi)

# ⊗ 09-16: the «divergence-stuck» detectors (`is_divergence_stuck` / `is_divergence_approaching` over a coherence
#   history, floor 0.25, windows 20/10/8) and the `converge_K` escape they fired are gone: since 09-15 that history
#   was the THOUGHT's collectedness, and tightening the body's ring by it was a wire into another organ. The ring
#   keeps its own physics — Kuramoto coupling ⊕ the locus coeruleus forcing ⊕ the ACh gate ⊕ Hebbian K.


class PhaseDynamics:
    """Kuramoto-style coupling на body phases.

    K_ij — symmetric coupling matrix. ω_i — heterogeneous intrinsic velocities.
    """

    def __init__(
        self,
        n_phases: int | None = None,
        seed: int = 42,
        intrinsic_scale: float = DEFAULT_INTRINSIC_SCALE,
        coupling_scale: float = 0.1,
    ):
        n = n_phases if n_phases is not None else len(BODY_PHASES)
        rng = np.random.default_rng(seed)
        self.omega = rng.standard_normal(n) * intrinsic_scale
        K = rng.standard_normal((n, n)) * coupling_scale
        K = (K + K.T) / 2
        np.fill_diagonal(K, 0.0)
        self.K = K

    def step(
        self,
        phases: np.ndarray,
        dt: float = 0.01,
        sigma: float = 0.0,
        rng: np.random.Generator | None = None,
        forcing: "np.ndarray | None" = None,
        k_factor: float = 1.0,
    ) -> np.ndarray:
        """One Kuramoto step. Returns new phases ∈ [0, 2π).

        `forcing` — optional per-phase additive drive (e.g. LocusCoeruleus
        hub forcing). When provided, added to drive alongside ω + Kuramoto
        coupling. None → no external pacemaker term.

        `k_factor` — scalar multiplier on the coupling matrix K. Allows
        ACh-driven modulation of recurrent body coupling (Hasselmo
        encoding↔retrieval gate): high ACh → reduced K → body decouples →
        bottom-up sensory dominates. Default 1.0 — no modulation.
        """
        if rng is None:
            rng = np.random.default_rng()
        diff = phases[None, :] - phases[:, None]
        sin_diff = np.sin(diff)
        coupling_term = (k_factor * self.K * sin_diff).sum(axis=1)
        drive = self.omega + coupling_term
        if forcing is not None:
            drive = drive + np.asarray(forcing, dtype=float)
        new_phases = phases + drive * dt
        if sigma > 0:
            new_phases = new_phases + sigma * np.sqrt(dt) * rng.standard_normal(phases.shape)
        return new_phases % (2 * np.pi)

    def hebbian_update(
        self,
        phases: np.ndarray,
        lr: float = 0.01,
    ) -> None:
        """Hebbian plasticity на phase coupling matrix K.

        target_ij = cos(phase_j - phase_i) — symmetric phase coherence
        (cos is even). Δ_ij = lr · (target_ij - K_ij). K drifts toward
        observed pattern: aligned pairs → positive coupling reinforced,
        anti-aligned pairs → negative coupling. Symmetric K — a current-time
        Hebbian variant (the belief field carries the directed, cross-time edge).

        Caller responsible for homeostatic clipping (np.clip к [-1, 1], zero
        diagonal) — the runtime tick and the night replay both do.
        """
        if lr <= 0:
            return
        target = np.cos(phases[None, :] - phases[:, None])
        self.K += lr * (target - self.K)
        np.fill_diagonal(self.K, 0.0)

    def to_dict(self) -> dict:
        return {
            "omega": self.omega.tolist(),
            "K": self.K.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PhaseDynamics":
        instance = cls.__new__(cls)
        instance.omega = np.asarray(d["omega"], dtype=float)
        instance.K = np.asarray(d["K"], dtype=float)
        return instance


def kuramoto_order_parameter(phases: np.ndarray) -> float:
    """R = |⟨e^iφ⟩| ∈ [0, 1]. 1 = perfect sync, 0 = uniform scatter."""
    return float(np.abs(np.exp(1j * phases).mean()))


def distinctness(phases: np.ndarray) -> float:
    """Mean off-diagonal sin²(phase_j - phase_i) — the relations metric.

    0 = phases identical (collapsed).
    ~0.5 = uniform random scatter.
    High = rich pattern of relations.

    Complementary к coherence (R): high R + high distinctness = rich
    locked pattern. Low R + low distinctness = collapsed identity.
    """
    if len(phases) < 2:
        return 0.0
    n = len(phases)
    diff = phases[None, :] - phases[:, None]
    sin_diff = np.sin(diff)
    mask = ~np.eye(n, dtype=bool)
    return float((sin_diff[mask] ** 2).mean())


def evolve_body_phases(
    state: StateVector,
    phase_dyn: PhaseDynamics,
    dt: float = 0.01,
    sigma: float = 0.0,
    rng: np.random.Generator | None = None,
    locus_coeruleus: "Any | None" = None,
) -> StateVector:
    """Evolve body phases of state via PhaseDynamics. Chem/aux untouched.

    `locus_coeruleus` — optional LocusCoeruleus pacemaker. When provided:
    advances its hub phases by dt + injects forcing into the Kuramoto step
    proportional к NE excess (state.chem[2] − baseline). Silent when NE at
    baseline — no overhead.

    **ACh modulates recurrent body coupling** (Hasselmo encoding↔retrieval
    gate): `k_factor = clamp(0.5, 1.5)(1.5 − chem[3])`. High ACh → reduced
    K → body decouples → bottom-up sensory dominates (encoding mode). Low
    ACh → tightened K → coherent pattern locks (retrieval / pattern
    completion). Baseline ACh=0.5 → k_factor=1.0 (no modulation).
    """
    forcing = None
    if locus_coeruleus is not None:
        locus_coeruleus.step_phases(dt)
        forcing = locus_coeruleus.forcing(state.body, state.chem)
    ach = float(state.chem[3])
    k_factor = max(0.5, min(1.5, 1.5 - ach))
    new_body = phase_dyn.step(
        state.body, dt=dt, sigma=sigma, rng=rng, forcing=forcing,
        k_factor=k_factor,
    )
    return StateVector(chem=state.chem.copy(), aux=state.aux.copy(), body=new_body)
