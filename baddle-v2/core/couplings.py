"""Coupling matrix w_ij — Hopfield/Ising weights (symmetric, zero diagonal)."""

from __future__ import annotations

import numpy as np


class CouplingMatrix:
    """Learned weights between units. Random small Gaussian cold start.

    Symmetric (w_ij = w_ji) с zero diagonal (no self-coupling) — classical Hopfield.
    Hebbian update: ΔW = lr · (units ⊗ units), также symmetrized.
    """

    def __init__(self, n_units: int, seed: int = 42, scale: float = 0.1):
        rng = np.random.default_rng(seed)
        w = rng.standard_normal((n_units, n_units)) * scale
        w = (w + w.T) / 2
        np.fill_diagonal(w, 0.0)
        self.w = w

    def hebbian_update(
        self,
        units: np.ndarray,
        lr: float = 0.01,
        baseline: np.ndarray | None = None,
    ) -> None:
        """Hebbian Δw = lr × (u - baseline) ⊗ (u - baseline).

        Mean-centered form prevents runaway when units stationary at baseline:
        outer(0, 0) = 0 → no update. Раньше outer(u, u) с u≈0.5 baseline
        давал positive Δw каждый tick → w растёт → equilibrium u amplifies
        → clamp 1.5 (saturation). С centering only deviations from baseline
        strengthen couplings, что и должен делать Hebbian conceptually.

        Default baseline=0 (compat с existing callers); pass baseline for
        amplitude units to prevent steady drift.
        """
        if baseline is not None:
            centered = units - baseline
        else:
            centered = units
        outer = np.outer(centered, centered)
        outer = (outer + outer.T) / 2
        np.fill_diagonal(outer, 0.0)
        self.w += lr * outer

    @classmethod
    def biology_init(
        cls,
        n_units: int | None = None,
        scale: float = 0.3,
        seed: int = 42,
    ) -> "CouplingMatrix":
        """Biology-informed coupling matrix.

        Encodes neurotransmitter interactions через w_ij:
        - DA-5HT mutual inhibition (gain↔hyst)
        - DA-NE co-activation (gain↔aperture, catecholamines)
        - GABA inhibits chem (damping → others)
        - DA-valence positive (motivation→affect)
        - Burnout-DA/5HT negative

        Off-pair entries: small random baseline (scale × 0.05).
        Body phase ↔ chem coupling: random small (learned later via Hebbian).

        Index map: 0=gain (DA), 1=hyst (5HT), 2=aperture (NE),
        3=plasticity (ACh), 4=damping (GABA), 5=valence, 6=agency, 7=burnout,
        8-10=body cos (breath/hr/typing), 11-13=body sin.

        Balance invariant `(DA·NE·ACh)/(5HT·GABA)≈1.0` emerges из Hopfield
        equilibrium с этими weights.
        """
        from .state_vector import StateVector
        if n_units is None:
            n_units = StateVector.n_units()
        instance = cls.__new__(cls)
        rng = np.random.default_rng(seed)
        w = rng.standard_normal((n_units, n_units)) * scale * 0.05
        w = (w + w.T) / 2
        np.fill_diagonal(w, 0.0)

        biology_pairs: list[tuple[int, int, float]] = [
            # Neurotransmitter interactions (symmetric — saved оба направления)
            (0, 1, -scale),          # DA-5HT mutual inhibition
            (0, 2, +scale),          # DA-NE catecholamine co-activation
            (2, 4, -scale * 0.5),    # NE-GABA antagonism (arousal vs calm)
            (3, 4, -scale * 0.3),    # ACh-GABA antagonism (learning vs rest)
            (4, 0, -scale * 0.3),    # GABA-DA inhibition
            (4, 1, +scale * 0.3),    # GABA-5HT (both inhibitory, mild co)
            # Aux ↔ chem couplings
            (0, 5, +scale * 0.3),    # DA-valence (motivation → affect)
            (5, 6, +scale * 0.2),    # valence-agency (positive affect → control)
            (7, 0, -scale * 0.4),    # burnout-DA strong negative
            (7, 1, -scale * 0.3),    # burnout-5HT negative
        ]
        for i, j, w_val in biology_pairs:
            w[i, j] = w_val
            w[j, i] = w_val
        instance.w = w
        return instance

    def to_dict(self) -> dict:
        return {"w": self.w.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "CouplingMatrix":
        instance = cls.__new__(cls)
        instance.w = np.asarray(d["w"], dtype=float)
        return instance
