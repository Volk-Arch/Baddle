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

    def hebbian_update(self, units: np.ndarray, lr: float = 0.01) -> None:
        outer = np.outer(units, units)
        outer = (outer + outer.T) / 2
        np.fill_diagonal(outer, 0.0)
        self.w += lr * outer

    def to_dict(self) -> dict:
        return {"w": self.w.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "CouplingMatrix":
        instance = cls.__new__(cls)
        instance.w = np.asarray(d["w"], dtype=float)
        return instance
