"""clamp01 — single source для unit-interval normalization."""

from __future__ import annotations


def clamp01(x: float) -> float:
    """Clamp scalar к [0.0, 1.0]. Pure function. NaN clamps к bounds."""
    return max(0.0, min(1.0, x))
