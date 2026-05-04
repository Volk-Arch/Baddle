"""Clamp primitives — clamp01 single source.

Ранее дублировался как `_clamp_01` / `_clamp_unit` / `_clamp` (3 utility
функции с slight variations) + 87 inline копий `max(0.0, min(1.0, X))`
по всему коду. Closure TD #22.

Per architecture-rules.md Rule 9 § exceptions: «Physical boundaries [0, 1]
/ [-1, 1] — нормализация, physical constraint, не tuning». Поэтому здесь
const-free pure function — не personal posterior.
"""
from __future__ import annotations


def clamp01(x: float) -> float:
    """Clamp scalar к unit interval [0.0, 1.0]. Pure function, no side effects.

    Returns float (caller responsible за input type — int auto-promoted).
    NaN propagates per Python max/min semantics (NaN clamps к bounds).
    """
    return max(0.0, min(1.0, x))
