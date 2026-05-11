"""Derived projections from state vector — computed per tick, never stored.

MVP: balance + named_state placeholder. Refinement в next waves
(actual attractor coords, capacity_zone, frequency_regime, sync_regime).
"""

from __future__ import annotations

from .state_vector import StateVector


NAMED_STATES = (
    "flow", "stable", "focus", "explore",
    "overload", "apathy", "burnout", "insight",
)


def balance(state: StateVector) -> float:
    """(DA · NE · ACh) / (5HT · GABA) — healthy corridor [0.5, 1.5]."""
    gain, hyst, aperture, plasticity, damping = state.chem
    return float((gain * aperture * plasticity) / max(hyst * damping, 1e-6))


def named_state(state: StateVector) -> str:
    """Nearest 8-region attractor (MVP placeholder — magnitude-based)."""
    activation = state.chem[0] + state.chem[2]  # DA + NE
    calm = state.chem[1] + state.chem[4]  # 5HT + GABA
    if activation > 1.2 and calm < 0.6:
        return "flow"
    if activation < 0.6 and calm > 1.2:
        return "burnout"
    if activation > 0.8:
        return "focus"
    return "stable"
