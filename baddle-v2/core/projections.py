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


def activity_zone(state: StateVector) -> str:
    """Chem-activation classification: rest / light / active / intense.

    Based on L1 norm of chem (sum of all 5 neurotransmitter amplitudes).
    Healthy resting state has sum ~2.5 (5 axes × 0.5 baseline). Higher
    activation indicates sustained sympathetic/dopaminergic load.
    """
    chem_sum = float(state.chem.sum())
    if chem_sum < 1.8:
        return "rest"
    if chem_sum < 2.5:
        return "light"
    if chem_sum < 3.2:
        return "active"
    return "intense"


def target_response_length(state: StateVector) -> int:
    """Substrate state → LLM max response char budget (V1 wave-overlay A3).

    Wave determines «сколько LLM should say» от user's current capacity.
    Overload/intense → terse (capacity protection). Flow/explore/insight →
    fuller depth allowed. Apathy → short (не overwhelm). Stable midground.

    Callers convert chars → tokens (~4 chars/token) для LLM max_tokens override.
    См. v1/wave_engine/state_prefix.py:200-236.
    """
    zone = activity_zone(state)
    ns = named_state(state)
    if zone == "intense" or ns in ("overload", "burnout"):
        return 80
    if ns == "apathy":
        return 120
    if ns in ("flow", "explore", "insight"):
        return 400
    return 200


def truncate_at_sentence_boundary(text: str, max_chars: int) -> str:
    """Graceful truncation — cut at last sentence boundary before max_chars.

    Falls back to hard cut + ellipsis if no boundary within budget. Returns
    text unchanged when short enough. См. v1/wave_engine/state_prefix.py:239.
    """
    if not text or len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    for terminator in (". ", "! ", "? ", ".\n", "!\n", "?\n"):
        idx = truncated.rfind(terminator)
        if idx > max_chars * 0.5:
            return truncated[: idx + len(terminator)].rstrip()
    return truncated.rstrip() + "…"
