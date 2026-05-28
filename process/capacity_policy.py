"""Capacity policy — substrate state → response policy.

Per Igor 2026-05-27 «R2_Stress, FLOW, PROTECT — большинство об одном и
том же»: substrate's chem state IS the underlying continuous signal;
sync_regime / dominant_loop / named_state были three labelings of the
same. V2 rewrite's «continuous Mode Blender» (project_rewrite_decision_
20260511) intended exactly this — amplitude-weighted blending, не
hardcoded mode switching.

Policy fields теперь derived directly от `named_state_proximities`
(8 continuous fuzzy memberships) — substrate's «mix» (0.4 flow + 0.3
focus + 0.1 explore + ...) becomes policy weights. No regime-label
lookup; no dual-discrete R2_Stress + FLOW → PROTECT refinement (the
disagreement that triggered the refinement disappears когда both
classifiers feed off the same proximity vector).

The `sync_regime` label survives as a pure UI-side argmax projection
(see core.projections.sync_regime) — discrete labels OK for display,
не для substrate decisions.

Per V3 merger plan Phase 3c + Rule 8 (no hardcoded thresholds в decision
layer).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from core.projections import NAMED_STATES, named_state_proximities

if TYPE_CHECKING:  # pragma: no cover
    from core.state_vector import StateVector


# Policy contributions per named_state anchor. Continuous values (budget_iter,
# urgency_floor) blend by proximity; `tone` argmax от dominant proximity
# (text label can't blend). Numbers carried from V1 POLICY_TABLE — operational
# (curation aggression per substrate state), не paradigm threshold.
_BUDGET_PER_ANCHOR: dict[str, int] = {
    "flow":     50,   # ample — substrate engaged, room to think
    "stable":   50,
    "focus":    50,
    "explore":  50,
    "insight":  50,
    "overload":  8,   # defensive — keep short
    "burnout":   8,
    "apathy":   16,   # gentle — moderate depth
}

_FLOOR_PER_ANCHOR: dict[str, float] = {
    "flow":     0.30,
    "stable":   0.30,
    "focus":    0.30,
    "explore":  0.30,
    "insight":  0.30,
    "overload": 0.60,
    "burnout":  0.60,
    "apathy":   0.50,
}

_TONE_PER_ANCHOR: dict[str, str] = {
    "flow":     "focused",
    "stable":   "focused",
    "focus":    "focused",
    "explore":  "focused",
    "insight":  "focused",
    "overload": "gentle",
    "burnout":  "gentle",
    "apathy":   "gentle",
}

# Headroom factor per anchor — multiplies available capacity headroom в
# task_power.can_take_task. Defensive substrate states tighten the gate.
# V1 had REGIME_HEADROOM = {FLOW: 1.0, REST: 0.5, PROTECT: 0.6, CONFESS: 0.7};
# per-anchor blend yields the same idea continuously.
_HEADROOM_PER_ANCHOR: dict[str, float] = {
    "flow":     1.0,
    "stable":   1.0,
    "focus":    1.0,
    "explore":  1.0,
    "insight":  1.0,
    "overload": 0.6,   # defending — take less on
    "burnout":  0.6,
    "apathy":   0.7,
}


def get_policy(state: "StateVector") -> dict:
    """Substrate's response policy — continuous blend by named_state_
    proximities (8 fuzzy memberships).

    Returns:
        {
          "budget_iter": int,            # max LLM-loop iterations
          "filter_urgency_floor": float, # min signal urgency к surface
          "headroom_factor": float,      # capacity-gate scalar (task_power)
          "tone": str,                   # dispositional hint (focused/gentle)
          "proximities": dict[str, float],  # diagnostic copy
        }
    """
    prox = named_state_proximities(state)
    budget = sum(
        float(prox.get(a, 0.0)) * _BUDGET_PER_ANCHOR[a]
        for a in NAMED_STATES
    )
    floor = sum(
        float(prox.get(a, 0.0)) * _FLOOR_PER_ANCHOR[a]
        for a in NAMED_STATES
    )
    headroom = sum(
        float(prox.get(a, 0.0)) * _HEADROOM_PER_ANCHOR[a]
        for a in NAMED_STATES
    )
    dominant = max(prox, key=prox.get) if prox else "flow"
    return {
        "budget_iter": int(round(budget)),
        "filter_urgency_floor": float(round(floor, 3)),
        "headroom_factor": float(round(headroom, 3)),
        "tone": _TONE_PER_ANCHOR.get(dominant, "focused"),
        "proximities": prox,
    }


def policy_max_iter(state: "StateVector", requested: int) -> int:
    """Cap a deliberate-LLM iteration budget by substrate's continuous
    policy. `requested` ≤ policy.budget_iter; substrate's «defensive» chem
    state shrinks budget naturally без regime-string dispatch."""
    cap = int(get_policy(state)["budget_iter"])
    return int(min(int(requested), cap))
