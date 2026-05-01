"""Capacity package — loop engine + policy router (Slice 5).

Loop engine (`loop_engine.py`) reads substrate (РГК personal posteriors +
capacity pressure + frequency proximities + named_state proximities +
sync_error + balance), emits 5 stateless loop activations, и selects
dominant via lateral inhibition.

Policy router (`policy_router.py`) maps dominant loop → dispatcher policy
{filter, tone, suggest, budget_mode}. BUDGET_MAP and FILTER_URGENCY_FLOOR
parameterize emission strictness per loop.

См. `planning/loop-engine-design.md` для full spec.
"""

from .loop_engine import (
    activate_loops,
    is_calibrating,
    select_dominant,
)
from .policy_router import (
    BUDGET_MAP,
    FILTER_URGENCY_FLOOR,
    POLICY_TABLE,
    Policy,
    get_budget,
    get_policy,
    get_urgency_floor,
)

__all__ = [
    "BUDGET_MAP",
    "FILTER_URGENCY_FLOOR",
    "POLICY_TABLE",
    "Policy",
    "activate_loops",
    "get_budget",
    "get_policy",
    "get_urgency_floor",
    "is_calibrating",
    "select_dominant",
]
