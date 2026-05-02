"""Capacity package — loop engine + policy router + cognitive load (Slice 5 + W18).

Loop engine (`loop_engine.py`) reads substrate (РГК personal posteriors +
capacity pressure + frequency proximities + named_state proximities +
sync_error + balance), emits 5 stateless loop activations, и selects
dominant via lateral inhibition.

Policy router (`policy_router.py`) maps dominant loop → dispatcher policy
{filter, tone, suggest, budget_mode}. BUDGET_MAP and FILTER_URGENCY_FLOOR
parameterize emission strictness per loop.

Cognitive load (`cognitive_load.py`, W18 Phase 5a 2026-05-02) — capacity
formulas extracted из substrate/user_state.py: CAPACITY_* fallback
thresholds + compute_cognitive_load() + compute_capacity_indicators().

См. `docs/loop-engine.md` для arch reference.
"""

from .cognitive_load import (
    CAPACITY_AFFECT_DOPAMINE_MIN,
    CAPACITY_AFFECT_SEROTONIN_MIN,
    CAPACITY_COGLOAD_MAX,
    CAPACITY_PHYS_BURNOUT_MAX,
    CAPACITY_PHYS_COHERENCE_MIN,
    compute_capacity_indicators,
    compute_cognitive_load,
)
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
    "CAPACITY_AFFECT_DOPAMINE_MIN",
    "CAPACITY_AFFECT_SEROTONIN_MIN",
    "CAPACITY_COGLOAD_MAX",
    "CAPACITY_PHYS_BURNOUT_MAX",
    "CAPACITY_PHYS_COHERENCE_MIN",
    "FILTER_URGENCY_FLOOR",
    "POLICY_TABLE",
    "Policy",
    "activate_loops",
    "compute_capacity_indicators",
    "compute_cognitive_load",
    "get_budget",
    "get_policy",
    "get_urgency_floor",
    "is_calibrating",
    "select_dominant",
]
