"""Substrate — резонатор + горизонт + state shim.

Реализует ветвь H.1 онтологии (см. examples/ontology-v3-baddle-branch.md).
Public API ниже — convenience re-exports. Полные пути работают тоже:
`from .substrate.rgk import X` ≡ `from .substrate import X`.
"""

from .rgk import РГК, get_global_rgk, reset_global_rgk
from .horizon import (
    CognitiveState,
    create_horizon,
    get_global_state,
    set_global_state,
    PROTECTIVE_FREEZE,
    INTEGRATION,
)
from .baddle_observation import (
    compute_sync_error,
    compute_sync_error_wave,
    compute_sync_regime,
    compute_resonance_quality,
    compute_self_eval_score,
    classify_stuck_pattern,
    is_push_muted,
    is_apathic,
    HYPERRESONANCE_THRESHOLD,
    HYPOSTABILITY_THRESHOLD,
)
from .personal_state import (
    BaddleAxisPosterior,
    bayesian_update,
    aggregate_multi_source,
    get_axis_prior,
    get_sensor_weight,
    reset_prior_cache,
)

__all__ = [
    "РГК",
    "get_global_rgk",
    "reset_global_rgk",
    "CognitiveState",
    "create_horizon",
    "get_global_state",
    "set_global_state",
    "PROTECTIVE_FREEZE",
    "INTEGRATION",
    "compute_sync_error",
    "compute_sync_error_wave",
    "compute_sync_regime",
    "compute_resonance_quality",
    "compute_self_eval_score",
    "classify_stuck_pattern",
    "is_push_muted",
    "is_apathic",
    "HYPERRESONANCE_THRESHOLD",
    "HYPOSTABILITY_THRESHOLD",
    "BaddleAxisPosterior",
    "bayesian_update",
    "aggregate_multi_source",
    "get_axis_prior",
    "get_sensor_weight",
    "reset_prior_cache",
]
