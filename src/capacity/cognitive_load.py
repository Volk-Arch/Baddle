"""Capacity indicators + cognitive_load calculation (W18 Phase 5a 2026-05-02).

Extracted из `substrate/user_state.py` — capacity domain belongs в
`capacity/` подгруппе ontology mirror (W18 file structure). Substrate
layer (sync helpers, system vector, regime label) остаётся в
`user_state.py`; capacity-specific compute живёт здесь рядом с
`loop_engine.py` и `policy_router.py`.

Содержимое:
- CAPACITY_* физиологические thresholds (Slice 5h: personal-aware
  через `personal_threshold` в production code; эти — fallback floors)
- `compute_cognitive_load(day_summary, progress_delta) → float ∈ [0, 1]`
  — дневная когнитивная нагрузка из 6 observable
- `compute_capacity_indicators(user) → dict` — thin shim к
  `rgk.project("capacity")` для backward-compat в тестах
- `_normalize(value, cap)` — internal helper

См. docs/capacity-design.md §Формулы для derivation.
"""
from __future__ import annotations

from ..utils import clamp01


# Capacity thresholds (per docs/capacity-design.md §Формулы) — fallback
# для personal_threshold derivation (Slice 5h closed). Production reads
# personal-derived через `rgk.project("capacity")`.
CAPACITY_PHYS_COHERENCE_MIN = 0.5
CAPACITY_PHYS_BURNOUT_MAX = 0.3
CAPACITY_AFFECT_SEROTONIN_MIN = 0.4
CAPACITY_AFFECT_DOPAMINE_MIN = 0.35
CAPACITY_COGLOAD_MAX = 0.6


# Per-contour pressure bucket thresholds. ≥HIGH = «overloaded state» (≈ 2 of 3
# contours pressed); <LOW = green; в [LOW, HIGH) = yellow. Single source для:
# detect_capacity_red_state, detect_low_capacity_heavy, detect_physical_strain_probe,
# briefings rest hint, task_state_match.state_bucket, chat.py push gate.
OVERLOAD_PRESSURE_HIGH = 0.66
OVERLOAD_PRESSURE_LOW = 0.33


def _normalize(value, cap):
    """Clamp value/cap к [0, 1]. Universal physical normalization."""
    if cap is None or cap <= 0:
        return 0.0
    try:
        return min(1.0, max(0.0, float(value) / float(cap)))
    except (TypeError, ValueError):
        return 0.0


def compute_cognitive_load(day_summary_today: dict, progress_delta: float) -> float:
    """Дневная когнитивная нагрузка [0, 1] из 6 observable.

    Spec: docs/capacity-design.md §Формулы. Используется
    `user_dynamics._update_cognitive_load_today` каждые 5 мин.

    Formula (weighted sum of normalized day-summary observables):
        +0.20 × tasks_started/8         (high engagement)
        +0.30 × context_switches/10     (fragmentation cost)
        +0.30 × complexity_sum/3.0      (complexity weight)
        −0.25 × tasks_completed/5       (completion relief)
        −0.25 × max(0, −progress_delta) (sync improvement relief)
    Clamped к [0, 1].
    """
    s = day_summary_today or {}
    return clamp01(
        0.20 * _normalize(s.get("tasks_started", 0), cap=8)
        + 0.30 * _normalize(s.get("context_switches", 0), cap=10)
        + 0.30 * _normalize(s.get("complexity_sum", 0.0), cap=3.0)
        - 0.25 * _normalize(s.get("tasks_completed", 0), cap=5)
        - 0.25 * max(0.0, -float(progress_delta or 0.0)))


def compute_capacity_indicators(user) -> dict:
    """Thin shim к `rgk.project("capacity")` — backward-compat для tests
    что принимают UserState facade. Production callers используют
    `rgk.project("capacity")` напрямую.
    """
    return user._rgk.project("capacity")
