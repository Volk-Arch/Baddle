"""Task complexity bias correction через personal posteriors (Rule 9).

Bias factor для task category живёт в `РГК.personal_categories[<cat>]`
PersonalState posterior. Заполняется через `tasks.complete_task` (Slice 0e
flow): actual vs estimated duration → `task_estimation_ratio` observation
→ posterior update. После N completed tasks per category posterior сходится
к user-specific bias.

Используется `select_tasks_for_briefing` для filter'а tasks под capacity zone:
adjusted = estimated × bias.

Math: bias = posterior_mean × 2.0
    posterior 0.5 (neutral prior) → bias 1.0 (no correction)
    posterior 0.7 (consistently under-estimating) → bias 1.4
    posterior 0.3 (consistently over-estimating) → bias 0.6

См. также:
  - docs/architecture-rules.md § Правило 9
  - docs/continuous-substrate.md § Per-slice rubric (0e)
  - docs/task-tracker-design.md
"""
from __future__ import annotations

from typing import Optional

# Bias clamp коридор для real-world planning fallacy (safety bounds на
# bias factor — physical, не подгоняемое).
BIAS_MIN = 0.5
BIAS_MAX = 2.0


def get_bias_for_category(category: str) -> Optional[float]:
    """Bias factor для category из personal posterior.

    Returns: clamped bias ∈ [BIAS_MIN, BIAS_MAX] или None если posterior
    cold (evidence_count == 0). Caller получает None → bias=1.0 (no correction).
    """
    if not category:
        return None
    try:
        from ..substrate import get_global_rgk
        rgk = get_global_rgk()
    except Exception:
        return None
    state = rgk.personal_categories.get(category)
    if state is None or state.evidence_count == 0:
        return None
    bias = state.mean * 2.0
    return max(BIAS_MIN, min(BIAS_MAX, bias))


def adjusted_complexity(estimated: Optional[float], category: Optional[str]) -> float:
    """Apply bias correction: estimated × bias_for_category.

    estimated=None → 0.5 (default «обычная»). Без calibration → bias=1.0.
    Clamp в [0, 1].
    """
    raw = 0.5 if estimated is None else float(estimated)
    bias = get_bias_for_category(category or "") if category else None
    if bias is None:
        return max(0.0, min(1.0, raw))
    return max(0.0, min(1.0, raw * bias))
