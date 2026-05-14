"""Task complexity bias correction через personal posteriors (Rule 9).

Bias factor для task category живёт в `РГК.personal_categories[<cat>]`
BaddleAxisPosterior posterior. Заполняется через `tasks.complete_task` (Slice 0e
flow): actual vs estimated duration → `task_estimation_ratio` observation
→ posterior update. После N completed tasks per category posterior сходится
к user-specific bias.

Используется `select_tasks_for_briefing` для filter'а tasks под capacity zone:
adjusted = estimated × bias.

Math: bias = posterior_mean × 2.0
    posterior 0.5 (neutral prior) → bias 1.0 (no correction)
    posterior 0.7 (consistently under-estimating) → bias 1.4
    posterior 0.3 (consistently over-estimating) → bias 0.6

Slice 5g: BIAS_MIN/MAX bounds derived from per-category log-ratio stats
(±2σ_log geometric); identity (hardcoded 0.5/2.0) до min_samples.

См. также:
  - docs/architecture-rules.md § Правило 9
  - docs/continuous-substrate.md § Per-slice rubric (0e)
  - docs/task-tracker-design.md
"""
from __future__ import annotations

from typing import Optional
from ..utils import clamp01

# Cold-start bias clamp коридор (literature-prior). Slice 5g: после
# accumulation per-category derived bounds через `category_bias_bounds`
# (geometric ±2σ_log от observed ratios) override этот floor.
BIAS_MIN = 0.5
BIAS_MAX = 2.0


def get_bias_for_category(category: str) -> Optional[float]:
    """Bias factor для category из personal posterior.

    Returns: clamped bias ∈ derived [bias_min, bias_max] или None если
    posterior cold (evidence_count == 0). Caller получает None → bias=1.0
    (no correction). Slice 5g: bounds derived from observed log-ratio
    std-dev per category; identity к BIAS_MIN/MAX до min_samples.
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
    # Slice 5g: per-category derived bounds (geometric ±2σ_log) если
    # accumulated; иначе fallback на hardcoded BIAS_MIN/MAX.
    bias_min, bias_max = rgk.category_bias_bounds(
        category, fallback_min=BIAS_MIN, fallback_max=BIAS_MAX)
    return max(bias_min, min(bias_max, bias))


def adjusted_complexity(estimated: Optional[float], category: Optional[str]) -> float:
    """Apply bias correction: estimated × bias_for_category.

    estimated=None → 0.5 (default «обычная»). Без calibration → bias=1.0.
    Clamp в [0, 1].
    """
    raw = 0.5 if estimated is None else float(estimated)
    bias = get_bias_for_category(category or "") if category else None
    if bias is None:
        return clamp01(raw)
    return clamp01(raw * bias)
