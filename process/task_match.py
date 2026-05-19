"""Task × substrate state match — port от V1 `task_state_match.py`
(2026-05-15, partial — substrate-aware projections only, no overrun
calibration loop).

V1 had richer task semantics: fatigue-aware effective duration,
cognitive-strain pre-start warning, and overrun calibration по state-
bucket. The first two are pure projections (state → multiplier /
severity), paradigm-fit для V2. They compose с existing
`task_power.estimate_task_cost` + `task_power.can_take_task`. The
overrun calibration loop (RGK posteriors per category × bucket) is
deferred — needs actual/estimated time tracking + per-category
posteriors, separate-session work.

Pure functions; no Runtime / substrate. Runtime ties them.
"""

from __future__ import annotations

from typing import Any

from core.suppression_posterior import HALF_SATURATED, MOSTLY_SATURATED


# Strain severity threshold — `severity > this` = warn. Structural midpoint
# (strain = cost × pressure ∈ [0, 1]; midpoint = average load × average
# pressure → reasonable warn boundary).
STRAIN_WARN_THRESHOLD = HALF_SATURATED

# Fatigue multiplier bounds — caps для UI sanity (1.0 = no dilation,
# 2.0 = double effective duration). Domain choice (Yerkes-Dodson scale).
FATIGUE_MULT_MIN = 1.0
FATIGUE_MULT_MAX = 2.0

# Per-contour dilation sensitivity (α_c в V1):
# cogload most sensitive (deep work degrades fastest), phys most resilient
# (motor switching cheap), affect midway. Domain choice (per-axis biology).
DILATION_ALPHA = {
    "phys":    0.6,
    "affect":  0.5,
    "cogload": 0.7,
}

# named_state penalties — additional multiplier weight when substrate is
# in pathological-for-task config. proximities ∈ [0, 1]. Domain choice.
NAMED_STATE_PENALTY = {
    "overload": 0.4,
    "burnout":  0.3,
    "apathy":   0.2,
}

# State bucket thresholds — coarse 3-bucket UI classifier от peak
# capacity pressure (green / yellow / red chip). Domain values empirically
# matched to V1 task_state_match behavior. Honest domain choice — not
# paradigm threshold (operational UI surface).
BUCKET_LOW = 0.4   # < this → green
BUCKET_HIGH = 0.7  # ≥ this → red


def fatigue_multiplier(
    cost: dict[str, float],
    capacity_pressure: dict[str, float],
    named_state_proximities: dict[str, float] | None = None,
) -> float:
    """Weighted sum of per-contour dilation + named_state penalty.

    math:
      mult = Σ_c cost[c] × (1 + α_c × pressure[c])
             + Σ_ns penalty[ns] × proximity[ns]
    Clamped к [FATIGUE_MULT_MIN, FATIGUE_MULT_MAX].

    `cost` from `task_power.estimate_task_cost` (per-contour normalized
    к [0, 1]). `capacity_pressure` от `core.projections.capacity_pressure`
    (same contours). `named_state_proximities` от `named_state_
    proximities` — softmax over state distances.
    """
    base = 0.0
    for c, alpha in DILATION_ALPHA.items():
        cw = float(cost.get(c, 0.0))
        p = float(capacity_pressure.get(c, 0.0))
        base += cw * (1.0 + alpha * p)

    ns_penalty = 0.0
    prox = named_state_proximities or {}
    for ns, weight in NAMED_STATE_PENALTY.items():
        ns_penalty += weight * float(prox.get(ns, 0.0))

    return max(FATIGUE_MULT_MIN, min(FATIGUE_MULT_MAX, base + ns_penalty))


def effective_duration_minutes(
    base_minutes: float | None,
    cost: dict[str, float],
    capacity_pressure: dict[str, float],
    named_state_proximities: dict[str, float] | None = None,
    category_ratio_mean: float | None = None,
) -> int | None:
    """`base_minutes × fatigue_multiplier × category_ratio_mean`, rounded.

    `category_ratio_mean` (Chunk 5d) = `mean_ratio` от
    `CategoryCalibration.estimation_ratio_stats(cat)` — substrate's
    learned «routine tasks usually 1.3× estimate». None / ≤ 0 → identity
    (no calibration data yet).

    Returns None если no base estimate.
    """
    if base_minutes is None:
        return None
    try:
        mult = fatigue_multiplier(
            cost, capacity_pressure, named_state_proximities,
        )
        if category_ratio_mean is not None and category_ratio_mean > 0:
            mult *= float(category_ratio_mean)
        return int(round(float(base_minutes) * mult))
    except (TypeError, ValueError):
        return None


def cognitive_strain_warning(
    cost: dict[str, float],
    capacity_pressure: dict[str, float],
    named_state_proximities: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Detect task × state mismatch.

    `severity = max(cogload_strain, affect_strain)` где `c_strain =
    cost[c] × capacity_pressure[c]`. phys ignored — motor switching is
    cheap. Returns `{warn, severity, reasons}`. UI surfaces chip +
    optional alert.
    """
    cog_strain = (
        float(cost.get("cogload", 0.0))
        * float(capacity_pressure.get("cogload", 0.0))
    )
    affect_strain = (
        float(cost.get("affect", 0.0))
        * float(capacity_pressure.get("affect", 0.0))
    )
    severity = max(cog_strain, affect_strain)
    reasons: list[str] = []
    if severity < STRAIN_WARN_THRESHOLD:
        return {"warn": False, "severity": severity, "reasons": reasons}
    if cog_strain >= STRAIN_WARN_THRESHOLD:
        reasons.append("когнитивная нагрузка × cogload-pressure")
    if affect_strain >= STRAIN_WARN_THRESHOLD:
        reasons.append("эмоциональная сложность × affect-pressure")
    prox = named_state_proximities or {}
    if float(prox.get("overload", 0.0)) >= 0.5:
        reasons.append("ты в overload-зоне")
    elif float(prox.get("burnout", 0.0)) >= 0.5:
        reasons.append("признаки выгорания")
    return {"warn": True, "severity": severity, "reasons": reasons or ["state×task mismatch"]}


def state_bucket(capacity_pressure: dict[str, float]) -> str:
    """Coarse 3-bucket classification of substrate state по peak
    contour pressure: `green` (< LOW) / `yellow` (LOW..HIGH) / `red`
    (≥ HIGH). Future per-bucket calibration key (overrun posteriors
    deferred per V1 task_state_match — bigger feature)."""
    pressures = [
        float(capacity_pressure.get(c, 0.0)) for c in ("phys", "affect", "cogload")
    ]
    peak = max(pressures) if pressures else 0.0
    if peak < BUCKET_LOW:
        return "green"
    if peak < BUCKET_HIGH:
        return "yellow"
    return "red"
