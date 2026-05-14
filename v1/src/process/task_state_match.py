"""Task × current state match — fatigue-aware effective duration + cognitive
strain warning + post-completion overrun calibration.

Концепты [docs/three-levels.md] (task = intent) + [docs/power.md] (Power
inputs = V/U/interest/contours):

- **Effective duration**: `task.estimated_duration_min × fatigue_multiplier(rgk)`.
  Multiplier per-contour weighted: cogload-heavy task под high cogload_pressure
  получает большой penalty; phys-heavy при том же state — minimal.

- **Cognitive strain warning**: pre-start signal что task × state mismatch.
  Returns `{warn, severity, reasons}`. UI показывает chip + optional alert.

- **Overrun observation**: при `complete_task` если `actual / estimated > 1.3`
  — записываем substrate state-bucket (green/yellow/red) snapshot. Aggregate
  per-category × bucket → `category_overrun_risk` (RGK posterior).

Personal calibration loop:
  1. start_task → snapshot substrate state в task event
  2. complete_task → diff actual vs estimated → если overrun → emit observation
  3. RGK aggregates per-(category, bucket) → posterior risk score
  4. Future briefing: «обычно ты overrun'ишь cogload в red zone — отложи?»

Это закрывает feedback loop в continuous-substrate Slice 5g RatioStats —
расширяя per-category на per-(category, state-bucket).
"""
from __future__ import annotations

import logging
from typing import Optional

log = logging.getLogger(__name__)


# Overrun threshold — actual / estimated > this = «вышло за рамки».
OVERRUN_RATIO_THRESHOLD = 1.3

# Strain warning threshold — severity > this = warn.
STRAIN_WARN_THRESHOLD = 0.4

# Multiplier bounds — empirical caps для UI sanity.
MULT_MIN, MULT_MAX = 1.0, 2.0


def _resolve_contours(task: dict, rgk=None) -> dict:
    """Lazy fallback: explicit task.contours → category prior → fallback."""
    contours = task.get("contours")
    if contours and all(k in contours for k in ("phys", "affect", "cogload")):
        return contours
    try:
        from ..storage.tasks import _default_contours_for_category
        return _default_contours_for_category(task.get("category"), rgk=rgk)
    except Exception:
        return {"phys": 0.20, "affect": 0.30, "cogload": 0.50}


def fatigue_multiplier(task: dict, rgk) -> float:
    """Weighted sum of per-contour dilation + named_state penalty.

    Math:
      mult = Σ_c contours[c] × (1 + α_c × pressure[c])
             + 0.4×ns_overload + 0.3×ns_burnout + 0.2×ns_apathy
    α_phys = 0.6 (motor more resilient)
    α_affect = 0.5
    α_cogload = 0.7 (cognitive most sensitive)

    Clamp [1.0, 2.0].
    """
    contours = _resolve_contours(task, rgk=rgk)
    cap = rgk.project("capacity")
    phys_p    = float(cap.get("phys_pressure")    or 0)
    affect_p  = float(cap.get("affect_pressure")  or 0)
    cogload_p = float(cap.get("cogload_pressure") or 0)

    base = (
        float(contours.get("phys",    0)) * (1.0 + 0.6 * phys_p) +
        float(contours.get("affect",  0)) * (1.0 + 0.5 * affect_p) +
        float(contours.get("cogload", 0)) * (1.0 + 0.7 * cogload_p)
    )

    try:
        ns = rgk.project("named_state").get("proximities") or {}
    except Exception:
        ns = {}
    ns_penalty = (
        0.4 * float(ns.get("ns_overload", 0)) +
        0.3 * float(ns.get("ns_burnout",  0)) +
        0.2 * float(ns.get("ns_apathy",   0))
    )

    mult = base + ns_penalty
    return max(MULT_MIN, min(MULT_MAX, mult))


def effective_duration_minutes(task: dict, rgk) -> Optional[int]:
    """`base × fatigue_multiplier(rgk)` rounded. None если нет base estimate."""
    base = task.get("estimated_duration_min")
    if not base:
        return None
    try:
        return int(round(float(base) * fatigue_multiplier(task, rgk)))
    except (TypeError, ValueError):
        return None


def cognitive_strain_warning(task: dict, rgk) -> dict:
    """Detect task × state mismatch.

    Returns `{warn: bool, severity: float [0,1], reasons: list[str]}`.

    severity = max(per-contour load × pressure). phys ignored — телу
    переключение легче. cogload и affect — main signal сomulative load.
    """
    contours = _resolve_contours(task, rgk=rgk)
    cap = rgk.project("capacity")
    cog_strain    = float(contours.get("cogload", 0)) * float(cap.get("cogload_pressure") or 0)
    affect_strain = float(contours.get("affect",  0)) * float(cap.get("affect_pressure")  or 0)
    severity = max(cog_strain, affect_strain)
    reasons: list[str] = []
    if severity < STRAIN_WARN_THRESHOLD:
        return {"warn": False, "severity": severity, "reasons": reasons}
    if cog_strain >= STRAIN_WARN_THRESHOLD:
        reasons.append("когнитивная нагрузка × cogload-pressure")
    if affect_strain >= STRAIN_WARN_THRESHOLD:
        reasons.append("эмоциональная сложность × affect-pressure")
    try:
        ns = rgk.project("named_state").get("proximities") or {}
        if float(ns.get("ns_overload", 0)) >= 0.5:
            reasons.append("ты в overload-зоне")
        elif float(ns.get("ns_burnout", 0)) >= 0.5:
            reasons.append("признаки выгорания")
    except Exception:
        pass
    return {"warn": True, "severity": severity, "reasons": reasons or ["state×task mismatch"]}


# ── State bucket для overrun calibration ────────────────────────────────


def state_bucket(rgk) -> str:
    """Coarse 3-bucket classification текущего substrate state.

    `green` (cap_pressure < OVERLOAD_PRESSURE_LOW) /
    `yellow` (LOW..HIGH) /
    `red` (>= OVERLOAD_PRESSURE_HIGH).
    Used as key для personal overrun posterior.
    """
    from ..capacity.cognitive_load import OVERLOAD_PRESSURE_HIGH, OVERLOAD_PRESSURE_LOW
    try:
        cap = rgk.project("capacity")
        pressure = float(cap.get("pressure") or 0)
    except Exception:
        return "green"
    if pressure < OVERLOAD_PRESSURE_LOW:
        return "green"
    if pressure < OVERLOAD_PRESSURE_HIGH:
        return "yellow"
    return "red"


def state_snapshot(rgk) -> dict:
    """Compact substrate snapshot для записи в task `start` event.

    Используется при complete_task — diff vs estimated → если overrun,
    знаем в каком state делал.
    """
    snap: dict = {}
    try:
        cap = rgk.project("capacity")
        snap["capacity_pressure"] = round(float(cap.get("pressure") or 0), 3)
        snap["phys_pressure"]    = round(float(cap.get("phys_pressure")    or 0), 3)
        snap["affect_pressure"]  = round(float(cap.get("affect_pressure")  or 0), 3)
        snap["cogload_pressure"] = round(float(cap.get("cogload_pressure") or 0), 3)
    except Exception:
        pass
    try:
        snap["balance"] = round(float(rgk.user.balance()), 3)
    except Exception:
        pass
    try:
        ns = rgk.project("named_state").get("proximities") or {}
        for k in ("ns_overload", "ns_burnout", "ns_apathy", "ns_flow", "ns_focus"):
            v = ns.get(k)
            if v is not None:
                snap[k] = round(float(v), 3)
    except Exception:
        pass
    snap["bucket"] = state_bucket(rgk)
    return snap


# ── 4F stress response detection (Friston frame) ────────────────────────


def _is_r2_stress_dominant(rgk) -> bool:
    """Check if R2_Stress is currently dominant loop.

    Used by attribution hooks — записываем 4F label только если user
    действовал под R2_Stress dominant (т.е. stress response, не routine).
    """
    try:
        from ..capacity.loop_engine import activate_loops, select_dominant
        activations = activate_loops(rgk)
        return select_dominant(activations) == "R2_Stress"
    except Exception:
        return False


def attribute_stress_response(rgk, action: str) -> str | None:
    """Map task action → 4F label если R2_Stress active. Returns label or None.

    action ∈ {complete, abandon, touch_no_progress, rapid_accept}.
    """
    if not _is_r2_stress_dominant(rgk):
        return None
    from ..substrate.precision_map import STRESS_RESPONSE_MAP
    label = STRESS_RESPONSE_MAP.get(action)
    if not label:
        return None
    try:
        rgk.emit_stress_response(label)
    except Exception as e:
        log.debug(f"attribute_stress_response: emit failed: {e}")
    return label


def is_overrun(estimated_min: float, actual_min: float,
                threshold: float = OVERRUN_RATIO_THRESHOLD) -> bool:
    """`actual / estimated > threshold` — задача затянулась за допустимый
    margin. Default threshold 1.3 (30% сверху ожидаемого)."""
    if estimated_min is None or actual_min is None:
        return False
    try:
        e = float(estimated_min)
        a = float(actual_min)
    except (TypeError, ValueError):
        return False
    if e <= 0:
        return False
    return (a / e) > threshold
