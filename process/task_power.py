"""Task Power — V/U/interest → per-contour cost + capacity gating.

Per `docs/power.md` + `docs/capacity-design.md`. A task carries a Power
vector — V (volume), U (uncertainty), interest — and a contour weighting
(phys / affect / cogload: where the task's cost lands). The cost is a
**static** projection of those fields:

    base = V × (0.5 + 0.5·U) × (2 − interest)        clamp [0, 1]
    cost[contour] = base × contour_weight[contour]

`docs/power.md` deprecated the old `U·V·P·interest·chem_modulator`
multiplicative chain — free coefficients = calibration debt. The chem-state
modulation does NOT re-enter the cost: it lives in the **gate**.
`can_take_task` compares the static cost against live per-contour capacity
pressure, with `headroom_factor` (from capacity_policy's proximity-blended
policy) tightening the available headroom (defensive states → stricter). Per
V3 merger plan Phase 3e («cost stays static, the chem-state IS the modulation
point»).

Pure functions — no substrate, no Runtime. The capacity-pressure half of
the gate is `core/projections.capacity_pressure`; the Runtime ties them.
"""

from __future__ import annotations

from typing import Any

from core.projections import CAPACITY_CONTOURS
from memory.graph import Node


# The 3 capacity contours (phys / affect / cogload) — cost is a vector over
# these: a marathon, an argument, and deep code-reading load different
# contours. The canonical tuple lives in `core.projections`.

# Power-input defaults for a goal with no explicit estimate. V/U/interest
# midrange-ish; contours slightly cogload-leaning (most goals are mental
# work). NOT a per-category table — docs/power.md flagged hardcoded
# `category_weights` as calibration debt; the user (or a later LLM parse)
# sets explicit contours when it matters.
DEFAULT_V = 0.5
DEFAULT_U = 0.3
DEFAULT_INTEREST = 0.5
DEFAULT_CONTOURS = {"phys": 0.20, "affect": 0.30, "cogload": 0.50}

# Headroom factor comes от `capacity_policy.get_policy(state)["headroom_factor"]`
# — continuous blend по named_state_proximities (8 anchors). Substrate's
# «defending» chem states tighten the factor naturally without regime-label
# dispatch. Per docs/power.md § «closure с capacity zones» + Rule 8.


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def normalize_contours(contours: dict | None) -> dict[str, float]:
    """Coerce a contour dict к the 3 canonical keys, each clamped [0, 1].

    Missing keys fall back к DEFAULT_CONTOURS; extra keys dropped. Weights
    are NOT forced к sum 1 — a task can legitimately be heavy on several
    contours (deep work that is also emotionally taxing).
    """
    src = contours or {}
    return {
        name: _clamp01(src.get(name, DEFAULT_CONTOURS[name]))
        for name in CAPACITY_CONTOURS
    }


def power_base(v: float, u: float, interest: float) -> float:
    """Scalar Power magnitude — `V × (0.5 + 0.5·U) × (2 − interest)`, clamp [0,1].

    V scales linearly; U adds up to +50%; low interest up к doubles the
    subjective cost (procrastination drag), high interest leaves it. The
    `0.5` / `2` are structural, not tuned coefficients.
    """
    v = _clamp01(v)
    u = _clamp01(u)
    interest = _clamp01(interest)
    return _clamp01(v * (0.5 + 0.5 * u) * (2.0 - interest))


def power_cost(
    v: float, u: float, interest: float, contours: dict | None = None,
) -> dict[str, float]:
    """Per-contour cost vector — `power_base × contour_weight` per contour."""
    base = power_base(v, u, interest)
    weights = normalize_contours(contours)
    return {name: round(base * weights[name], 4) for name in CAPACITY_CONTOURS}


def task_power_fields(goal: Node) -> dict[str, Any]:
    """Read a goal node's Power vector from `extras`, with defaults.

    Returns `{v, u, interest, contours}` — splat-ready for `power_cost`.
    """
    extras = goal.extras or {}
    return {
        "v": float(extras.get("V", DEFAULT_V)),
        "u": float(extras.get("U", DEFAULT_U)),
        "interest": float(extras.get("interest", DEFAULT_INTEREST)),
        "contours": normalize_contours(extras.get("contours")),
    }


def estimate_task_cost(goal: Node) -> dict[str, float]:
    """Per-contour cost vector for a goal node. Static — no substrate.

    The substrate-dependent half of the decision is `can_take_task`
    (capacity pressure + headroom_factor gate).
    """
    return power_cost(**task_power_fields(goal))


def can_take_task(
    cost: dict[str, float],
    pressure: dict[str, float],
    headroom_factor: float = 1.0,
) -> tuple[bool, str | None]:
    """Capacity gate — is there headroom for this task's cost right now?

    For each contour, available headroom is `(1 − pressure) × headroom_factor`.
    A task blocks if any contour's cost exceeds its headroom; the worst-
    margin contour is returned for UI messaging.

    `headroom_factor` ∈ [0, 1] — substrate's continuous «available capacity»
    multiplier от `capacity_policy.get_policy(state)["headroom_factor"]`.
    Defensive chem states tighten the gate; engaged states leave it full.

    Returns `(ok, blocking_contour)` — `(True, None)` when the task fits.
    """
    factor = float(max(0.0, min(1.0, headroom_factor)))
    worst_contour: str | None = None
    worst_margin = 0.0
    for name in CAPACITY_CONTOURS:
        headroom = _clamp01(1.0 - float(pressure.get(name, 0.0))) * factor
        margin = float(cost.get(name, 0.0)) - headroom  # > 0 → over budget
        if margin > worst_margin:
            worst_margin = margin
            worst_contour = name
    return (worst_contour is None, worst_contour)
