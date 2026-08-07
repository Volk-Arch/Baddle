"""Capacity forecast — anticipatory overload warning over the USER's capacity
contours (phys / affect / cogload).

Today the substrate REACTS when `capacity_pressure` is already over the line
(sync_regime → PROTECT; `self_goals.maybe_act_for_user` on the peak). This
ANTICIPATES: read each contour's recent trajectory, project it forward, and warn
BEFORE it enters the overload region — «вижу, ты разгоняешься к пределу».
Companion-fit (anticipation, not reaction); prime-directive lens (catch the
divergence before it's large).

**Observe-only** — emits a `capacity_forecast` event; takes no action (the
reactive path stays). Wiring it to voice/action is a later step.

Velocity = least-squares slope over the recent window — a noise-robust smoothed
derivative (raw `axis[t]-axis[t-1]` is too jittery to extrapolate). Per-contour
(1-D): a positive slope whose linear projection reaches the threshold within
`horizon`. The chem dynamics aren't linear forever — this is a NEAR-horizon
early warning, not a long-range oracle.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from utils.swallow import swallowed

if TYPE_CHECKING:  # pragma: no cover
    from api.runtime import Runtime


CONTOURS = ("phys", "affect", "cogload")

# Second-derivative magnitude (per step²) above which a rise is «accelerating» —
# the dangerous case the linear projection underestimates.
_ACCEL_MIN = 0.002

# Capacity moves slowly (kernel accumulation over tasks/hours) → sample coarse,
# not every 5Hz tick. 300 ticks ≈ 60s; a 30-sample horizon ≈ 30 min lookahead.
_SAMPLE_EVERY_N_TICKS = 300
_HISTORY = 60                   # ~1h of samples kept
_HORIZON = 30                   # samples projected ahead (~30 min)
# Domain boundary — saturation fraction where overflow zone begins. Coherent
# across the capacity system: matches `self_goals._REST_PRESSURE_THRESHOLD` AND
# `capacity_policy._HEADROOM_PER_ANCHOR['overload']` = 0.6. Не magic recall-
# style threshold (capacity_pressure ∈ [0, 1] bounded saturation; 0.6 = 60%
# saturated = «start worrying»), а explicit domain calibration.
_THRESHOLD = 0.6
_MIN_SAMPLES = 5
_COOLDOWN_SEC = 30 * 60


def _slope(values: list) -> float:
    """Least-squares slope over evenly-spaced samples (per step). Noise-robust
    smoothed derivative — the best-fit linear trend, not a raw difference."""
    n = len(values)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(values) / n
    num = sum((i - mx) * (v - my) for i, v in enumerate(values))
    den = sum((i - mx) ** 2 for i in range(n))
    return (num / den) if den else 0.0


def _project_crossing(
    vals: list, horizon: int, threshold: float,
) -> tuple:
    """Earliest step (1..horizon) the trajectory ENTERS the risk region
    (≥ threshold), and the velocity + acceleration.

    Robust version of the one-step `value + velocity·horizon`: a pure linear
    projection underestimates ACCELERATING collapse. So we also fit a quadratic
    and, when it bends UP (curvature > 0), walk the projected path step-by-step
    for the first crossing while it's heading into the region. The reported
    crossing is the SOONER of linear/quadratic (earlier warning is safer); the
    quadratic only ever pulls the warning earlier, never suppresses a linear one.
    Returns (t_cross | None, slope, accel).
    """
    n = len(vals)
    slope = _slope(vals)
    cur = vals[-1]
    accel = 0.0
    lin_t = ((threshold - cur) / slope) if slope > 0 else None
    if lin_t is not None and lin_t > horizon:
        lin_t = None
    quad_t = None
    if n >= 3:
        c, b, a = (float(v) for v in np.polyfit(np.arange(n), vals, 2))
        accel = 2.0 * c                    # second derivative (per step²)
        if c > 0:                          # bends up → accelerating
            for t in range(1, horizon + 1):
                x = (n - 1) + t
                v = a + b * x + c * x * x
                if v >= threshold and (b + 2.0 * c * x) > 0:
                    quad_t = float(t)
                    break
    candidates = [t for t in (lin_t, quad_t) if t is not None and t > 0]
    return (min(candidates) if candidates else None), slope, accel


def forecast_capacity(
    history: list,
    horizon: int = _HORIZON,
    threshold: float = _THRESHOLD,
    min_samples: int = _MIN_SAMPLES,
) -> list:
    """Per-contour early warning. `history` = [{contour: value}, …] oldest→newest.

    Returns warnings for contours that are (a) NOT already over `threshold`
    (the reactive path handles those) and (b) whose trajectory crosses into the
    risk region within `horizon` — by a linear projection OR, for accelerating
    rises, a quadratic one (see `_project_crossing`). Soonest-first; each carries
    an `accelerating` flag.
    """
    if len(history) < min_samples:
        return []
    out: list = []
    for contour in CONTOURS:
        vals = [float(h.get(contour, 0.0)) for h in history]
        cur = vals[-1]
        if cur >= threshold:
            continue                       # already over → not a forecast
        t_cross, slope, accel = _project_crossing(vals, horizon, threshold)
        if t_cross is None:
            continue                       # won't reach the region within horizon
        if slope <= 0 and accel <= 0:
            continue                       # not heading up at all
        out.append({
            "contour": contour,
            "current": round(cur, 4),
            "velocity": round(slope, 6),
            "accel": round(accel, 6),
            "projected": round(cur + slope * horizon, 4),
            "samples_to_overload": round(t_cross, 1),
            "accelerating": bool(accel > _ACCEL_MIN),
        })
    out.sort(key=lambda w: w["samples_to_overload"])
    return out


def forecast_energy(rt: "Runtime", energy_floor: float = 0.3) -> float:
    """The substrate's OWN reserve, projected forward — allostasis for its LLM budget.

    Energy was pure post-hoc bookkeeping: spend → sag → defer once already under the floor (a
    reactive homeostat that only ever notices exhaustion after arriving in it). The projector that
    could see it coming existed — `_project_crossing` — but was aimed only at the USER's contours and
    wired to a dashboard.

    So aim it at ourselves. Feed it DEPLETION (1 − energy), which RISES toward its limit exactly as
    an overload contour does, and the same crossing search answers «am I heading for empty». The
    gate then judges the reserve it WILL have, not the one it has — the substrate eases off the
    deliberate work BEFORE burning out, instead of collapsing and then resting. No new threshold:
    the floor stays the one `should_defer_llm` already uses.

    Returns the projected energy ∈ [0,1] (== current when there's no trend or too little history)."""
    now_e = float(getattr(rt.substrate, "energy", 1.0))
    hist = getattr(rt, "_energy_history", None)
    if hist is None:
        from collections import deque
        hist = rt._energy_history = deque(maxlen=_HISTORY)
    hist.append(now_e)
    if len(hist) < _MIN_SAMPLES:
        rt._energy_projected = now_e
        return now_e
    depletion = [1.0 - e for e in hist]                     # rises as the reserve drains
    _t, slope, _accel = _project_crossing(depletion, _HORIZON, 1.0 - float(energy_floor))
    # ⊙ A FORECAST MUST BE ABLE TO SAY «no longer». This used to write `_energy_projected` ONLY while
    # the reserve was draining, and simply return on recovery — leaving the last pessimistic figure
    # standing forever. The gate reads `min(energy, projected)`, so one bad stretch latched the
    # substrate into permanent «tired»: it recovered, and the LLM stayed throttled anyway. A prediction
    # that can only ever get worse is not a prediction, it is a ratchet. Recovering → project NOW.
    projected = (now_e if slope <= 0.0
                 else max(0.0, min(1.0, now_e - slope * _HORIZON)))
    rt._energy_projected = projected
    return projected


def maybe_forecast_capacity(rt: "Runtime", force: bool = False):
    """Per-tick hook (self-gated to a coarse interval). Samples the smoothed
    capacity into a rolling history, then — on cooldown — emits a
    `capacity_forecast` event for the soonest contour heading into overload.
    Observe-only. Returns the top warning, or None. Best-effort."""
    if not force:
        try:
            if rt.loop.tick_count % _SAMPLE_EVERY_N_TICKS != 0:
                return None
        except Exception:
            return None
    try:
        forecast_energy(rt)          # …and project the substrate's OWN reserve on the same beat
    except Exception:
        swallowed()
    try:
        cap = rt._smoothed_capacity_pressure()
    except Exception:
        return None

    hist = getattr(rt, "_capacity_history", None)
    if hist is None:
        from collections import deque
        hist = rt._capacity_history = deque(maxlen=_HISTORY)
    hist.append({k: float(cap.get(k, 0.0)) for k in CONTOURS})

    warns = forecast_capacity(list(hist))
    # Live status for the header — refreshed every run, decoupled from the
    # event-emit cooldown (so the chip tracks the current trajectory).
    rt._capacity_forecast_latest = (warns[0] if warns else None)
    if not warns:
        return None
    top = warns[0]
    now = float(getattr(getattr(rt, "loop", None), "ts", 0.0) or 0.0)
    if not force and (
        now - float(getattr(rt, "_last_capacity_forecast_ts", 0.0)) < _COOLDOWN_SEC
    ):
        return top                          # status updated; event still on cooldown
    rt._last_capacity_forecast_ts = now
    try:
        rt._emit_event("capacity_forecast", {
            "contour": top["contour"],
            "current": top["current"],
            "projected": top["projected"],
            "samples_to_overload": top["samples_to_overload"],
            "accelerating": top.get("accelerating", False),
            "horizon": _HORIZON,
            "all": warns,
        })
    except Exception:
        swallowed()
    return top
