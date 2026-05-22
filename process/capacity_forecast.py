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

if TYPE_CHECKING:  # pragma: no cover
    from api.runtime import Runtime


CONTOURS = ("phys", "affect", "cogload")

# Capacity moves slowly (kernel accumulation over tasks/hours) → sample coarse,
# not every 5Hz tick. 300 ticks ≈ 60s; a 30-sample horizon ≈ 30 min lookahead.
_SAMPLE_EVERY_N_TICKS = 300
_HISTORY = 60                   # ~1h of samples kept
_HORIZON = 30                   # samples projected ahead (~30 min)
_THRESHOLD = 0.6                # overload region (matches the rest-pressure gate)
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


def forecast_capacity(
    history: list,
    horizon: int = _HORIZON,
    threshold: float = _THRESHOLD,
    min_samples: int = _MIN_SAMPLES,
) -> list:
    """Per-contour early warning. `history` = [{contour: value}, …] oldest→newest.

    Returns warnings for contours that are (a) NOT already over `threshold`
    (the reactive path handles those), (b) rising (positive slope), (c) whose
    linear projection reaches `threshold` within `horizon`. Soonest-first.
    """
    if len(history) < min_samples:
        return []
    out: list = []
    for contour in CONTOURS:
        vals = [float(h.get(contour, 0.0)) for h in history]
        cur = vals[-1]
        if cur >= threshold:
            continue                       # already over → not a forecast
        slope = _slope(vals)
        if slope <= 0:
            continue                       # not rising toward the line
        projected = cur + slope * horizon
        if projected < threshold:
            continue                       # won't reach the line within horizon
        out.append({
            "contour": contour,
            "current": round(cur, 4),
            "velocity": round(slope, 6),
            "projected": round(projected, 4),
            "samples_to_overload": round((threshold - cur) / slope, 1),
        })
    out.sort(key=lambda w: w["samples_to_overload"])
    return out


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
            "horizon": _HORIZON,
            "all": warns,
        })
    except Exception:
        pass
    return top
