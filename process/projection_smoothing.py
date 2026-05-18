"""Per-tick projection smoothing — EMA + hysteresis над дискретными
проекциями. Per `docs/diffusion-paradigm.md` § Pre-work.

Substrate's continuous chem motion can cross bucket boundaries (named_state
softmax / sync_regime / capacity_pressure / dominant_loop). Raw projections
flicker at threshold edges even когда substrate's «character» stable.
Smoothing kills flicker без changing substrate dynamics.

Live test: if smoothing solves the drift Igor flagged 2026-05-16 («все
метрики сильно дрейфуют, постоянно то фокус то защита») → drift was
projection-level, paradigm fine. If drift persists → criterion #3
confirmed для diffusion code workstream c.

All state lives on Runtime as transient fields (not persisted — re-builds
от ticks per `_bundle` rule).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from core.projections import capacity_pressure, named_state_proximities

if TYPE_CHECKING:  # pragma: no cover
    from api.runtime import Runtime


# α для online EMA — 95% of weight ≈ 3/α ≈ 20 ticks ≈ 4s @ 5Hz tick rate.
# Fast enough that intentional state shifts visible within ~4s; slow enough
# что cold-start chem-centroid flicker между equidistant anchors dampened.
# Combined с ratio hysteresis в _smoothed_named_state (1.5× margin),
# kills boundary-residence flicker effectively.
DEFAULT_EMA_ALPHA = 0.15

# sync_regime transition requires N consecutive ticks observing the new
# regime before flipping. ~1.6s @ 5Hz — kills FLOW↔PROTECT edge thrash
# без noticeable lag in legitimate transitions. (Was bumped к 60 ticks
# к compensate for focus_residue leak от substrate-internal regime
# switches, но проще убрать leak — Igor's paradigm catch 2026-05-18.)
SYNC_REGIME_HYSTERESIS_TICKS = 8

# named_state transition requires N consecutive ticks observing the new
# top-prox anchor before label commits. ~5s @ 5Hz — wider than sync_regime
# because named_state at chem-centroid (cold-start) flips rapidly между
# equidistant anchors; longer hysteresis holds label stable for «glance».
NAMED_STATE_HYSTERESIS_TICKS = 25


def _ema_dict(
    prev: dict[str, float],
    observed: dict[str, float],
    alpha: float,
) -> dict[str, float]:
    """Online EMA step over dict keys — `α·new + (1-α)·prev` per key.

    Empty `prev` returns `observed` directly (seed). Missing keys default
    к the other side's value (no jump when observation set shifts).
    """
    if not prev:
        return dict(observed)
    a = float(alpha)
    out: dict[str, float] = {}
    for k in set(prev) | set(observed):
        new_v = float(observed.get(k, prev.get(k, 0.0)))
        prev_v = float(prev.get(k, observed.get(k, 0.0)))
        out[k] = a * new_v + (1.0 - a) * prev_v
    return out


def maybe_smooth_projections(rt: "Runtime") -> None:
    """Per-tick — fold current observation into the EMA buffers.

    Hooks: `named_state_proximities` EMA, `capacity_pressure` EMA. The
    `sync_regime` hysteresis lives в `sync_regime_watcher` (gate at the
    transition point, не EMA over states). Silent on failure — tick chain
    must not break.
    """
    try:
        prox = named_state_proximities(rt.loop.state)
        rt._named_state_prox_ema = _ema_dict(
            rt._named_state_prox_ema, prox, DEFAULT_EMA_ALPHA,
        )
        hrv = rt._latest_hrv()
        cp = capacity_pressure(
            rt.substrate.posteriors,
            hrv_coherence=hrv.get("hrv_coherence"),
            focus_residue=rt.focus_residue.value,
            cognition_pressure=rt.cognition_load.system2_pressure(
                rt.loop.ts,
            ),
        )
        rt._capacity_pressure_ema = _ema_dict(
            rt._capacity_pressure_ema, cp, DEFAULT_EMA_ALPHA,
        )
    except Exception:
        pass
