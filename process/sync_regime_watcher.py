"""Sync-regime change watcher — per-tick coordinator (extracted 2026-05-15
per logic audit finding A).

`core.projections.sync_regime` computes the current regime от state
(c.6: pure state projection, no dissonance-count gating). This module
watches для transitions, records them к the rolling buffer, emits SSE
event, и bumps focus_residue.

Hysteresis (pre-work § projection smoothing, docs/diffusion-paradigm.md):
a regime change is only committed после N consecutive ticks observing the
new target regime. Kills edge-thrash (FLOW↔PROTECT bouncing across the
overload anchor boundary) без noticeable lag on legitimate transitions.

c.6: `recent_dissonance` field carried в transition event как diagnostic
telemetry (UI / debugging), но NOT used to compute sync_regime label —
дelа paradigm-clean per `feedback_auto_calibration_pattern`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from core.projections import sync_regime
from process.projection_smoothing import SYNC_REGIME_HYSTERESIS_TICKS

if TYPE_CHECKING:  # pragma: no cover
    from api.runtime import Runtime


def maybe_detect_change(rt: "Runtime") -> None:
    """Per-tick R-C sync_regime detection с hysteresis.

    Computes current regime от substrate state (pure projection), then
    commits a transition после `SYNC_REGIME_HYSTERESIS_TICKS` consecutive
    ticks of the new target. On commit: emits SSE transition event,
    bumps focus_residue, records System 1 marker. Silent on failure —
    tick chain must not break.
    """
    try:
        cutoff = rt.loop.ts - 60.0
        recent_diss = sum(
            1 for evt in rt._recent_events[-30:]
            if evt.get("kind") == "dissonance"
            and evt.get("ts", 0) >= cutoff
        )
        current_regime = sync_regime(rt.loop.state)

        # No transition target — clear any pending and bail.
        if current_regime == rt._last_sync_regime:
            rt._sync_regime_pending = None
            rt._sync_regime_pending_ticks = 0
            return

        # New target appears or differs from pending — restart countdown.
        if current_regime != rt._sync_regime_pending:
            rt._sync_regime_pending = current_regime
            rt._sync_regime_pending_ticks = 1
            return

        # Same target persisting — accumulate.
        rt._sync_regime_pending_ticks += 1
        if rt._sync_regime_pending_ticks < SYNC_REGIME_HYSTERESIS_TICKS:
            return

        # Confirmed transition — commit + emit + clear pending.
        transition = {
            "from": rt._last_sync_regime,
            "to": current_regime,
            "ts": float(rt.loop.ts),
            "named_state": rt._smoothed_named_state(),
            "recent_dissonance": recent_diss,  # diagnostic, not classifier
        }
        rt._recent_regime_changes.append(transition)
        rt._emit_event("sync_regime", {
            **transition, "loop_ts": float(rt.loop.ts),
        })
        rt._record_s1(f"regime:{current_regime}")
        # NO focus_residue bump — substrate's internal regime flicker IS NOT
        # the USER's cognitive noise. capacity_pressure (phys/affect/cogload)
        # gates user tasks по user state; substrate's autonomic chem dynamics
        # are orthogonal. Igor's catch 2026-05-18: «параметры нагрузки
        # пользователя, причем тут substrate scout/regime».
        rt._last_sync_regime = current_regime
        rt._last_sync_regime_change_ts = rt.loop.ts
        rt._sync_regime_pending = None
        rt._sync_regime_pending_ticks = 0
    except Exception:
        pass
