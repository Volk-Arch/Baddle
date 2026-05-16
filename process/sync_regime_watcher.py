"""Sync-regime change watcher — per-tick coordinator (extracted 2026-05-15
per logic audit finding A).

`core.projections.sync_regime` computes the current regime от state +
recent dissonance. This module watches для transitions, records them
к the rolling buffer, emits SSE event, и bumps focus_residue. Cross-
cutting concern (touches state + events bus + side-channel buffers)
that doesn't fit pure `projections` module.

Hysteresis (pre-work § projection smoothing, docs/diffusion-paradigm.md):
a regime change is only committed после N consecutive ticks observing the
new target regime. Kills edge-thrash (FLOW↔PROTECT bouncing across the
overload anchor boundary) без noticeable lag on legitimate transitions.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from core.projections import sync_regime
from process.projection_smoothing import SYNC_REGIME_HYSTERESIS_TICKS

if TYPE_CHECKING:  # pragma: no cover
    from api.runtime import Runtime


def maybe_detect_change(rt: "Runtime") -> None:
    """Per-tick R-C sync_regime detection с hysteresis.

    Counts recent dissonance events in last ~60s window, computes
    current regime, and only commits a transition после the new regime
    persists for `SYNC_REGIME_HYSTERESIS_TICKS` consecutive ticks. On
    commit: emits SSE transition event, bumps focus_residue, records
    System 1 marker. Silent on failure — tick chain must not break.
    """
    try:
        cutoff = rt.loop.ts - 60.0
        recent_diss = sum(
            1 for evt in rt._recent_events[-30:]
            if evt.get("kind") == "dissonance"
            and evt.get("ts", 0) >= cutoff
        )
        current_regime = sync_regime(
            rt.loop.state,
            recent_dissonance_count=recent_diss,
        )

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
            "recent_dissonance": recent_diss,
        }
        rt._recent_regime_changes.append(transition)
        rt._emit_event("sync_regime", {
            **transition, "loop_ts": float(rt.loop.ts),
        })
        rt._record_s1(f"regime:{current_regime}")
        # A context shift leaves cognitive-noise residue
        rt.focus_residue.bump_regime_switch()
        rt._last_sync_regime = current_regime
        rt._last_sync_regime_change_ts = rt.loop.ts
        rt._sync_regime_pending = None
        rt._sync_regime_pending_ticks = 0
    except Exception:
        pass
