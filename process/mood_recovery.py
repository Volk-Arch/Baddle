"""Mood-recovery loop — substrate's biological anti-depression behaviour.

Igor's spec 2026-05-18: «sustained low 5HT → substrate "depressed". Как
средство воздействия — auto-prompts. Substrate сам себя вытаскивает».

Mechanism (CBT-inspired, biology-true):
  1. Substrate's chem[1] (5HT / hyst) sits below доubt threshold для
     sustained period → low confidence regime.
  2. Periodically (cooldown-gated) substrate fires а spontaneous recall —
     surfaces а past meaningful memory.
  3. If recall hits (z-score outlier from phase_memory), substrate's DA
     (chem[0]) gets а small bump — anticipation of «I solved that
     before, I can again». Couplings carry DA → 5HT reinforcement.
  4. Emits `mood_recovery` SSE event с the recalled text so user / UI
     can see substrate self-soothing.

The loop emerges purely от existing primitives: spontaneous_recall +
chem push + biology couplings. No new state machine. Substrate just
notices its own low-5HT regime and reaches для past success — same
behavioural pattern medication / therapy targets in humans.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from process.spontaneous import spontaneous_recall


# Threshold below which substrate's 5HT counts as «doubting» (matches
# the doubt/certain band split в build_state_prefix biology readout).
_LOW_5HT_THRESHOLD = 0.4

# Cooldown в ticks — don't fire recovery more than once per ~5sec
# at 5Hz tick rate. Substrate gets one self-soothing nudge per
# window, not а spam.
_RECOVERY_COOLDOWN_TICKS = 25

# DA bump on successful recall — same scale as task RPE so the two
# pathways feel comparable. Couplings carry the reinforcement
# downstream к 5HT.
_RECOVERY_DA_BUMP = 0.06


def maybe_fire_mood_recovery(runtime: Any) -> dict | None:
    """Check substrate's 5HT — if sustained low and cooldown elapsed,
    try a spontaneous recall + DA bump. Returns the recall dict or
    None. Safe — any failure degrades silently.

    Caller (MainLoop or scout schedule): expected ~1× per tick. Most
    calls return None due к cooldown OR high-5HT regime — cheap.
    """
    try:
        state = runtime.loop.state
        five_ht = float(state.chem[1])
        if five_ht >= _LOW_5HT_THRESHOLD:
            return None
        last_tick = getattr(runtime, "_last_mood_recovery_tick", -10**9)
        tick_now = int(getattr(runtime.loop, "tick_count", 0))
        if tick_now - last_tick < _RECOVERY_COOLDOWN_TICKS:
            return None
        recall = spontaneous_recall(runtime)
        if not recall or not recall.get("text"):
            # No outlier memory surfaced — substrate's phase_memory
            # didn't resonate с current state. Update cooldown timer
            # anyway so we don't churn (next attempt в N ticks).
            runtime._last_mood_recovery_tick = tick_now
            return None
        # DA bump — substrate «anticipates» that past success was
        # solvable, so can be again. Push chem[0] gain.
        from core.state_vector import StateVector
        new_chem = state.chem.copy()
        new_chem[0] = max(0.05, min(1.45, float(new_chem[0]) + _RECOVERY_DA_BUMP))
        runtime.loop.state = StateVector(
            chem=new_chem,
            aux=state.aux.copy(),
            body=state.body.copy(),
        )
        runtime._last_mood_recovery_tick = tick_now
        # Emit observable — UI / user sees substrate self-soothed
        try:
            runtime._emit_event("mood_recovery", {
                "5ht_before": five_ht,
                "da_bump": _RECOVERY_DA_BUMP,
                "recall_text": recall.get("text", "")[:200],
                "recall_z": recall.get("z"),
                "tick": tick_now,
            })
        except Exception:
            pass
        return recall
    except Exception:
        return None
