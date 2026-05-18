"""Mood-recovery loop — substrate's biological anti-depression behaviour.

Igor's spec 2026-05-18: «sustained low 5HT → substrate "depressed". Как
средство воздействия — auto-prompts. Substrate сам себя вытаскивает».

Paradigm correction (Igor 2026-05-18 evening): no magic chem pushes
allowed. This loop surfaces а past success memory; substrate's biology
processes it через existing primitives:
  - Recall text → ingested into phase_memory как fresh observation
    (already happens via spontaneous emission flow — runtime emits
    «spontaneous» event, response loop absorbs it back).
  - Hebbian couplings reinforce chem-state at the moment of recall.
  - User who sees recall может respond → that conversation feeds
    further biology naturally.

No `da_bump += 0.06`. Just surface а past «I solved this» memory.
Substrate's chem moves via dynamics, не magic numbers.
"""

from __future__ import annotations

from typing import Any

from process.spontaneous import spontaneous_recall


# Threshold below which substrate's 5HT counts as «doubting» (matches
# the doubt/certain band split в build_state_prefix biology readout).
_LOW_5HT_THRESHOLD = 0.4

# Cooldown в ticks — don't fire recovery more than once per ~5sec
# at 5Hz tick rate.
_RECOVERY_COOLDOWN_TICKS = 25


def maybe_fire_mood_recovery(runtime: Any) -> dict | None:
    """Check substrate's 5HT — if sustained low and cooldown elapsed,
    fire а spontaneous recall. Returns the recall dict или None.

    NO direct chem push. Recall emission flows через runtime's existing
    spontaneous-event pathway: emit event → UI surfaces к user →
    optional response loops back as input → substrate's biology absorbs
    naturally. Anti-depression behaviour emerges от same dynamics that
    handle any other surfacing.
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
        runtime._last_mood_recovery_tick = tick_now
        if not recall or not recall.get("text"):
            return None
        # Emit observable — UI / user sees substrate reaching для past
        # success memory. Subsequent dynamics (Hebbian on co-occurring
        # chem state during recall, denoise drift, etc.) handle any
        # actual mood shift через biology, not а number.
        try:
            runtime._emit_event("mood_recovery", {
                "5ht": five_ht,
                "recall_text": recall.get("text", "")[:200],
                "recall_z": recall.get("z"),
                "tick": tick_now,
            })
        except Exception:
            pass
        return recall
    except Exception:
        return None
