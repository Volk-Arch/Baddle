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

Fires via autonomic urge dispatch (process.autonomic) — urge ∝ (0.4 −
chem[1])/0.4, so low 5HT raises the drive. No cooldown; thrashing
prevention via «one drive per tick max» в the dispatcher.
"""

from __future__ import annotations

from typing import Any

from process.spontaneous import spontaneous_recall


def maybe_fire_mood_recovery(runtime: Any) -> None:
    """Surface а past «I solved this» memory.

    NO direct chem push. Recall emission flows через runtime's existing
    spontaneous-event pathway: emit event → UI surfaces к user →
    optional response loops back as input → substrate's biology absorbs
    naturally. Anti-depression behaviour emerges от same dynamics that
    handle any other surfacing.
    """
    try:
        recall = spontaneous_recall(runtime)
        if not recall or not recall.get("text"):
            return
        five_ht = float(runtime.loop.state.chem[1])
        runtime._emit_event("mood_recovery", {
            "5ht": five_ht,
            "recall_text": recall.get("text", "")[:200],
            "recall_z": recall.get("z"),
            "tick": int(getattr(runtime.loop, "tick_count", 0)),
        })
        runtime._record_s1("mood_recovery")
    except Exception:
        pass
