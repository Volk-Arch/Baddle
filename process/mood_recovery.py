"""Mood-recovery loop — the substrate's biological self-soothing.

Igor's spec 2026-05-18: «sustained low 5HT → substrate "depressed"; substrate
сам себя вытаскивает».

When distress sustains (autonomic urge ∝ (0.4 − chem[1])/0.4 — low 5HT raises
the drive), the substrate effortfully reaches for a POSITIVE past moment — its
highest-valence remembered moment — and RE-EXPERIENCES it: the memory's stored
valence is fed to the felt-sense as positive evidence, so mood lifts gradually
through the felt-sense's OWN dynamics (paradigm-clean — evidence, never a magic
chem push).

Two things this fixes (2026-05-29):
  - It used `spontaneous_recall`, which is MOOD-CONGRUENT (resonates with the
    current felt state) → at low 5HT it surfaced past DISTRESS = rumination, the
    opposite of recovery. Now the reach is anti-congruent (toward the good).
  - Its chem effect was dead (the «Hebbian couplings reinforce chem» path ran on
    the decoupled couplings matrix). Now recovery flows through the felt-sense's
    real evidence channel.

Complementary to felt-sense inertia: it doesn't fight the slow mood, it supplies
the good-memory evidence that lets it recover. Surfaced to the user too (SSE) —
a good memory can prompt re-engagement. «One drive per tick» in the dispatcher
prevents thrashing; repeated firing under sustained distress lifts mood slowly.
"""

from __future__ import annotations

from typing import Any

from process.spontaneous import SPONTANEOUS_MIN_MEMORY
from utils.swallow import swallowed


def _recall_positive(runtime: Any) -> dict | None:
    """The substrate's most POSITIVE remembered moment — anti-mood-congruent
    self-soothing (an effortful reach for a good memory, not the distress-
    resonant recall that would ruminate). Scans text-bound phase_memory snaps by
    STORED valence (the felt valence at the moment it was laid down). Returns
    {text, valence} or None if no positive memory exists yet."""
    from process.chat import is_text_polluted

    memory = getattr(runtime.substrate, "phase_memory", None)
    if memory is None or len(memory) < SPONTANEOUS_MIN_MEMORY:
        return None
    best: dict | None = None
    best_val = 0.0   # only genuinely-positive memories qualify (valence > 0)
    for snap in memory._snapshots:
        ctx = snap.context or {}
        text = str(ctx.get("text", "")).strip()
        if len(text) < 3 or is_text_polluted(text):
            continue
        if str(ctx.get("source", "")) == "voice":
            continue
        val = ctx.get("valence")
        if val is None:
            continue
        val = float(val)
        if val > best_val:
            best_val = val
            best = {"text": text[:200], "valence": val}
    return best


def maybe_fire_mood_recovery(runtime: Any) -> None:
    """Reach for a positive memory + re-experience it: feed its valence to the
    felt-sense as positive evidence (main_loop consumes `_pending_felt_valence`
    next tick) so mood lifts via the felt-sense's own dynamics — no magic push.
    «Сам себя вытаскивает» through good memories. Best-effort; never breaks tick."""
    try:
        recall = _recall_positive(runtime)
        if not recall:
            return   # no positive memory to reach for — can't self-soothe yet
        # Re-experience → positive valence evidence for this turn's felt update
        # (added to whatever the appraisal channel left, if anything).
        loop = runtime.loop
        loop._pending_felt_valence = (
            float(loop._pending_felt_valence or 0.0) + float(recall["valence"])
        )
        runtime._emit_event("mood_recovery", {
            "5ht": float(loop.state.chem[1]),
            "recall_text": recall["text"],
            "recall_valence": round(float(recall["valence"]), 3),
            "tick": int(getattr(loop, "tick_count", 0)),
        })
        runtime._record_s1("mood_recovery")
    except Exception:
        swallowed()
