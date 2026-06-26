"""Proactive-initiation diagnostic — what makes baddle speak FIRST, and does it
already «expect a response»? Read-only check of the SHIPPED mechanisms before we
build the emergent-question layer on top (Igor: проверить, что есть, прежде чем строить).

Channels mapped (see api/runtime.py tick loop):
  - spontaneous emission  — z-score state-resonant recall (PURE WAVE, no LLM)
  - dialog-RPE            — substrate's utterance IS a prediction; the user's next
                            message is ground truth (circular_similarity), 5HT/NE/LTP
  - greeting              — arrival after a real absence arms a proactive reach-out
  - inner voice / finding / briefing / analogy probe — LLM-framed, gated (focus,
                            presence, cooldown, morning window) — triggers checked here

Run:  python scripts/proactive_probe.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np


def _ok(c):
    return "PASS" if c else "**FAIL**"


def _seed_felt_memory(rt, text, valence, source="user_message"):
    """Add a felt-bound text snapshot the way a lived moment lands — with the state
    phase signature so spontaneous recall can reach it."""
    rt.substrate.felt[0] = float(valence)
    try:
        sp = [float(p) for p in rt._state_phase_signature()]
    except Exception:
        sp = None
    rt.substrate.phase_memory.add(
        np.asarray(rt._state_phase_signature(), dtype=float),
        ts=float(rt.loop.ts) - 100.0,           # age > min-age gate (not «just-arrived»)
        context={"text": text, "source": source, "valence": float(valence),
                 "state_phases": sp},
    )


def main() -> None:
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)

    print("=== 1. dialog-RPE — баddle's utterance IS a prediction (#2 already wired) ===")
    # The substrate voiced something; the user's next message is ground truth.
    rt._track_response_for_dialog_rpe("ты помнишь, как мы говорили про море", [])
    rpe_res = rt._compute_dialog_rpe("да, море тогда было тёплым и спокойным")
    rt._track_response_for_dialog_rpe("ты помнишь, как мы говорили про море", [])
    rpe_non = rt._compute_dialog_rpe("сколько будет восемь умножить на семь")
    print(f"   resonant reply  → RPE {rpe_res}")
    print(f"   off-topic reply → RPE {rpe_non}")
    print(f"   resonant > off-topic: {_ok(rpe_res is not None and rpe_non is not None and rpe_res > rpe_non)}")
    # Feedback moves chem (5HT up on a hit).
    ht_before = float(rt.loop.state.chem[1])
    rt._apply_dialog_feedback(rpe_res)
    print(f"   5HT after a hit: {ht_before:.3f} → {float(rt.loop.state.chem[1]):.3f}  "
          f"{_ok(float(rt.loop.state.chem[1]) != ht_before)}")
    # Age gate — a stale prediction expires (no «обида», just lets go).
    rt._track_response_for_dialog_rpe("вопрос повис", [])
    rt._dialog_response_ts = rt.loop.ts - (rt._dialog_rpe_max_age_s + 10.0) \
        if hasattr(rt, "_dialog_response_ts") else None
    import time as _t
    # emulate age by backdating the tracked timestamp if present
    for attr in ("_last_response_ts", "_dialog_track_ts", "_response_tracked_at"):
        if hasattr(rt, attr):
            setattr(rt, attr, _t.time() - rt._dialog_rpe_max_age_s - 10.0)
    rpe_stale = rt._compute_dialog_rpe("ответ через час")
    print(f"   stale (>{rt._dialog_rpe_max_age_s:.0f}s) → RPE {rpe_stale}  "
          f"{_ok(rpe_stale is None)}  (prediction expires, no grudge)")

    print("\n=== 2. spontaneous emission — a memory SURFACES from the wave (PURE WAVE, no LLM) ===")
    # The mechanism is a z-score outlier over state-resonant recall (process/spontaneous).
    # It can't be reproduced in an isolated Runtime — the state signature drifts under
    # diffusion, so a momentary felt[0] doesn't carve the distinct felt-moments a real
    # dialogue lays down. Check it's wired + reachable; see the LIVE server for it firing.
    from process.spontaneous import SPONTANEOUS_Z_THRESHOLD
    callable_ok = callable(getattr(rt, "spontaneous", None))
    silent_cold = rt.spontaneous() is None           # cold store → honest silence
    print(f"   spontaneous() reachable: {_ok(callable_ok)}   z-threshold {SPONTANEOUS_Z_THRESHOLD} "
          f"(fires only on a sharp outlier; cold store → silence: {_ok(silent_cold)})")
    print("   ⊙ pure wave, no LLM — surfaces a mood-congruent memory on real felt-dynamics")

    print("\n=== 3. greeting — arrival after a real absence arms a proactive reach-out ===")
    rt.mark_user_away()
    rt.mark_user_arrived()
    print(f"   _user_arrival_pending after away→arrive: {_ok(bool(rt._user_arrival_pending))}")

    print("\n=== 4. proactive-channel gates (what would let each one speak) ===")
    print(f"   current_focus(): {rt.current_focus()!r}  (inner voice silent on «собеседник»/diffuse)")
    print(f"   inner-voice cooldown: {25.0:.0f}s   spontaneous check: every "
          f"{rt._spontaneous_check_interval_ticks} ticks")
    print(f"   user present (gates self-goals / inner voice): {rt._user_present()}")
    try:
        from process.briefings import maybe_morning_briefing  # noqa: F401
        print("   morning briefing: window 6–11h, once/day, voice-level gated (rules, no LLM)")
    except Exception:
        pass


if __name__ == "__main__":
    main()
