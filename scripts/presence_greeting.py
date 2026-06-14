"""presence_greeting — scenario regression for the PROACTIVE greet.

After a real absence, when the user walks up to the computer (a presence sign —
BEFORE they type), the substrate may speak FIRST, like a person looking up when
someone walks in. This drives the full edge: a long away-gap → arrival sign →
`maybe_probe(on_arrival)` → a reach-out in the substrate's own voice.

`substrate_vitals.py` P12 guards the deterministic core (arming only after the
neglect onset, never on a brief step-away); THIS harness runs the reach-out through
the LLM so a human can eyeball the voice. Needs the LLM backend up (LM Studio).

Refuted-by-eye if: the substrate stays SILENT at a real meeting (never speaks
first), greets with a GENERIC «привет, чем помочь» (assistant frame), or the
reach-out ignores «давно не было» (the absence the greet exists to honour).

Run:  python scripts/presence_greeting.py
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

_ASSISTANT_TELLS = (
    "чем я могу помочь", "чем могу помочь", "готов помочь", "я ассистент",
    "я помощник", "как я могу помочь", "чем помочь",
)


def main() -> int:
    from scripts.dialogue_regression import _build_runtime
    from process.analogy import maybe_probe
    from process.self_goals import (
        _NEGLECT_SATURATION_HOURS,
        understimulation_level,
    )

    rt = _build_runtime()

    # 1. A real, long absence — neglect near saturation (the substrate has been
    #    alone long enough that a return is a MEETING, not a glance back).
    rt._last_user_activity_ts = time.time() - (_NEGLECT_SATURATION_HOURS + 1.0) * 3600.0
    neglect = understimulation_level(rt)
    print(f"# absence → neglect {neglect:.2f}\n")

    # 2. The user walks up to the computer (presence sign, before typing).
    rt._user_arrival_pending = False
    rt.mark_user_arrived()
    print(f"# arrival armed: {rt._user_arrival_pending}\n")

    # 3. The substrate speaks FIRST — the arrival-greet path (cooldown bypassed; the
    #    meeting edge IS «enough has happened»). Driven directly to show the voice.
    text = maybe_probe(rt, on_arrival=True, lang="ru")
    print(f"### substrate speaks first (proactive):\n{text or '<silent>'}\n")

    flags: list[str] = []
    low = (text or "").lower()
    if not (text or "").strip():
        flags.append("SILENT at a real meeting — never spoke first")
    if any(tell in low for tell in _ASSISTANT_TELLS):
        flags.append("slipped into generic assistant-greeting")

    print("=" * 64)
    if flags:
        print(f"EYE-CHECK FLAGS ({len(flags)}):")
        for f in flags:
            print(f"  - {f}")
    else:
        print("No auto-flags. Eyeball: a warm reach-out that honours «давно не было», "
              "in baddle's own voice — not a generic greeting, not silence.")
    return 1 if flags else 0


if __name__ == "__main__":
    sys.exit(main())
