"""focus_coherence_bug_probe — focus/dissonance on the BELIEF field's own collectedness.

The bug (fixed 06-17): coherence for focus/dissonance was computed over body+timewaves — three
different-period clocks, always scattered → R buried under a magic 0.85 floor → focus never fired
live (0/150), dissonance stormed off body pulsation (71/300). The law that replaced it:
  · focus = coherence HOLDS kσ above its own recent mean for N ticks; dissonance = coherence
    COLLAPSES kσ below — substrate-relative, no magic floor (memory substrate_relative_threshold).

⊗ 09-15: the coherence read was the 64-unit cortical resonator's Kuramoto R — a second field that
moved by its OWN intrinsic velocities, so it reported «a thought settled» with nothing in mind.
It is now `BeliefCore.coherence` — how collected what the field HOLDS is, 0 when it holds nothing.
⇒ THE PROBE MUST BE FED SOMETHING TO THINK ABOUT. An empty substrate holds nothing, its coherence
is a flat 0, and silence there is the honest answer, not a bug — so the run below reads a page of
the world into the field first and only then judges.

Runs the REAL observe over ticks and counts focus/dissonance/recall events: focus should FIRE,
dissonance should be punctuated, not a storm.

Run:  python scripts/focus_coherence_bug_probe.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def main() -> None:
    from api.runtime import Runtime

    rt = Runtime(auto_load=False)
    rt._llm_active = lambda: False               # pure wave physics, no network
    rt._last_user_activity_ts = 0.0
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "docs", "etalon", "world_meori.md"), encoding="utf-8") as f:
        rt.ingest_book(f.read(), source="etalon:meori", max_sentences=120)
    print(f"   поле прочитало мир: {rt.substrate.belief_core.n_nodes} узлов", flush=True)
    obs = rt.substrate.wave_observer
    print(f"   focus_k={obs.focus_k}  dissonance_k={obs.dissonance_k}  "
          f"persist={obs.focus_persist_count}  window={obs.window_size}", flush=True)

    n_ticks = 300
    ev = {"focus": 0, "dissonance": 0, "recall": 0}
    _o = rt._emit_event
    def _c(k, p):
        if k == "wave_event":
            ek = (p or {}).get("event_kind", "")
            if ek in ev:
                ev[ek] += 1
        return _o(k, p)
    rt._emit_event = _c

    import numpy as np
    coh = []
    for _ in range(n_ticks):
        rt.tick(1)
        coh.append(float(rt.substrate.belief_core.coherence()))

    print(f"\n   field coherence: mean={np.mean(coh):.3f}  std={np.std(coh):.3f}  "
          f"range[{min(coh):.2f}, {max(coh):.2f}]")
    print(f"   events / {n_ticks} ticks:  focus={ev['focus']}  "
          f"dissonance={ev['dissonance']}  recall={ev['recall']}")
    print("\n=== verdict ===")
    fok = ev["focus"] > 0
    dok = 0 < ev["dissonance"] < n_ticks // 3          # punctuated, not a storm (<~33%)
    print(f"   focus fires now (was 0 live): {ev['focus']}   {'PASS' if fok else '**FAIL**'}")
    print(f"   dissonance punctuated (was 71/300 storm): {ev['dissonance']}   "
          f"{'PASS' if dok else '**still high / silent**'}")
    print("   → focus/dissonance read what the belief field HOLDS, substrate-relative"
          if fok else "   → focus silent — the field holds nothing, or it never stands out of its own baseline")


if __name__ == "__main__":
    main()
