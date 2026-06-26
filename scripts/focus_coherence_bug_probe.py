"""focus_coherence_bug_probe — focus/dissonance moved onto the CORTICAL field, substrate-relative.

The bug (now fixed): coherence for focus/dissonance was computed over body+timewaves — three
different-period clocks, always scattered → R buried under a magic 0.85 floor → focus never fired
live (0/150), dissonance stormed off body pulsation (71/300). Fix (Igor 2026-06-17):
  · coherence_phases = cortical_resonator.phases — the 64-unit SEMANTIC field («has a thought
    settled»), the steadier wave (std 0.11 vs body 0.22; probe two_focuses_probe);
  · focus = coherence HOLDS kσ above its own recent mean for N ticks; dissonance = coherence
    COLLAPSES kσ below — substrate-relative, no magic floor (memory substrate_relative_threshold).

Runs the REAL observe over ticks and counts focus/dissonance/recall events: focus should FIRE now,
dissonance should be punctuated, not a storm.

Run:  BADDLE_TEXT_ENCODER=char python scripts/focus_coherence_bug_probe.py
      (optionally BADDLE_DATA_PATH=data/v2/_self_scratch.json … for the loaded profile)
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("BADDLE_TEXT_ENCODER", "char")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def main() -> None:
    from api.runtime import Runtime

    loaded = bool(os.environ.get("BADDLE_DATA_PATH"))
    print(f"loading {'_self_scratch' if loaded else 'empty char substrate'}…", flush=True)
    rt = Runtime(auto_load=loaded)
    rt._llm_active = lambda: False               # pure wave physics, no network
    rt._last_user_activity_ts = 0.0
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
    from core.phase_dynamics import kuramoto_order_parameter as R
    cort = []
    for _ in range(n_ticks):
        rt.tick(1)
        cort.append(float(rt.substrate.cortical_resonator.coherence()))

    print(f"\n   cortical coherence: mean={np.mean(cort):.3f}  std={np.std(cort):.3f}  "
          f"range[{min(cort):.2f}, {max(cort):.2f}]")
    print(f"   events / {n_ticks} ticks:  focus={ev['focus']}  "
          f"dissonance={ev['dissonance']}  recall={ev['recall']}")
    print("\n=== verdict ===")
    fok = ev["focus"] > 0
    dok = 0 < ev["dissonance"] < n_ticks // 3          # punctuated, not a storm (<~33%)
    print(f"   focus fires now (was 0 live): {ev['focus']}   {'PASS' if fok else '**FAIL**'}")
    print(f"   dissonance punctuated (was 71/300 storm): {ev['dissonance']}   "
          f"{'PASS' if dok else '**still high / silent**'}")
    print("   → focus/dissonance now read the cortical 'thought' wave, substrate-relative"
          if fok else "   → focus still silent — bump focus_k down or persist, or check cortical settles")


if __name__ == "__main__":
    main()
