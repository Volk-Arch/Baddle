"""urge_threshold_probe — the storm's real root is the ACTION THRESHOLD, not idle-DA (step 3).

Findings to confirm, on real idle ticks (scout already cut from the registry):
  1. idle-DA is HEALTHY — chem[0] drifts to the autonomous circadian/felt baseline (∈[0.16,0.84],
     core/diffusion_dynamics.autonomous_baseline), not a bug. ~0.74 by day is normal «daytime DA».
  2. the magic threshold `_action_threshold = 0.3·(1.5−DA)` collapses at that NORMAL daytime DA
     (→~0.23), BELOW the steady background urge → some drive clears it EVERY tick = the storm.
  3. urge is a near-CONSTANT background (low variance), not salient spikes — so a SUBSTRATE-RELATIVE
     bar (the substrate's own recent top-urge mean+σ, per memory `substrate_relative_threshold`, no
     magic floor) would fire only on a real spike above that background → a natural rhythm, not a storm.

This validates the fix BEFORE coding it: count fires under the current magic threshold vs a simulated
substrate-relative one.

Run:  BADDLE_TEXT_ENCODER=char python scripts/urge_threshold_probe.py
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
    import numpy as np
    import process.autonomic as A
    from api.runtime import Runtime
    from adapters.text import CharTextEncoder
    from process.autonomic import (
        _urge_idea_pool, _urge_wave_search, _urge_analogy_bridge, _urge_reflect,
        _urge_time_recall, _urge_mood_recovery, _action_threshold,
    )

    rt = Runtime(auto_load=False)
    rt.text_encoder = CharTextEncoder(rt.char_encoder)
    rt.llm_gateway.chat = lambda *a, **k: "фоновая мысль"     # cheap, offline; we don't fire LLM here
    rt._llm_active = lambda: True
    rt._llm_busy = lambda: False
    A._DRIVES = None
    rt._last_user_activity_ts = 0.0                            # idle

    # The eligible LLM-cognition drives whose urges compete (the ones that storm).
    urge_fns = {
        "idea_pool": _urge_idea_pool, "wave_search": _urge_wave_search,
        "analogy": _urge_analogy_bridge, "reflect": _urge_reflect,
        "time_recall": _urge_time_recall, "mood_recovery": _urge_mood_recovery,
    }

    n_ticks = 200
    da, thr_series, top_series = [], [], []
    fires_magic = 0
    # substrate-relative running stats on the TOP urge (Welford-ish, simple EMA-free running moments).
    tops = []
    fires_rel = 0
    K = 1.0                                                    # mean + 1σ of own recent top-urge
    WARM = 20

    print(f"   {'tick':>4} {'DA':>6} {'top_urge':>9} {'drive':>11} {'magic_thr':>10} {'relbar':>7} {'fire?'}")
    for i in range(1, n_ticks + 1):
        rt.tick(1)
        urges = {k: float(fn(rt)) for k, fn in urge_fns.items()}
        top_name = max(urges, key=urges.get)
        top = urges[top_name]
        thr = float(_action_threshold(rt))
        da.append(float(rt.loop.state.chem[0]))
        thr_series.append(thr)
        top_series.append(top)

        fired_magic = top > thr
        fires_magic += int(fired_magic)

        relbar = float("nan")
        if len(tops) >= WARM:
            m = float(np.mean(tops)); s = float(np.std(tops))
            relbar = m + K * s
            fires_rel += int(top > relbar)
        tops.append(top)

        if i == 1 or i % 25 == 0:
            print(f"   {i:>4} {da[-1]:>6.3f} {top:>9.3f} {top_name:>11} {thr:>10.3f} "
                  f"{relbar:>7.3f} {'YES' if fired_magic else 'no'}")

    print("\n=== verdict ===")
    print(f"   DA settled at {np.mean(da[-50:]):.3f} (last 50) — the circadian/felt baseline, healthy")
    print(f"   top-urge: mean={np.mean(top_series):.3f}  std={np.std(top_series):.3f}  "
          f"(low std → steady BACKGROUND, not spikes)")
    print(f"   magic threshold: mean={np.mean(thr_series):.3f}  → fires {fires_magic}/{n_ticks} "
          f"({100*fires_magic//n_ticks}%)  ← the storm")
    rel_window = n_ticks - WARM
    print(f"   substrate-relative bar (mean+{K:.0f}σ): fires {fires_rel}/{rel_window} "
          f"({100*fires_rel//max(1,rel_window)}%)  ← only real spikes above own background")
    magic_rate = fires_magic / n_ticks
    rel_rate = fires_rel / max(1, rel_window)
    ok = rel_rate < 0.6 * magic_rate          # substrate-relative bar fires far less than the floor
    print(f"   → substrate-relative bar gives a RHYTHM ({rel_rate:.0%}) vs the magic floor's storm "
          f"({magic_rate:.0%}) — the gate now reads the oscillating cortical urge" if ok
          else "   → inconclusive — inspect the numbers")


if __name__ == "__main__":
    main()
