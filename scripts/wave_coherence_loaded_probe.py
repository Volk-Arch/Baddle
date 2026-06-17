"""wave_coherence_loaded_probe — is idle low-coherence a real root, or an artifact of an EMPTY
substrate? (step 3, check 2). Loads the trained _self_scratch profile (~2563 nodes, learned
couplings) and measures, on idle ticks, whether the wave SETTLES (coherence rises, reaches the
focus threshold) — vs the empty char profile where coherence floated [0.01, 0.68] and never focused.

LLM is gated OFF (`_llm_active=False`) so the tick runs PURE WAVE physics (Generator + wave_observer
+ phase memory) with no network encode — we measure the wave's own settling, not the oracle.

If a loaded substrate SETTLES (coherence climbs, focus fires) → low idle-coherence was the empty-
profile artifact, and explore-override is high only because there's no learned landscape to fall
into. If it STAYS low even loaded → the wave genuinely doesn't settle at rest, and that (not the
threshold) is the storm's root.

Run:  BADDLE_DATA_PATH=data/v2/_self_scratch.json BADDLE_TEXT_ENCODER=api \
      python scripts/wave_coherence_loaded_probe.py
"""
from __future__ import annotations

import os
import sys

# Point auto_load at the trained corpus (same as dialogue_regression).
os.environ.setdefault("BADDLE_DATA_PATH", os.path.join("data", "v2", "_self_scratch.json"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def main() -> None:
    import numpy as np
    from api.runtime import Runtime
    from process.autonomic import (
        _urge_idea_pool, _urge_wave_search, _urge_scout, _action_threshold,
        _coherence, _satiation,
    )

    print("loading _self_scratch (81MB, ~2563 nodes)… ", flush=True)
    rt = Runtime(auto_load=True)
    rt._llm_active = lambda: False          # PURE WAVE — no LLM, no network encode this tick
    rt._last_user_activity_ts = 0.0         # idle
    n_nodes = len(rt.graph.nodes)
    try:
        n_pm = len(rt.substrate.phase_memory)
    except Exception:
        n_pm = -1
    print(f"loaded: graph nodes={n_nodes}  phase_memory={n_pm}", flush=True)

    n_ticks = 150
    coh, focus_hits = [], 0
    da, sat_s, urge_explore, urge_elab, thr_s = [], [], [], [], []
    print(f"\n   {'tick':>4} {'DA':>6} {'sat':>5} {'coh':>6} {'urExplore':>10} "
          f"{'urElab':>7} {'thr':>6}")
    for i in range(1, n_ticks + 1):
        rt.tick(1)
        c = _coherence(rt)
        coh.append(c)
        if c > 0.85:
            focus_hits += 1
        da.append(float(rt.loop.state.chem[0]))
        sat_s.append(_satiation(rt))
        urge_explore.append(float(_urge_idea_pool(rt)))   # explore family (has the starvation override)
        urge_elab.append(float(_urge_wave_search(rt)))    # elaborate family (rises when coherent+sated)
        thr_s.append(float(_action_threshold(rt)))
        if i == 1 or i % 25 == 0:
            print(f"   {i:>4} {da[-1]:>6.3f} {sat_s[-1]:>5.2f} {c:>6.3f} "
                  f"{urge_explore[-1]:>10.3f} {urge_elab[-1]:>7.3f} {thr_s[-1]:>6.3f}")

    print("\n=== verdict ===")
    print(f"   coherence: mean={np.mean(coh):.3f}  range[{min(coh):.2f}, {max(coh):.2f}]  "
          f"focus(>0.85) hits={focus_hits}/{n_ticks}")
    print(f"   satiation: mean={np.mean(sat_s):.2f}   DA: mean={np.mean(da):.3f}")
    print(f"   urge explore(idea_pool) mean={np.mean(urge_explore):.3f}  "
          f"vs elaborate(wave_search) mean={np.mean(urge_elab):.3f}   threshold mean={np.mean(thr_s):.3f}")
    settled = np.mean(coh) > 0.5 or focus_hits > 0
    print("   → loaded substrate SETTLES better than empty → low idle-coherence was the artifact"
          if settled else
          "   → wave stays low-coherence even loaded → not-settling is the real root (Igor's «не сфокусировать»)")
    storms = np.mean(urge_explore) > np.mean(thr_s)
    print(f"   → explore urge {'still ABOVE' if storms else 'now BELOW'} threshold on a loaded profile")


if __name__ == "__main__":
    main()
