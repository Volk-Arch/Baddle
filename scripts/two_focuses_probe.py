"""two_focuses_probe — there are TWO wave focuses, and the cognitive routing may read the WRONG one
(Igor 2026-06-17). Per memory `three coherences are NOT a dup`:
  · BODY Kuramoto — wave_observer over concat(body, timewaves): a physiological RHYTHM (breath/hr/
    typing + slow clocks). This is what `autonomic._coherence` reads to route explore↔elaborate.
  · CORTICAL — cortical_resonator.coherence(): Kuramoto over the 64-unit SEMANTIC field — «has a
    THOUGHT settled». This is what should say whether there's something to elaborate vs go explore.
  · (HRV — user physiology, irrelevant here.)

explore↔elaborate is about THOUGHTS, but it's currently gated by the BODY rhythm. In idle the body
ring is desynchronised (low R) → routing always reads «incoherent → explore» → the storm, regardless
of whether a thought has actually settled in cortex.

This probe runs idle on the loaded profile and logs, per tick: body-only R, body+timewaves R
(the current routing signal), and cortical R (+active) — to see which one carries a meaningful
«settled vs scattered» signal, and whether routing reads the wrong wave.

Run:  BADDLE_DATA_PATH=data/v2/_self_scratch.json BADDLE_TEXT_ENCODER=api \
      python scripts/two_focuses_probe.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("BADDLE_DATA_PATH", os.path.join("data", "v2", "_self_scratch.json"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def main() -> None:
    import numpy as np
    from api.runtime import Runtime
    from core.phase_dynamics import kuramoto_order_parameter as R

    print("loading _self_scratch… ", flush=True)
    rt = Runtime(auto_load=True)
    rt._llm_active = lambda: False
    rt._last_user_activity_ts = 0.0
    cr = rt.substrate.cortical_resonator
    print(f"loaded: graph={len(rt.graph.nodes)}  cortical n_units={cr.n_units}", flush=True)

    n_ticks = 150
    body_only, body_tw, cort, cort_act = [], [], [], []
    print(f"\n   {'tick':>4} {'R_body':>7} {'R_body+tw':>10} {'R_cortical':>11} {'R_cort_active':>13}")
    for i in range(1, n_ticks + 1):
        rt.tick(1)
        body = np.asarray(rt.loop.state.body, dtype=float)
        tw = np.asarray(rt.substrate.timewaves.phases(), dtype=float)
        body_only.append(R(body))
        body_tw.append(R(np.concatenate([body, tw])))
        try:
            cort.append(float(cr.coherence()))
            cort_act.append(float(cr.active_coherence()))
        except Exception:
            cort.append(float("nan")); cort_act.append(float("nan"))
        if i == 1 or i % 25 == 0:
            print(f"   {i:>4} {body_only[-1]:>7.3f} {body_tw[-1]:>10.3f} "
                  f"{cort[-1]:>11.3f} {cort_act[-1]:>13.3f}")

    def stat(x):
        a = np.asarray(x, dtype=float)
        a = a[np.isfinite(a)]
        if a.size == 0:
            return (float("nan"),) * 3
        return float(np.mean(a)), float(np.std(a)), float(np.max(a))

    print("\n=== verdict ===")
    for name, series in [("body only", body_only), ("body+timewaves (ROUTING signal now)", body_tw),
                         ("cortical (thought focus)", cort), ("cortical active", cort_act)]:
        m, s, mx = stat(series)
        print(f"   {name:<38} mean={m:.3f}  std={s:.3f}  max={mx:.3f}")
    cm = stat(cort)[0]; bm = stat(body_tw)[0]
    print(f"\n   routing reads body+tw (mean {bm:.3f}); thought focus is cortical (mean {cm:.3f}).")
    print("   → if cortical is the steadier/meaningful 'settled' signal, explore↔elaborate should "
          "read CORTICAL, not the body rhythm")


if __name__ == "__main__":
    main()
