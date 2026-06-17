"""belief_core_probe — does the wave neocortex (core/belief_core.BeliefCore) work on REAL embeddings?

The prototype (wave_graph_probe) used RANDOM orthogonal patterns. Real concepts are NOT orthogonal —
«дождь» and «мокро» are semantically close → correlated phase patterns → the attractors could interfere
(recognition confuses neighbours, capacity drops). This is the make-or-break test before wiring into the
runtime: plant the real дождь→мокро→сапоги→сухо chain (embeddings → N phases), then check

  1. RECOGNITION — a noisy concept settles back onto ITSELF, not a neighbour.
  2. DISTINGUISHABILITY — semantically-close concepts (дождь/мокро) still land on distinct attractors.
  3. CAUSAL EDGE — predict(дождь) → мокро (the learned next step); a violation дождь→сухо (no direct
     edge) surprises MORE than the learned дождь→мокро. THIS is the signal cross_time_surprise couldn't give.

Run:  BADDLE_TEXT_ENCODER=api python scripts/belief_core_probe.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("BADDLE_TEXT_ENCODER", "api")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import faulthandler
faulthandler.dump_traceback_later(300, exit=True)

import numpy as np

N = 256
CHAIN = [
    ("дождь", "на улице начался сильный дождь"),
    ("мокро", "из-за дождя земля стала совсем мокрой"),
    ("сапоги", "поэтому я надел резиновые сапоги"),
    ("сухо", "благодаря сапогам ноги остались сухими"),
]


def main() -> None:
    from api.runtime import Runtime
    from core.belief_core import BeliefCore, TWO_PI

    rt = Runtime(auto_load=False)
    enc = rt.text_encoder
    dim = len(np.asarray(enc.encode("проба"), dtype=float))
    R = np.random.default_rng(1).standard_normal((N, dim))                  # fixed embedding→N projection

    def to_phases(text: str) -> np.ndarray:
        e = np.asarray(enc.encode(text), dtype=float)
        e = e / (np.linalg.norm(e) + 1e-9)                                 # unit norm → R@e ~ N(0,1)
        return (np.tanh(R @ e) + 1.0) * np.pi                              # [0, 2π], tanh spans the range

    phases = {k: to_phases(t) for k, t in CHAIN}
    keys = [k for k, _ in CHAIN]

    core = BeliefCore(n_units=N, gain=0.1)
    for k in keys:
        core.plant_node(k, phases[k])
    # causal edges along the lived chain
    for a, b in zip(keys, keys[1:]):
        core.plant_edge(phases[a], phases[b], weight=1.0)

    print(f"\nBeliefCore N={N}, {core.n_nodes} nodes planted, edges дождь→мокро→сапоги→сухо\n")

    # 1. RECOGNITION
    print("  1. RECOGNITION — concept + noise(σ=1.0) settles onto:")
    rng = np.random.default_rng(3)
    rec_ok = True
    for k in keys:
        noisy = (phases[k] + rng.normal(0, 1.0, N)) % TWO_PI
        got, score = core.recognize(noisy)
        flag = "✓" if got == k else "✗"
        print(f"     {k:>7} + noise → {got:>7} ({score:+.3f}) {flag}")
        rec_ok = rec_ok and got == k

    # 2. DISTINGUISHABILITY — raw cross-overlap of the planted patterns (real embeddings ARE correlated)
    print("\n  2. DISTINGUISHABILITY — pairwise overlap of planted patterns (lower = more distinct):")
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            o = float(np.cos(phases[keys[i]] - phases[keys[j]]).mean())
            print(f"     {keys[i]:>7} · {keys[j]:<7} {o:+.3f}")

    # 3. CAUSAL EDGE — horizon-invariant predict/surprise (first attractor reached after the start).
    print("\n  3. CAUSAL EDGE — predict(дождь) & surprise(learned дождь→мокро vs violation дождь→сухо):")
    nxt, sc = core.predict(phases["дождь"])
    sl = core.surprise(phases["дождь"], phases["мокро"])
    sv = core.surprise(phases["дождь"], phases["сухо"])
    print(f"     predict(дождь) → {nxt} ({sc:+.3f})   [learned next = мокро]")
    print(f"     surprise(дождь→мокро, learned)   = {sl:.3f}")
    print(f"     surprise(дождь→сухо,  violation) = {sv:.3f}")
    print(f"     separation (violation − learned) = {sv - sl:+.3f}")

    print("\n=== verdict ===")
    print(f"   recognition {'OK' if rec_ok else 'FAIL'}; distinct if real-embedding overlaps stay modest;")
    print("   causal works if predict(дождь)=мокро AND violation surprises more than the learned step.")
    print("   → if it holds on REAL embeddings, the organ is ready to wire (graph teaches → core learns).")


if __name__ == "__main__":
    main()
