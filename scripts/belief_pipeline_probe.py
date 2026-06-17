"""belief_pipeline_probe — END-TO-END: does the wave-neocortex pipeline actually run in the substrate?
Not the organ in a vacuum (belief_core_probe did that) — the WIRING: graph nodes mature in REM
consolidation → crystallise into belief_core → the consistency line reads a real causal signal.

  1. Plant the дождь→мокро→сапоги→сухо chain as graph nodes (real embeddings) + caused_by edges, at a
     shared phase signature, with replay_touches one short of maturity.
  2. Add a phase_memory snapshot at that signature, run wave_replay.replay(belief_core=...) → consolidation
     bumps the nodes to maturity → they crystallise into the wave neocortex.
  3. Verify belief_core filled, and surprise(дождь→мокро, learned) < surprise(дождь→сухо, violation) —
     the honest consistency signal that replaced the disproven cross_time_surprise.

Run:  BADDLE_TEXT_ENCODER=api python scripts/belief_pipeline_probe.py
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

CHAIN = [
    ("дождь", "на улице начался сильный дождь"),
    ("мокро", "из-за дождя земля стала совсем мокрой"),
    ("сапоги", "поэтому я надел резиновые сапоги"),
    ("сухо", "благодаря сапогам ноги остались сухими"),
]


def main() -> None:
    from api.runtime import Runtime
    from core.wave_replay import replay, BELIEF_MATURITY

    rt = Runtime(auto_load=False)
    g = rt.graph
    bc = rt.substrate.belief_core
    felt = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])     # shared phase signature → all chain nodes resonate

    ids = []
    for _, t in CHAIN:
        nid = g.add_node(t, node_type="user_message", topic="chat", phases=felt)
        node = g.get_node(nid)
        node.replay_touches = BELIEF_MATURITY - 1            # one consolidation short of maturity
        ids.append(nid)
    for a, b in zip(ids, ids[1:]):
        g.add_edge(a, b, "caused_by")
    embs = {k: np.asarray(g.get_node(nid).embedding, dtype=float) for (k, _), nid in zip(CHAIN, ids)}
    have_emb = all(e is not None and e.size for e in embs.values())
    print(f"\n  graph: {len(ids)} chain nodes, embeddings present={have_emb}, replay_touches={BELIEF_MATURITY-1}")

    rt.substrate.phase_memory.add(phases=felt, ts=0.0, context={"text": "дождь-сцена"})

    state = rt.loop.state
    print(f"\n  consolidation rounds (scaffold→atrophy: taught falls, atrophied rises as the wave learns):")
    print(f"   {'round':>6} {'matured':>8} {'taught':>7} {'atrophied':>10}")
    for r in range(1, 7):
        summ = replay(state, rt.substrate.phase_dynamics, rt.substrate.phase_memory,
                      graph=g, belief_core=bc, n_replays=6, replay_ticks=5)
        print(f"   {r:>6} {summ['belief_matured']:>8} {summ['belief_edges_taught']:>7} "
              f"{summ['belief_edges_atrophied']:>10}", flush=True)

    print(f"\n  belief_core after consolidation: {bc.n_nodes} nodes planted")
    if bc.n_nodes == 0:
        print("  → nothing crystallised (check embeddings / resonance). FAIL")
        return

    nxt, _ = bc.predict(bc._project(embs["дождь"]))
    print(f"  predict(дождь) → {nxt}   [learned next = мокро]")
    s_learned = bc.surprise_embed(embs["дождь"], embs["мокро"])
    s_violate = bc.surprise_embed(embs["дождь"], embs["сухо"])
    print(f"  surprise(дождь→мокро, learned)   = {s_learned:.3f}")
    print(f"  surprise(дождь→сухо,  violation) = {s_violate:.3f}")
    print(f"  separation (violation − learned) = {s_violate - s_learned:+.3f}")

    print("\n=== verdict ===")
    ok = bc.n_nodes >= 2 and (s_violate - s_learned) > 0.0
    print(f"   pipeline {'OK' if ok else 'WEAK'}: nodes crystallised via REM consolidation AND the")
    print("   consistency signal separates a learned transition from a violation — wired end-to-end.")


if __name__ == "__main__":
    main()
