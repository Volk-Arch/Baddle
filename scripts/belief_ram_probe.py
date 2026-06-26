"""belief_ram_probe — the RAM model (Igor 2026-06-17): the oscillator is WORKING memory, the graph is
DISK. We DON'T keep everything in the wave at once — on a query, RAG loads the relevant nodes from the
graph into belief_core (the working window), the wave resonates / predicts on THAT, then the window
swaps out. «Подали волну → скатились в аттрактор.» Capacity stops mattering: we hold a working set, not
the whole store.

Proves the cycle on a real graph (chain + distractors):
  1. LOAD — query → RAG retrieve top-K → plant nodes + their causal edges into a fresh belief_core.
  2. RESONATE — recognize(дождь)→дождь; predict→мокро; surprise(дождь→мокро) < surprise(дождь→сухо), λ=1.
  3. WIDTH — a WIDE window (K large — Igor: don't trim, swap less often) still carries causality.
  4. SWAP — reset, load a different context, the window is now about something else.

Run:  BADDLE_TEXT_ENCODER=api python scripts/belief_ram_probe.py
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
DISTRACTORS = [
    "я люблю пить кофе по утрам", "вчера посмотрел хороший фильм", "столица Франции — Париж",
    "мой друг играет на гитаре", "программирование требует терпения", "кошки спят по 16 часов",
    "осенью листья желтеют", "математика — язык вселенной", "он купил новую машину",
    "музыка помогает сосредоточиться", "горы зимой особенно красивы", "чай бывает чёрный и зелёный",
]


def main() -> None:
    from api.runtime import Runtime
    from core.belief_core import BeliefCore

    rt = Runtime(auto_load=False)
    g = rt.graph
    # DISK: write the whole store — chain (with causal edges) + unrelated distractors.
    chain_ids = [g.add_node(t, node_type="user_message", topic="chat") for _, t in CHAIN]
    for a, b in zip(chain_ids, chain_ids[1:]):
        g.add_edge(a, b, "caused_by")
    for t in DISTRACTORS:
        g.add_node(t, node_type="user_message", topic="chat")
    print(f"\n  graph (disk): {len(g.nodes)} nodes total ({len(chain_ids)} chain + {len(DISTRACTORS)} distractors)")

    emb = {k: np.asarray(g.get_node(nid).embedding, dtype=float) for (k, _), nid in zip(CHAIN, chain_ids)}

    def load_window(core, query_text, k):
        """RAM load: RAG top-K from the graph → plant nodes + causal edges among them."""
        q = rt.text_encoder.encode(query_text)
        hits = g.retrieve_similar(q, top_k=k, min_similarity=0.0, scope="graph")
        loaded = set()
        for nid, _sim in hits:
            node = g.get_node(nid)
            if node is not None and node.embedding:
                core.plant_belief(str(nid), node.embedding)
                loaded.add(nid)
        edges = 0
        for rel in ("caused_by", "followed_by"):
            for a, b in g.get_edges(rel):
                if a in loaded and b in loaded:
                    core.plant_relation(g.get_node(a).embedding, g.get_node(b).embedding)
                    edges += 1
        return len(loaded), edges

    def measure(core):
        rec, _ = core.recognize(core._project(emb["дождь"]))
        nxt, _ = core.predict(core._project(emb["дождь"]))
        sl = core.surprise_embed(emb["дождь"], emb["мокро"])      # λ=1 by default
        sv = core.surprise_embed(emb["дождь"], emb["сухо"])
        rain_id = str(chain_ids[0]); wet_id = str(chain_ids[1])
        return rec == rain_id, nxt == wet_id, sl, sv

    print(f"\n  {'window K':>9} {'loaded':>7} {'edges':>6} {'rec←дождь':>10} {'pred→мокро':>11} {'sep(v−l)':>10}")
    for k in (8, 50):                                            # narrow vs WIDE (don't trim) — both must work
        core = BeliefCore(n_units=256, gain=0.1)
        n, e = load_window(core, "на улице дождь и сыро", k)
        rec_ok, pred_ok, sl, sv = measure(core)
        print(f"  {k:>9} {n:>7} {e:>6} {str(rec_ok):>10} {str(pred_ok):>11} {sv - sl:>+10.3f}", flush=True)

    # SWAP: same oscillator, a different context loaded — the window is now about something else.
    core = BeliefCore(n_units=256, gain=0.1)
    load_window(core, "на улице дождь и сыро", 8)
    n_before = core.n_nodes
    core.reset()
    n_after_reset = core.n_nodes
    load_window(core, "люблю кофе и музыку", 8)
    swapped = core.recognize(core._project(emb["дождь"]))[1]     # rain should NOT dominate the coffee window
    print(f"\n  SWAP: window {n_before} nodes → reset {n_after_reset} → reloaded other context "
          f"({core.n_nodes} nodes); rain-overlap in coffee window = {swapped:+.3f} (low = swapped out)")

    print("\n=== verdict ===")
    print("   RAM cycle works if both K loaded the chain, pred→мокро, sep>0 (causality on the working")
    print("   window), AND a wide K still separates (no need to trim), AND reset+reload swaps context.")


if __name__ == "__main__":
    main()
