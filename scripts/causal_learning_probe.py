"""causal_learning_probe — does the WAVE itself learn causality through experience (Hebb: «чем чаще
одно следует за другим, тем сильнее связь»)? Igor 2026-06-17 — the human predictor: a transition
lived often enough becomes a PREDICTION, and its violation surprises.

Feeds a cause→effect chain (дождь→мокро→сапоги→сухо) MANY times with the RAG slots LIVE (meaning
context, not just phonemic form), so cross-time STDP is fed MEANING transitions. Every few repeats it
probes: does the learned step (дождь→мокро) surprise LESS than a violation (дождь→сухо)? If the
SEPARATION grows with repetition, the wave is learning causality on its own — no LLM, no graph-edge
read; just Hebb over time. This is the «2 предложения → третье» test in continuous form.

Run:  BADDLE_TEXT_ENCODER=api python scripts/causal_learning_probe.py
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
faulthandler.dump_traceback_later(600, exit=True)

CHAIN = [
    "на улице начался сильный дождь",
    "из-за дождя земля стала совсем мокрой",
    "поэтому я надел резиновые сапоги",
    "благодаря сапогам ноги остались сухими",
]
CONSISTENT = ("на улице начался сильный дождь", "из-за дождя земля стала совсем мокрой")  # A→B (learned)
VIOLATION = ("на улице начался сильный дождь", "от дождя сразу стало сухо и пыльно")       # A→X (violates)
N_REPEAT = 30


def main() -> None:
    import numpy as np
    from api.runtime import Runtime
    from adapters.phase_rag import RAG_DIM, encode_retrieved

    print("young substrate (clean STDP), RAG live…", flush=True)
    rt = Runtime(auto_load=False)
    cr = rt.substrate.cortical_resonator
    pps, ppe = rt.CORTICAL_PHONEMIC_SLOTS
    rps, rpe = rt.CORTICAL_RAG_SLOTS

    def feed(text, grow=True):
        emb = rt.text_encoder.encode(text)
        try:
            retrieved = rt.graph.retrieve_similar(
                emb, top_k=max(RAG_DIM, 8), min_similarity=0.4, scope="graph",
                exclude_types={"baddle_response", "wave_response"})
            rag = encode_retrieved(retrieved[:RAG_DIM], n_channels=RAG_DIM)
            rt._set_cortical_input_slot(rps, rpe, phases=np.asarray(rag, dtype=float) % (2 * np.pi))
        except Exception:
            pass
        ph = np.asarray(rt._cortical_text_adapter.encode(text), dtype=float) % (2 * np.pi)
        rt._set_cortical_input_slot(pps, ppe, phases=ph)
        try:                                             # MEANING channel (todo-32) — feed sense too
            sem = np.asarray(rt._cortical_semantic_adapter.encode(text, rt.text_encoder),
                             dtype=float) % (2 * np.pi)
            rt._set_cortical_input_slot(*rt.CORTICAL_SEMANTIC_SLOTS, phases=sem)
        except Exception:
            pass
        rt.tick(1)
        s = float(cr.cross_time_surprise())
        if grow:
            try:
                rt.graph.add_node(text, node_type="user_message", topic="chat")
            except Exception:
                pass
        return s

    for _ in range(5):
        rt.tick(1)

    def probe():
        feed(CONSISTENT[0], grow=False); sc = feed(CONSISTENT[1], grow=False)
        feed(VIOLATION[0], grow=False); sv = feed(VIOLATION[1], grow=False)
        return sc, sv

    print(f"\n   {'reps':>5} {'consistent':>11} {'violation':>10} {'separation(v−c)':>16} {'W|w|':>8}")
    for rep in range(1, N_REPEAT + 1):
        for line in CHAIN:
            feed(line, grow=True)
        if rep % 5 == 0:
            sc, sv = probe()
            w = float(np.abs(cr.W_internal).mean())
            print(f"   {rep:>5} {sc:>11.3f} {sv:>10.3f} {sv - sc:>16.3f} {w:>8.4f}", flush=True)

    print("\n=== verdict ===")
    print("   → if separation(v−c) GROWS positive with reps, the wave is learning causality from")
    print("     experience (Hebb), and a violation surprises more than the learned step — no LLM.")


if __name__ == "__main__":
    main()
