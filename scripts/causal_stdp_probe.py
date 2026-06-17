"""causal_stdp_probe — WHY cross-time STDP doesn't accumulate causality (W flat, separation noise).
Two suspects: (1) homeostatic `_normalize_rows` (L2→1) holds W (Hebb «чаще→сильнее» can't grow the
absolute), (2) ring `locality_mask` bars distant semantic units from linking. Isolate them: feed the
same cause→effect chain on semantic units under 4 cortical configs, measure final separation
(violation − consistent) + W growth. Whichever config makes W GROW and separation go POSITIVE names
the blocker (Igor 2026-06-17, «чаще→сильнее» must accumulate).

Run:  BADDLE_TEXT_ENCODER=api python scripts/causal_stdp_probe.py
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

CHAIN = ["на улице начался сильный дождь", "из-за дождя земля стала совсем мокрой",
         "поэтому я надел резиновые сапоги", "благодаря сапогам ноги остались сухими"]
CONSISTENT = ("на улице начался сильный дождь", "из-за дождя земля стала совсем мокрой")
VIOLATION = ("на улице начался сильный дождь", "от дождя сразу стало сухо и пыльно")
N_REPEAT = 15


def run(label, normalize, locality):
    import numpy as np
    from api.runtime import Runtime
    from adapters.phase_rag import RAG_DIM, encode_retrieved

    rt = Runtime(auto_load=False)
    cr = rt.substrate.cortical_resonator
    if not normalize:
        cr._normalize_rows = lambda: None                       # disable homeostatic row-norm
    if not locality:
        m = np.ones((cr.n_units, cr.n_units)); np.fill_diagonal(m, 0.0)
        cr.locality_mask = m                                    # all-to-all (no ring restriction)
    pps, ppe = rt.CORTICAL_PHONEMIC_SLOTS
    rps, rpe = rt.CORTICAL_RAG_SLOTS

    def feed(text, grow=True):
        emb = rt.text_encoder.encode(text)
        try:
            retrieved = rt.graph.retrieve_similar(
                emb, top_k=max(RAG_DIM, 8), min_similarity=0.4, scope="graph",
                exclude_types={"baddle_response", "wave_response"})
            rt._set_cortical_input_slot(rps, rpe, phases=np.asarray(
                encode_retrieved(retrieved[:RAG_DIM], n_channels=RAG_DIM), float) % (2 * np.pi))
        except Exception:
            pass
        rt._set_cortical_input_slot(pps, ppe, phases=np.asarray(
            rt._cortical_text_adapter.encode(text), float) % (2 * np.pi))
        try:
            rt._set_cortical_input_slot(*rt.CORTICAL_SEMANTIC_SLOTS, phases=np.asarray(
                rt._cortical_semantic_adapter.encode(text, rt.text_encoder), float) % (2 * np.pi))
        except Exception:
            pass
        rt.tick(1)
        if grow:
            try:
                rt.graph.add_node(text, node_type="user_message", topic="chat")
            except Exception:
                pass
        return float(cr.cross_time_surprise())

    for _ in range(5):
        rt.tick(1)
    w0 = float(np.abs(cr.W_internal).mean())
    for _ in range(N_REPEAT):
        for line in CHAIN:
            feed(line, grow=True)
    w1 = float(np.abs(cr.W_internal).mean())
    feed(CONSISTENT[0], grow=False); sc = feed(CONSISTENT[1], grow=False)
    feed(VIOLATION[0], grow=False); sv = feed(VIOLATION[1], grow=False)
    print(f"   {label:<16} separation(v−c)={sv - sc:+.3f}   W|w| {w0:.4f}→{w1:.4f} (Δ{w1 - w0:+.4f})",
          flush=True)
    return sv - sc, w1 - w0


def main() -> None:
    print("isolating the cross-time STDP accumulation blocker (causal: violation should surprise MORE)\n")
    run("baseline", normalize=True, locality=True)
    run("no_norm", normalize=False, locality=True)
    run("no_locality", normalize=True, locality=False)
    run("no_both", normalize=False, locality=False)
    print("\n=== verdict ===")
    print("   → the config with W growing AND separation positive names the blocker:")
    print("     no_norm helps → homeostatic norm stole the accumulation; no_locality helps → ring")
    print("     mask barred distant semantic links; no_both → both.")


if __name__ == "__main__":
    main()
