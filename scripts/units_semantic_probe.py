"""units_semantic_probe — are the cortical UNITS (the 64-unit field) semantic, or do they track form?

Igor 2026-06-17: cross-time STDP lives on W_internal (units↔units) = time + the units field. If that
field is SEMANTIC, then units+STDP is the «time + meaning» carrier in the WAVE (no graph, no LLM).
Test it isolated: meaning-pairs with DIFFERENT form (дождь/ливень, врач/доктор) vs form-pairs with
DIFFERENT meaning (кот/ток, лес/сел). Feed each word into cortex (phonemic + live RAG), read the
unit attractor signature; compare within-pair similarity. If MEANING-pairs land closer than
FORM-pairs, the units are semantic → the carrier is real, and the fix is to feed it more meaning.

Run:  BADDLE_DATA_PATH=data/v2/_self_scratch.json BADDLE_TEXT_ENCODER=api python scripts/units_semantic_probe.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("BADDLE_DATA_PATH", os.path.join("data", "v2", "_self_scratch.json"))
os.environ.setdefault("BADDLE_TEXT_ENCODER", "api")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import faulthandler
faulthandler.dump_traceback_later(300, exit=True)

MEANING_PAIRS = [("дождь", "ливень"), ("врач", "доктор"), ("машина", "автомобиль"), ("дом", "жилище")]
FORM_PAIRS = [("кот", "ток"), ("лес", "сел"), ("нос", "сон"), ("рост", "торс")]


def main() -> None:
    import numpy as np
    from api.runtime import Runtime
    from core.phase_memory import circular_similarity
    from adapters.phase_rag import RAG_DIM, encode_retrieved

    print("loading _self_scratch (RAG live)…", flush=True)
    rt = Runtime(auto_load=True)
    cr = rt.substrate.cortical_resonator
    pps, ppe = rt.CORTICAL_PHONEMIC_SLOTS
    rps, rpe = rt.CORTICAL_RAG_SLOTS

    def signature(word, settle=10, hold=6):
        for _ in range(settle):
            rt.tick(1)                                  # idle — let the field relax off the prev word
        for _ in range(hold):
            emb = rt.text_encoder.encode(word)
            try:
                retrieved = rt.graph.retrieve_similar(
                    emb, top_k=max(RAG_DIM, 8), min_similarity=0.4, scope="graph",
                    exclude_types={"baddle_response", "wave_response"})
                rag = encode_retrieved(retrieved[:RAG_DIM], n_channels=RAG_DIM)
                rt._set_cortical_input_slot(rps, rpe, phases=np.asarray(rag, float) % (2 * np.pi))
            except Exception:
                pass
            ph = np.asarray(rt._cortical_text_adapter.encode(word), float) % (2 * np.pi)
            rt._set_cortical_input_slot(pps, ppe, phases=ph)
            try:                                            # MEANING path (todo-32) — the new channel
                sem = np.asarray(rt._cortical_semantic_adapter.encode(word, rt.text_encoder), float) % (2 * np.pi)
                rt._set_cortical_input_slot(*rt.CORTICAL_SEMANTIC_SLOTS, phases=sem)
            except Exception:
                pass
            rt.tick(1)
        return cr.attractor_signature().copy()

    def pair_sim(a, b):
        return float(circular_similarity(signature(a), signature(b)))

    print(f"\n   {'pair':<26}{'units sim':>10}")
    sem = []
    for a, b in MEANING_PAIRS:
        s = pair_sim(a, b); sem.append(s)
        print(f"   meaning {a}/{b:<14}{s:>10.3f}")
    form = []
    for a, b in FORM_PAIRS:
        s = pair_sim(a, b); form.append(s)
        print(f"   form    {a}/{b:<14}{s:>10.3f}")

    import numpy as np
    ms, fs = float(np.mean(sem)), float(np.mean(form))
    print("\n=== verdict ===")
    print(f"   meaning-pairs units sim: {ms:.3f}   form-pairs units sim: {fs:.3f}   Δ={ms - fs:+.3f}")
    print("   → units are SEMANTIC (carrier is real — feed it more meaning)" if ms > fs + 0.03
          else "   → units track FORM more than meaning (input is phonemic-dominated)")


if __name__ == "__main__":
    main()
