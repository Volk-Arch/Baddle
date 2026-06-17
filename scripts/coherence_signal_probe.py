"""coherence_signal_probe — which signal is a clean «does this input FIT» (coherence), independent
of memory size? (Igor 2026-06-17: the brain reconciles in TIME and MEANING «любой ценой»; a question
is what it can't reconcile.) semantic familiarity (is there a match in the graph) fails — empty→open
all (young floods), full→closed all (adult mute). We need a prediction-error that works at any age.

Measures, per reply, the RAW candidate signals (not bools) on YOUNG and ADULT:
  · thread_surprise  — 1−cos(input, running embedder thread-EMA): does it fit the FLOW (local meaning)
  · cortical_drop    — cortical coherence fall after the input enters the field: did it disrupt «what's
                       in mind» (form+RAG context settle)
  · familiarity_gap  — bar−top of graph cosine (the OLD semantic signal): shown to confirm it tracks
                       age, not topic difficulty

Ideal: a signal LOW on simple continuations, HIGH on jumps/incongruous — in BOTH young and adult.

Run young:  BADDLE_CADENCE_YOUNG=1 BADDLE_TEXT_ENCODER=char python scripts/coherence_signal_probe.py
Run adult:  BADDLE_DATA_PATH=data/v2/_self_scratch.json BADDLE_TEXT_ENCODER=api \
            python scripts/coherence_signal_probe.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import faulthandler
faulthandler.dump_traceback_later(90, exit=True)

REPLIES = [
    ("сегодня я дебажил волновой механизм субстрата", "thread"),
    ("когерентность не достигала фокуса никак", "cont"),
    ("оказалось таймвейвы мешали её считать", "cont"),
    ("кстати ты любишь кофе по утрам", "JUMP"),
    ("а какая сегодня погода на улице", "JUMP"),
    ("весной обычно довольно тепло и ясно", "cont"),
    ("деревья весной начинают цвести", "cont"),
    ("люблю запах цветущей сирени", "cont"),
    ("слушай сколько будет дважды два", "JUMP"),
    ("четыре это просто и понятно", "cont"),
]


def main() -> None:
    import numpy as np
    from api.runtime import Runtime

    young = os.environ.get("BADDLE_CADENCE_YOUNG") == "1"
    if young:
        print("YOUNG (empty graph, real encoder)…", flush=True)
        rt = Runtime(auto_load=False)   # encoder from env (api) — age = memory size, encoder = meaning
    else:
        print("ADULT (_self_scratch)…", flush=True)
        os.environ.setdefault("BADDLE_DATA_PATH", os.path.join("data", "v2", "_self_scratch.json"))
        rt = Runtime(auto_load=True)
    print(f"graph={len(rt.graph.nodes)}\n", flush=True)

    from process.open_question import _input_is_open  # for contrast (familiarity)
    from core.phase_memory import adaptive_resonance_threshold, _ADAPTIVE_MIN_SAMPLES

    def familiarity_gap(text):
        """bar − top of graph cosine: >0 means «nothing stands out» (open by the OLD signal)."""
        try:
            emb = rt.text_encoder.encode(text)
            hits = rt.graph.retrieve_similar(emb, top_k=24, min_similarity=0.0, scope="graph",
                                             exclude_types={"baddle_response", "wave_response"})
            sims = [float(s) for nid, s in hits
                    if (rt.graph.get_node(nid).text or "").strip() != text.strip()]
            if len(sims) <= _ADAPTIVE_MIN_SAMPLES:
                return 1.0
            return float(adaptive_resonance_threshold(np.asarray(sims[1:])) - sims[0])
        except Exception:
            return 0.0

    thread = None
    cr = rt.substrate.cortical_resonator
    ps, pe = rt.CORTICAL_PHONEMIC_SLOTS
    print(f"   {'reply':<42}{'type':<6}{'thread_surp':>12}{'cort_drop':>11}{'famil_gap':>11}")
    rows = []
    for text, kind in REPLIES:
        # thread surprise (flow / local-meaning fit)
        emb = np.asarray(rt.text_encoder.encode(text), dtype=float)
        emb = emb / (float(np.linalg.norm(emb)) or 1.0)
        if thread is None:
            t_surp = 0.0
        else:
            t_surp = 1.0 - float(emb @ thread)
        thread = emb if thread is None else (0.5 * thread + 0.5 * emb)
        thread = thread / (float(np.linalg.norm(thread)) or 1.0)

        # cortical coherence drop after the input enters the phonemic field
        coh_before = float(cr.coherence())
        try:
            ph = np.asarray(rt._cortical_text_adapter.encode(text), dtype=float) % (2 * np.pi)
            rt._set_cortical_input_slot(ps, pe, phases=ph)
        except Exception:
            pass
        post = []
        for _ in range(3):
            rt.tick(1)
            post.append(float(cr.coherence()))
        cort_drop = coh_before - min(post)

        fam = familiarity_gap(text)
        rows.append((kind, t_surp, cort_drop, fam))
        print(f"   {text[:40]:<42}{kind:<6}{t_surp:>12.3f}{cort_drop:>11.3f}{fam:>11.3f}")

    def split(idx):
        jump = [r[idx] for r in rows if r[0] == "JUMP"]
        cont = [r[idx] for r in rows if r[0] == "cont"]
        return (sum(jump) / max(1, len(jump))), (sum(cont) / max(1, len(cont)))

    print("\n=== separation (mean on JUMP vs CONT — want JUMP ≫ CONT) ===")
    for name, idx in [("thread_surprise", 1), ("cortical_drop", 2), ("familiarity_gap", 3)]:
        j, c = split(idx)
        sep = j - c
        print(f"   {name:<16} JUMP={j:+.3f}  CONT={c:+.3f}  Δ={sep:+.3f}  "
              f"{'← separates' if sep > 0.02 else '← flat / inverted'}")


if __name__ == "__main__":
    main()
