"""consistency_probe — does cross-time STDP read as CONSISTENCY (causal), cleaner than similarity?

Wakes the dormant cross-time STDP: cortical_resonator.input_consistency(channels) = how much an
input ALIGNS with the field's LEARNED cross-time dynamics (W_internal «j's prev → i's now»), i.e.
«does this fit what the substrate has learned follows» — predictive-coding consistency, NOT embedder
cosine. Expectation: HIGH on continuations (input confirms the learned flow), LOW/negative on jumps
(input contradicts it). Contrasted with thread_surprise (similarity) which only weakly separated.

Run adult:  BADDLE_DATA_PATH=data/v2/_self_scratch.json BADDLE_TEXT_ENCODER=api \
            python scripts/consistency_probe.py
Run young:  BADDLE_CADENCE_YOUNG=1 BADDLE_TEXT_ENCODER=api python scripts/consistency_probe.py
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
faulthandler.dump_traceback_later(120, exit=True)

REPLIES = [
    ("сегодня я дебажил волновой механизм субстрата", "thread"),
    ("когерентность не достигала фокуса никак", "cont"),
    ("оказалось таймвейвы мешали её считать", "cont"),
    ("надо считать её по кортикальному полю", "cont"),
    ("кстати ты любишь кофе по утрам", "JUMP"),
    ("а какая сегодня погода на улице", "JUMP"),
    ("весной обычно довольно тепло и ясно", "cont"),
    ("деревья весной начинают цвести", "cont"),
    ("слушай сколько будет дважды два", "JUMP"),
    ("четыре это просто и понятно", "cont"),
]


def main() -> None:
    import numpy as np
    from api.runtime import Runtime

    young = os.environ.get("BADDLE_CADENCE_YOUNG") == "1"
    if young:
        print("YOUNG (empty graph)…", flush=True)
        rt = Runtime(auto_load=False)
    else:
        print("ADULT (_self_scratch)…", flush=True)
        os.environ.setdefault("BADDLE_DATA_PATH", os.path.join("data", "v2", "_self_scratch.json"))
        rt = Runtime(auto_load=True)
    print(f"graph={len(rt.graph.nodes)}\n", flush=True)

    cr = rt.substrate.cortical_resonator
    ps, pe = rt.CORTICAL_PHONEMIC_SLOTS
    for _ in range(5):
        rt.tick(1)                                   # settle the field + prime prev_phases

    thread = None
    rows = []
    print(f"   {'reply':<44}{'type':<6}{'xtime_surp':>12}{'thread_surp':>12}")
    for text, kind in REPLIES:
        prev = np.asarray(cr.phases, dtype=float).copy()       # field BEFORE the input

        # thread_surprise (similarity contrast)
        emb = np.asarray(rt.text_encoder.encode(text), dtype=float)
        emb = emb / (float(np.linalg.norm(emb)) or 1.0)
        t_surp = 0.0 if thread is None else 1.0 - float(emb @ thread)
        thread = emb if thread is None else (0.5 * thread + 0.5 * emb)
        thread = thread / (float(np.linalg.norm(thread)) or 1.0)

        # apply the input + tick, then read whether the transition FOLLOWED the learned cross-time model
        ph = np.asarray(rt._cortical_text_adapter.encode(text), dtype=float) % (2 * np.pi)
        rt._set_cortical_input_slot(ps, pe, phases=ph)
        rt.tick(1)
        surp = cr.cross_time_surprise(prev)
        rows.append((kind, surp, t_surp))
        print(f"   {text[:42]:<44}{kind:<6}{surp:>12.3f}{t_surp:>12.3f}")

    def split(idx):
        j = [r[idx] for r in rows if r[0] == "JUMP"]
        c = [r[idx] for r in rows if r[0] == "cont"]
        return sum(j) / max(1, len(j)), sum(c) / max(1, len(c))

    print("\n=== separation ===")
    cj, cc = split(1)
    print(f"   xtime_surprise JUMP={cj:+.3f}  CONT={cc:+.3f}  Δ(JUMP−CONT)={cj - cc:+.3f}  "
          f"{'← JUMP more surprising (causal works)' if cj - cc > 0.05 else '← weak/flat (STDP undernourished?)'}")
    sj, sc = split(2)
    print(f"   thread_surp    JUMP={sj:+.3f}  CONT={sc:+.3f}  Δ(JUMP−CONT)={sj - sc:+.3f}  (similarity)")


if __name__ == "__main__":
    main()
