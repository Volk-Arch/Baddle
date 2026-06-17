"""causal_dialogue — feed the substrate a REFERENCE cause→effect dialogue, growing cross-time STDP
with STRUCTURED causal transitions (not random ingestion), then test the causal consistency line.

The causal line (cortical_resonator.cross_time_surprise, woken in todo-32) reads cross-time STDP
«prev → now» — but STDP must be FED by lived experience, not ingestion. This builds that experience
on purpose: a short cause→effect chain (дождь → мокро → сапоги → сухо) repeated so STDP learns the
transitions, then two probes:
  · CONSISTENT  — a continuation that FOLLOWS the learned causality → low cross-time surprise, no Q;
  · INCONSISTENT — a violation of it (дождь → сразу сухо) → high surprise → a consistency question.

If, after learning, INCONSISTENT surprises MORE than CONSISTENT (and trips maybe_note_gap with
gap_kind='consistency'), the causal line works when fed causal experience — proof + reference.

Run:  BADDLE_TEXT_ENCODER=api python scripts/causal_dialogue.py        (young, clean STDP)
      BADDLE_DATA_PATH=data/v2/_self_scratch.json BADDLE_TEXT_ENCODER=api python scripts/causal_dialogue.py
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
faulthandler.dump_traceback_later(200, exit=True)

# Reference cause→effect chain — each line is the CONSEQUENCE of the previous one.
LEARN_CHAIN = [
    "на улице начался сильный холодный дождь",
    "поэтому земля и трава стали совсем мокрыми",
    "из-за этого я надел высокие резиновые сапоги",
    "и поэтому ноги остались сухими и тёплыми",
]
N_REPEAT = 10
TEST_CONSISTENT = "снова пошёл дождь и всё вокруг промокло"        # follows дождь→мокро
TEST_INCONSISTENT = "пошёл дождь и сразу стало сухо и пыльно"      # violates дождь→мокро


def main() -> None:
    import numpy as np
    from api.runtime import Runtime
    from process.open_question import maybe_note_gap

    loaded = bool(os.environ.get("BADDLE_DATA_PATH"))
    print(f"{'ADULT _self_scratch' if loaded else 'YOUNG (clean STDP)'}…", flush=True)
    rt = Runtime(auto_load=loaded)
    cr = rt.substrate.cortical_resonator
    ps, pe = rt.CORTICAL_PHONEMIC_SLOTS

    def feed(text):
        ph = np.asarray(rt._cortical_text_adapter.encode(text), dtype=float) % (2 * np.pi)
        rt._set_cortical_input_slot(ps, pe, phases=ph)
        rt.tick(1)
        return float(cr.cross_time_surprise())

    for _ in range(5):
        rt.tick(1)

    # ── LEARN — repeat the causal chain so cross-time STDP encodes the transitions ──
    print(f"\nfeeding the cause→effect chain ×{N_REPEAT} (STDP learns the transitions)…")
    first_pass, last_pass = [], []
    w0 = float(np.abs(cr.W_internal).mean())
    for rep in range(N_REPEAT):
        for line in LEARN_CHAIN:
            s = feed(line)
            if rep == 0:
                first_pass.append(s)
            if rep == N_REPEAT - 1:
                last_pass.append(s)
    w1 = float(np.abs(cr.W_internal).mean())
    print(f"   cross-time surprise on the chain: first pass {np.mean(first_pass):.3f} "
          f"→ last pass {np.mean(last_pass):.3f}  (should DROP as it's learned)")
    print(f"   W_internal mean|w|: {w0:.4f} → {w1:.4f}")

    # ── TEST — consistent continuation vs causal violation ──
    print("\n=== test ===")
    sc = feed(TEST_CONSISTENT)
    gc = maybe_note_gap(rt, TEST_CONSISTENT)
    kc = (rt.graph.get_node(gc).extras.get("gap_kind") if gc is not None and gc >= 0 else "—")
    si = feed(TEST_INCONSISTENT)
    gi = maybe_note_gap(rt, TEST_INCONSISTENT)
    ki = (rt.graph.get_node(gi).extras.get("gap_kind") if gi is not None and gi >= 0 else "—")

    print(f"   CONSISTENT   «{TEST_CONSISTENT[:40]}»  xtime_surp={sc:.3f}  "
          f"gap={'Q('+ki+')' if (gc is not None and gc>=0) else '.'}")
    print(f"   INCONSISTENT «{TEST_INCONSISTENT[:40]}»  xtime_surp={si:.3f}  "
          f"gap={'Q('+ki+')' if (gi is not None and gi>=0) else '.'}")
    print("\n=== verdict ===")
    works = si > sc + 0.03
    print(f"   violation surprises more than continuation: {si:.3f} > {sc:.3f}  "
          f"{'PASS — causal line works when fed causal experience' if works else 'weak — STDP needs more feeding / sharper field'}")


if __name__ == "__main__":
    main()
