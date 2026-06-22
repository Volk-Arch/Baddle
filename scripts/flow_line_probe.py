"""flow_line_probe — does the WAVE flow line fire on a topic JUMP, not within a thread?

Line 2 (Igor): a topic jump off the current thread is its own question («а это к чему сейчас?»). WAVE-
NATIVE since the audit (Igor 2026-06-22): the thread is the HELD belief_core portrait, and a jump = the
input is NOT RECOGNISED in it — `_portrait_disruption` (1 − recognize-overlap) rises above the perceptual
bar (overlap < 0.5 = more foreign than familiar). The SAME wave signal the working-memory fray rides. An
ABSOLUTE bar, not mean+σ: a coherent thread's disruption is near-constant, so a σ-outlier test collapses
and fires on micro-noise — sound_memory hit the same wall and reads recognition off 0.5. It replaced the
embedder thread-EMA (recon flow_wave_recon_probe: the wave separated jumps strictly better, 82% vs 36%).

Drives the REAL path: each turn marks the user present, the input accretes into the portrait
(_load_belief_window), and `_input_breaks_flow` reads the disruption. Prints the disruption + the bar so
the numbers are visible. Offline char encoder — the wiring/separation, not semantics. Wave-only, fast.

Run:  python scripts/flow_line_probe.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("BADDLE_TEXT_ENCODER", "char")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np

from api.runtime import Runtime
from process.open_question import (
    _load_belief_window, _input_breaks_flow, _portrait_disruption, _FLOW_BREAK_BAR,
)

# A coherent dacha thread (warms the portrait), then SHARP switches off it; each new topic gets a couple
# of lexically-coherent continuation lines (which must NOT fire) before the next jump.
SCRIPT = [
    ("поехать в выходные на дачу за город", None), ("на даче посадить грядки с овощами", False),
    ("полить огород и грядки на даче", False), ("собрать на даче спелый урожай яблок", False),
    ("прополоть на даче сорняки между грядок", False), ("удобрить на даче землю в огороде", False),
    # SHARP SWITCHES off the dacha thread, each with coherent continuations
    ("кстати я купил новый красный велосипед", True),
    ("катаюсь на велосипеде по выходным", False), ("мой велосипед лёгкий и быстрый", False),
    ("вчера приготовил на ужин пасту с грибами", True),
    ("в пасту добавил много чеснока и сыра", False), ("эту пасту я готовлю довольно часто", False),
    ("записаться к врачу на приём в поликлинику", True),
    ("в поликлинике сдать анализы крови натощак", False), ("врач назначил осмотр через неделю", False),
    ("кажется, скоро на улице пойдёт дождь", True),
]


def main() -> None:
    print("constructing FRESH substrate (wave-only, no LLM)…", flush=True)
    rt = Runtime(auto_load=False)
    bc = rt.substrate.belief_core
    for text, _ in SCRIPT:                              # the portrait is pulled from the graph (RAM window)
        rt.graph.add_node(text, node_type="user_message", topic="chat")

    print(f"{'turn':>4}  {'flow':>5}  {'disrupt':>8} {'bar':>5}  {'n':>3}  exp   input")
    print("-" * 82)
    hits = miss = 0
    for i, (text, exp) in enumerate(SCRIPT, 1):
        rt._mark_user_activity()                       # user is HERE → the window holds the conversation
        emb = np.asarray(rt.text_encoder.encode(text), dtype=float)
        n_before = bc.n_nodes
        disr = _portrait_disruption(bc, emb) if n_before >= 3 else None   # what _input_breaks_flow sees
        brk = _input_breaks_flow(rt, text)             # REAL decision (absolute recognize bar)
        _load_belief_window(rt, emb)                   # accrete the portrait for the next turn (real path)
        mark = ""
        if exp is not None:
            ok = (brk == exp)
            mark = "✓" if ok else "✗"
            hits += ok
            miss += (not ok)
        ds = f"{disr:.3f}" if disr is not None else "   —  "
        print(f"{i:>4}  {('BREAK' if brk else '·'):>5}  {ds:>8} {_FLOW_BREAK_BAR:>5.2f}  {n_before:>3}  {str(exp):>5} {mark}  {text}")

    print(f"\n  flow-line scored: {hits}/{hits + miss} correct "
          f"({'PASS' if miss == 0 and hits > 0 else '**needs work**'})")
    if miss:
        sys.exit(1)


if __name__ == "__main__":
    main()
