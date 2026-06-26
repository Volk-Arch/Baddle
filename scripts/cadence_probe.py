"""cadence_probe — question cadence under the NEW two consistency-lines (flow + causal), familiarity retired.

A question is now born when the input fails to RECONCILE on either axis (Igor 2026-06-17, «мозг
согласует любой ценой; вопрос = что не согласовал»):
  · flow  — doesn't continue the current thread: portrait DISRUPTION on the WAVE (the input isn't
    recognised in the held belief_core portrait; embedder thread-EMA retired, Igor 2026-06-22);
  · consistency — broke the learned cross-time model (causal, cross-time STDP; grows with lived
    experience — cold → silent, so a fresh substrate asks from flow, an experienced one also from
    causal inconsistency).
The held portrait is presence-gated, so the probe MARKS the user present each turn (as the real chat
does, process/chat.py) — without it the window stays a clean topical slice and flow can't read a thread.
The OLD familiarity line («видел ли похожее») is gone — it broke by memory size (young flood / adult
mute), not topic difficulty.

Feeds each reply into cortex + ticks (like chat) so the causal line reads a real transition. Ideal:
questions on JUMPs / inconsistencies, quiet on simple continuations — at BOTH ages.

Run adult:  BADDLE_DATA_PATH=data/v2/_self_scratch.json BADDLE_TEXT_ENCODER=api python scripts/cadence_probe.py
Run young:  BADDLE_CADENCE_YOUNG=1 BADDLE_TEXT_ENCODER=api python scripts/cadence_probe.py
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
    ("кстати ты любишь кофе по утрам", "JUMP"),
    ("а какая сегодня погода на улице", "JUMP"),
    ("весной обычно довольно тепло и солнечно", "cont"),
    ("деревья весной начинают цвести", "cont"),
    ("люблю запах цветущей сирени весной", "cont"),
    ("слушай а сколько будет дважды два", "JUMP"),
    ("четыре это просто и понятно", "cont"),
]


def main() -> None:
    import numpy as np
    from api.runtime import Runtime
    from process.open_question import maybe_note_gap

    young = os.environ.get("BADDLE_CADENCE_YOUNG") == "1"
    if young:
        print("YOUNG (empty graph)…", flush=True)
        rt = Runtime(auto_load=False)
    else:
        print("ADULT (_self_scratch)…", flush=True)
        os.environ.setdefault("BADDLE_DATA_PATH", os.path.join("data", "v2", "_self_scratch.json"))
        rt = Runtime(auto_load=True)
    print(f"graph={len(rt.graph.nodes)}\n", flush=True)

    ps, pe = rt.CORTICAL_PHONEMIC_SLOTS
    for _ in range(5):
        rt.tick(1)                                       # settle field + prime prev_phases

    by = {"flow": 0, "consistency": 0}
    n_q = 0
    print(f"   {'reply':<44}{'expect':<8}{'gap?':<10}")
    for text, expect in REPLIES:
        rt._mark_user_activity()                          # user is HERE → the window holds the conversation
        ph = np.asarray(rt._cortical_text_adapter.encode(text), dtype=float) % (2 * np.pi)
        rt._set_cortical_input_slot(ps, pe, phases=ph)   # feed like chat
        rt.tick(1)                                        # so the causal line sees the transition
        qid = maybe_note_gap(rt, text)
        born = qid is not None and qid >= 0
        kind = "—"
        if born:
            n_q += 1
            node = rt.graph.get_node(qid)
            kind = (node.extras or {}).get("gap_kind", "?") if node else "?"
            by[kind] = by.get(kind, 0) + 1
        print(f"   {text[:42]:<44}{expect:<8}{('Q ('+kind+')') if born else '.':<10}")

    print(f"\n=== cadence ===")
    print(f"   questions: {n_q}/{len(REPLIES)}   (flow {by.get('flow',0)}, consistency {by.get('consistency',0)})")
    print(f"   jumps in script: {sum(1 for _, e in REPLIES if e == 'JUMP')}   "
          f"simple continuations: {sum(1 for _, e in REPLIES if e == 'cont')}")
    flood = n_q > len(REPLIES) * 0.7
    print("   → still FLOOD" if flood else "   → punctuated (no flood)")
    print("   (young: flow carries, consistency cold→silent; adult: causal line wakes as it's lived with)")


if __name__ == "__main__":
    main()
