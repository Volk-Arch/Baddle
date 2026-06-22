"""live_working_memory_probe — the held portrait through the LIVE path (chat → accrete → fray).

The mechanic (accrete_window) is proven in portrait_fraying_probe; this drives the REAL wiring:
`_input_breaks_flow` measures how hard each input jumps off the thread → `_last_thread_fray` →
`_load_belief_window(fray=…)` accretes the belief_core portrait. So a coherent conversation HOLDS its
concepts in the window, and a hard topic-jump осыпает them — «забыл, о чём говорили» — end to end.

  A. HOLD  — a coherent run on one topic accretes + holds that topic's nodes in the window.
  B. FRAY  — a hard jump to a far topic raises `fray`, the old topic's nodes drop out, the new holds.

Offline char encoder — the wiring, not semantics. Run:  python scripts/live_working_memory_probe.py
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

DACHA = ["поехать в выходные на дачу", "на даче посадить грядки с овощами",
         "полить огород и грядки на даче", "собрать на даче спелый урожай",
         "починить на даче старый забор"]
WORK = ["срочно сдать рабочий квартальный отчёт", "созвон с командой по рабочему проекту"]


def _ok(c):
    return "PASS" if c else "**FAIL**"


def main() -> None:
    from api.runtime import Runtime
    from process.open_question import _input_breaks_flow, _load_belief_window
    rt = Runtime(auto_load=False)
    bc = rt.substrate.belief_core

    ids = {}
    for t in DACHA + WORK:
        ids[t] = str(rt.graph.add_node(t, node_type="user_message", topic="chat"))
    dacha_ids = {ids[t] for t in DACHA}
    work_ids = {ids[t] for t in WORK}

    def step(text):
        _input_breaks_flow(rt, text)                      # updates thread + sets _last_thread_fray
        fray = float(getattr(rt, "_last_thread_fray", 1.0))
        _load_belief_window(rt, rt.text_encoder.encode(text), fray=fray)
        return fray

    fails = []

    # ── A. coherent run on the dacha topic → its nodes are held ──
    print("=== A. coherent dacha conversation → portrait holds the topic ===")
    frays = [step(t) for t in DACHA]
    held = set(bc.held_keys())
    held_dacha = len(held & dacha_ids)
    print(f"   fray per coherent step: {[round(f,1) for f in frays]}")
    print(f"   dacha nodes held: {held_dacha}/{len(dacha_ids)}   {_ok(held_dacha >= 3)}")
    if held_dacha < 3:
        fails.append("A: coherent conversation didn't hold the topic in the window")

    # ── B. hard jump to work → dacha frays out, work holds ──
    print("\n=== B. hard topic-jump to work → portrait frays ===")
    before = set(bc.held_keys())
    jfrays = [step(t) for t in WORK]
    after = set(bc.held_keys())
    dacha_dropped = len(dacha_ids & before) - len(dacha_ids & after)
    work_held = len(work_ids & after)
    print(f"   fray on the jump: {[round(f,1) for f in jfrays]}   (was ~{round(np.mean(frays),1)} on topic)")
    print(f"   dacha nodes dropped: {dacha_dropped}   work nodes held: {work_held}/{len(work_ids)}")
    frayed = jfrays[0] > max(frays) and dacha_dropped >= 1 and work_held >= 1
    print(f"   {_ok(frayed)}  (jump fray > topic fray, old осыпался, new held)")
    if not frayed:
        fails.append(f"B: live jump didn't fray the portrait (jfray {jfrays[0]:.1f}, dropped {dacha_dropped})")

    print("\n=== verdict ===")
    if fails:
        print("  **FAIL** — the live held-portrait path is broken:")
        for f in fails:
            print(f"    ✗ {f}")
        sys.exit(1)
    print("  PASS — the conversation lives as a held portrait through the real path: a coherent topic")
    print("  accretes and holds, a hard jump raises fray and осыпает the old concepts. baddle now holds")
    print("  and loses the thread of a conversation like a person.")


if __name__ == "__main__":
    main()
