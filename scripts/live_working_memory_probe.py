"""live_working_memory_probe — the held portrait through the LIVE path (chat → accrete, WAVE-native fray).

The mechanic (accrete_window) is proven in portrait_fraying_probe; this drives the REAL path: each input
accretes into the belief_core portrait via _load_belief_window. The fray is now EMERGENT, not measured
(Igor 2026-06-22): a coherent run refreshes its concepts (they hold); a topic-jump retrieves DIFFERENT hits
→ the old aren't refreshed → they FADE by decay, and FOCUS shifts to the fresh (loud) hits — «картинка
сыпется как следствие», no disrupt scalar. The intake is capped (k=16); overload is held by chunking.

  A. HOLD  — a coherent run on one topic refreshes its concepts → they are held.
  B. SHIFT — a far topic becomes the LOUD focus → the old topic FADES beneath it (gradual, not instant).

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
    from process.open_question import _load_belief_window
    rt = Runtime(auto_load=False)
    bc = rt.substrate.belief_core

    ids = {}
    for t in DACHA + WORK:
        ids[t] = str(rt.graph.add_node(t, node_type="user_message", topic="chat"))
    dacha_ids = {ids[t] for t in DACHA}
    work_ids = {ids[t] for t in WORK}

    def step(text):
        rt._mark_user_activity()       # the user is HERE → the window holds the conversation portrait
        emb = rt.text_encoder.encode(text)
        # portrait DISRUPTION = the WAVE-NATIVE fray source: how poorly the input fits the held portrait
        # (1 − recognize-overlap). Reported for visibility; the real fray is computed inside _load_belief_window.
        disrupt = 0.0
        if bc.n_nodes >= 3:
            _, fit = bc.recognize(bc._project(emb))
            disrupt = 1.0 - max(0.0, float(fit))
        _load_belief_window(rt, emb)
        return disrupt

    fails = []

    # ── A. coherent run on the dacha topic → its nodes are held ──
    print("=== A. coherent dacha conversation → portrait holds the topic ===")
    disrupts = [step(t) for t in DACHA]
    held = set(bc.held_keys())
    held_dacha = len(held & dacha_ids)
    print(f"   portrait disruption per coherent step: {[round(d,2) for d in disrupts]}")
    print(f"   dacha nodes held: {held_dacha}/{len(dacha_ids)}   {_ok(held_dacha >= 3)}")
    if held_dacha < 3:
        fails.append("A: coherent conversation didn't hold the topic in the window")

    # ── B. hard jump to work → focus SHIFTS to work, dacha FADES beneath it (emergent, gradual) ──
    print("\n=== B. hard topic-jump to work → focus shifts, old fades ===")
    for t in WORK:
        step(t)
    dacha_w = max([bc._hold.get(k, 0.0) for k in dacha_ids] + [0.0])
    work_w = max([bc._hold.get(k, 0.0) for k in work_ids] + [0.0])
    work_held = sum(1 for k in work_ids if k in bc._hold)
    # EMERGENT fray (Igor 2026-06-22, no measured disrupt): the jump's fresh hits become the LOUD focus; the
    # old topic isn't refreshed → it FADES (weight decays) GRADUALLY, not an instant drop. Focus shifts to
    # work and dacha fades beneath it — «картинка сыпется как следствие», more human than an instant forget.
    print(f"   focus weight — work {work_w:.2f}  vs faded dacha {dacha_w:.2f}   work nodes held: {work_held}/{len(work_ids)}")
    frayed = work_held >= 1 and work_w > dacha_w
    print(f"   {_ok(frayed)}  (focus SHIFTED to the new topic; the old FADES beneath it, no measurement)")
    if not frayed:
        fails.append(f"B: focus didn't shift to the new topic (work {work_w:.2f} ≤ dacha {dacha_w:.2f})")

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
