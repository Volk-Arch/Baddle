"""portrait_fraying_probe — the conversation held as a phase portrait that FRAYS on a topic-jump.

Igor 2026-06-22, the goal: «baddle будет держать разговор в виде фазового портрета, как человек; если
резко сменить тему — начнёт рассыпаться и может забыть, о чём говорили до этого». The working window no
longer resets per input — it ACCRETES (belief_core.accrete_window): concepts that keep resonating are
held; a coherent continuation (fray≈1) barely frays the portrait; a HARD topic-jump (fray>1) decays the
old concepts fast until they DROP OUT — forgotten.

  A. ACCRETE  — laying errands in (coherent, fray≈1) builds and HOLDS the portrait.
  B. HOLD     — continuing the topic keeps the earlier concepts in the portrait (slow fray).
  C. FRAY     — a hard topic-jump (high fray) осыпает the held errands → they DROP OUT (forgotten),
                while the new topic is held. Контраст: the SAME concepts survive a coherent step but
                fall off a hard jump.

Run:  python scripts/portrait_fraying_probe.py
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

ERRANDS = ["поехать на дачу", "заправиться по пути", "купить курицу на ужин", "заехать в магазин"]
WORK = ["сдать рабочий отчёт", "созвон по проекту"]   # an unrelated topic — the hard jump


def _ok(c):
    return "PASS" if c else "**FAIL**"


def main() -> None:
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    bc = rt.substrate.belief_core
    rng = np.random.default_rng(3)
    ph = {c: rng.uniform(0.0, 2 * np.pi, bc.n) for c in ERRANDS + WORK}

    def held():
        return set(bc.held_keys())

    fails = []

    # ── A. accrete errands (coherent, fray≈1) → portrait builds and holds ──
    print("=== A. accrete the errand-portrait (coherent steps) ===")
    for e in ERRANDS[:3]:
        bc.accrete_window([(e, ph[e])], fray=1.0)
    h = held()
    built = all(e in h for e in ERRANDS[:3])
    print(f"   held after 3 coherent steps: {sorted(h)}   {_ok(built)}")
    if not built:
        fails.append("A: coherent accretion didn't hold the errands")

    # ── B. continue the topic → earlier concepts stay held (slow fray) ──
    print("\n=== B. continue topic → earlier concepts persist ===")
    bc.accrete_window([(ERRANDS[3], ph[ERRANDS[3]])], fray=1.0)   # «заехать в магазин»
    h = held()
    persists = all(e in h for e in ERRANDS)   # all four held — nothing forgotten on a coherent step
    print(f"   held: {sorted(h)}   {_ok(persists)}  (coherent step keeps the portrait)")
    if not persists:
        fails.append("B: a coherent continuation already dropped earlier concepts")

    # ── C. HARD topic-jump → the held errands fray out (forgotten), the new topic holds ──
    print("\n=== C. hard topic-jump → portrait frays, errands forgotten ===")
    before = held()
    bc.accrete_window([(w, ph[w]) for w in WORK], fray=9.0)        # резко сменили тему
    after = held()
    errands_dropped = sum(1 for e in ERRANDS if e in before and e not in after)
    work_held = all(w in after for w in WORK)
    frayed = errands_dropped >= 3 and work_held
    print(f"   errands dropped: {errands_dropped}/4   work held: {work_held}   held now: {sorted(after)}")
    print(f"   {_ok(frayed)}  («забыл, о чём говорили» — the portrait осыпался on the jump)")
    if not frayed:
        fails.append(f"C: hard jump didn't fray the portrait (dropped {errands_dropped}/4, work_held={work_held})")

    # ── D. контраст — the SAME held concept survives a coherent step but falls off a hard jump ──
    print("\n=== D. контраст — coherent holds, jump drops (same concepts) ===")
    bc2 = type(bc)(n_units=bc.n)
    for e in ERRANDS[:3]:
        bc2.accrete_window([(e, ph[e])], fray=1.0)
    bc2.accrete_window([("посадить грядки", rng.uniform(0, 2 * np.pi, bc2.n))], fray=1.0)
    coherent_keeps = ERRANDS[0] in bc2.held_keys()
    bc2.accrete_window([(w, ph[w]) for w in WORK], fray=9.0)
    jump_drops = ERRANDS[0] not in bc2.held_keys()
    print(f"   «{ERRANDS[0]}» — survives coherent step: {coherent_keeps}, dropped by hard jump: {jump_drops}   "
          f"{_ok(coherent_keeps and jump_drops)}")
    if not (coherent_keeps and jump_drops):
        fails.append("D: fraying isn't fray-graded (coherent vs jump behave the same)")

    print("\n=== verdict ===")
    if fails:
        print("  **FAIL** — the held portrait doesn't fray right:")
        for f in fails:
            print(f"    ✗ {f}")
        sys.exit(1)
    print("  PASS — the conversation is held as a phase portrait: it accretes and persists on coherent")
    print("  steps, and осыпается on a hard topic-jump (the old concepts forgotten). Working memory that")
    print("  frays like a person pulled off a thought. NEXT: drive `fray` from the live flow-break, weave")
    print("  accrete into chat/drift, and the cycle-completion signal (962424).")


if __name__ == "__main__":
    main()
