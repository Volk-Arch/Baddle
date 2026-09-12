"""working_memory_probe — the held phase PORTRAIT: superpose as working memory, bind as synthesis.

Igor 2026-06-22: superposition isn't only the resting drift — it's WORKING MEMORY. As you take in a
task you lay concept on concept and hold a single phase portrait of the whole situation; you keep it and
work with it. Several intentions at once — «дача ⊕ заправиться по пути ⊕ купить курицу» — held together,
and bind-able. (The fraying-on-distraction layer — a hard topic-jump осыпает the portrait, like a
person pulled off a thought — is the NEXT step, paired with the cycle-completion signal.)

This probes the FIRST piece — bind over the active window:
  A. HOLD     — the portrait holds several concepts AT ONCE (decode names all that were laid in).
  B. ACCRETE  — laying in another concept GROWS the portrait (the new one reads out too).
  C. COMPOSE  — bind the two MOST DISTANT held concepts into a NEW one (synthesis, not association).

Run:  python scripts/working_memory_probe.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np

# An errand-portrait: several intentions held at once (Igor's example).
ERRANDS = ["поехать на дачу", "заправиться по пути", "купить курицу на ужин", "заехать в магазин"]


def _ok(c):
    return "PASS" if c else "**FAIL**"


def main() -> None:
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    bc = rt.substrate.belief_core
    rng = np.random.default_rng(11)
    phases = {e: rng.uniform(0.0, 2 * np.pi, bc.n) for e in ERRANDS}

    fails = []

    # ── A. the portrait holds several concepts at once ──
    print("=== A. held portrait holds several intentions at once ===")
    bc.accrete_window([(e, phases[e]) for e in ERRANDS[:3]], chunk_min=0)   # положить в окно — держится
    ph, amp, dec = bc.held_portrait()
    held = [e for e in ERRANDS[:3] if dec.get(e, 0) > 0.15]
    not_held = dec.get(ERRANDS[3], 0.0)   # never laid in
    print(f"   decode portrait: {[(k, dec[k]) for k in ERRANDS[:3]]}")
    print(f"   held {len(held)}/3 above background (un-laid concept reads {not_held:.3f})   {_ok(len(held) == 3)}")
    if len(held) != 3:
        fails.append("A: portrait didn't hold all three laid-in concepts at once")

    # ── B. accretion — laying in another concept grows the portrait ──
    print("\n=== B. accretion — one more concept grows the portrait ===")
    bc.accrete_window([(ERRANDS[3], phases[ERRANDS[3]])], chunk_min=0)     # «заехать в магазин» laid in now
    ph2, amp2, dec2 = bc.held_portrait()
    grew = dec2.get(ERRANDS[3], 0) > 0.15 and all(dec2.get(e, 0) > 0.15 for e in ERRANDS[:3])
    print(f"   decode now holds {sum(1 for e in ERRANDS if dec2.get(e,0) > 0.15)}/4   {_ok(grew)}  (accreted)")
    if not grew:
        fails.append("B: accretion didn't add the new concept to the held portrait")

    # ── C. compose — bind the two most distant held concepts ──
    print("\n=== C. compose — bind the two most distant held concepts ===")
    res = bc.compose()
    if res is None:
        print("   compose returned None   **FAIL**")
        fails.append("C: compose found no bindable distant pair")
    else:
        a, b, bound = res
        oa = float(np.cos(np.asarray(bound) - bc._nodes[a]).mean())
        ob = float(np.cos(np.asarray(bound) - bc._nodes[b]).mean())
        new = abs(oa) < 0.4 and abs(ob) < 0.4
        # and it's recoverable (unbind names a parent) — the relation is carried, not lost
        rec = bc.unbind(bound, b)
        r = float(np.cos(np.asarray(rec) - bc._nodes[a]).mean())
        print(f"   bound «{a}» ⊛ «{b}»  → overlap parents {oa:.3f}/{ob:.3f} (new)  unbind→{a}={r:.3f}   "
              f"{_ok(new and r > 0.8)}")
        if not (new and r > 0.8):
            fails.append("C: bound concept not a clean new-but-recoverable synthesis")

    print("\n=== verdict ===")
    if fails:
        print("  **FAIL** — held-portrait working memory is broken:")
        for f in fails:
            print(f"    ✗ {f}")
        sys.exit(1)
    print("  PASS — the portrait holds several concepts at once, accretes new ones, and binds the most")
    print("  distant pair into a new-but-recoverable synthesis. Working memory as a held phase portrait.")
    print("  NEXT: fraying on distraction (hard topic-jump осыпает it) + the cycle-completion signal.")


if __name__ == "__main__":
    main()
