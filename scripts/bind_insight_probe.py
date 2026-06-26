"""bind_insight_probe — the drift's «волновой алхимик»: synthesis born from the held portrait.

Igor 2026-06-22, closing the wave-algebra loop: when the drift holds several concepts at once, it BINDS
two distant ones into a NEW concept (a metaphor) that is neither parent — vertical synthesis, the wave
loop's own «create new». The metaphor is planted so it can resonate again; if it never does, REM/prune
cull it like an unused scout leaf. This drives the real hook (runtime._maybe_bind_insight):

  A. SYNTHESISE — a held portrait → a bound metaphor concept is planted + a bind_insight event fires.
  B. CONVERGE   — re-running doesn't re-synthesise the same pair (dedup) and stays bounded.
  C. ENERGY     — an exhausted substrate synthesises nothing (same brake as a self-gap).

Run:  python scripts/bind_insight_probe.py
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

CONCEPTS = ["огонь", "идея", "вода", "дом", "свобода"]


def _ok(c):
    return "PASS" if c else "**FAIL**"


def main() -> None:
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    bc = rt.substrate.belief_core
    rt.substrate.energy = 1.0
    rng = np.random.default_rng(5)
    for c in CONCEPTS:
        bc.plant_node(c, rng.uniform(0.0, 2 * np.pi, bc.n))

    events = []
    _orig = rt._emit_event

    def _cap(kind, payload=None):
        if kind == "bind_insight":
            events.append(payload)
        return _orig(kind, payload)
    rt._emit_event = _cap

    fails = []

    # ── A. the drift synthesises a metaphor from the held portrait ──
    print("=== A. held portrait → a bound metaphor is born ===")
    n0 = bc.n_nodes
    rt._maybe_bind_insight()
    metaphors = [k for k in bc._nodes if "⊛" in k]
    born = len(metaphors) == 1 and len(events) == 1
    print(f"   metaphor planted: {metaphors}   event: {events[:1]}   {_ok(born)}")
    if not born:
        fails.append("A: drift didn't synthesise a metaphor from the held portrait")

    # ── B. converge — repeated synthesis stays bounded (dedup the same pair) ──
    print("\n=== B. converge — repeated synthesis is bounded ===")
    for _ in range(8):
        rt.substrate.energy = 1.0
        rt._maybe_bind_insight()
    n_meta = len([k for k in bc._nodes if "⊛" in k])
    bounded = n_meta <= 4   # a handful of distinct pairs, not one-per-call forever
    print(f"   metaphors after 8 more drifts: {n_meta}   pairs seen: {len(rt._bind_seen)}   {_ok(bounded)}")
    if not bounded:
        fails.append(f"B: synthesis didn't converge — {n_meta} metaphors (dedup leaking)")

    # ── C. energy brake — exhausted → no synthesis ──
    print("\n=== C. energy brake — exhausted synthesises nothing ===")
    rt2 = Runtime(auto_load=False)
    bc2 = rt2.substrate.belief_core
    rng2 = np.random.default_rng(9)
    for c in CONCEPTS:
        bc2.plant_node(c, rng2.uniform(0.0, 2 * np.pi, bc2.n))
    rt2.substrate.energy = 0.2     # below floor
    before = len([k for k in bc2._nodes if "⊛" in k])
    rt2._maybe_bind_insight()
    blocked = len([k for k in bc2._nodes if "⊛" in k]) == before
    print(f"   metaphors at energy 0.2: added {len([k for k in bc2._nodes if '⊛' in k]) - before}   {_ok(blocked)}")
    if not blocked:
        fails.append("C: synthesised while exhausted (energy brake leaked)")

    print("\n=== verdict ===")
    if fails:
        print("  **FAIL** — the drift's synthesis is broken:")
        for f in fails:
            print(f"    ✗ {f}")
        sys.exit(1)
    print("  PASS — the drift binds distant held concepts into new metaphors, converges (dedup), and")
    print("  holds off when exhausted. The «волновой алхимик» creates new concepts from the portrait.")
    print("  NEXT: LLM verbalizes a bound metaphor (decode parents → «A это B»), like a surfaced gap.")


if __name__ == "__main__":
    main()
