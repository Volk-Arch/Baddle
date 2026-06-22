"""cycle_completion_probe — does the held portrait CLOSE its cycle (Habr 962424)?

Igor 2026-06-22, the second thing. The MIT result (962424): a full closed cortical cycle predicts
SUCCESS; a cycle that breaks after ~30° predicts ERROR / lost focus. belief_core.cycle_completion
measures it on the held portrait: superpose it, let it SETTLE, and read how sharply the field locks onto
a coherent attractor — high = the thought собралась (cycle closed), low = it fell apart. This is the
INTERNAL counterpart of the external thread-surprise fray: a portrait that won't close осыпается of
itself.

  A. CLOSED   — a coherent portrait (concepts that belong together) settles → HIGH completion.
  B. SCATTERED— a portrait of unrelated, mutually-distant concepts → LOW completion (won't close).
  C. SIGNAL   — completion separates the two (closed > scattered) — a usable success signal.

Run:  python scripts/cycle_completion_probe.py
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


def _ok(c):
    return "PASS" if c else "**FAIL**"


def _completion(rt, concepts):
    bc = rt.substrate.belief_core
    bc.reset()
    bc._hold.clear()
    bc._hold_phases.clear()
    for k, ph in concepts.items():
        bc.plant_node(k, ph)
    return bc.cycle_completion()


def main() -> None:
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    n = rt.substrate.belief_core.n
    rng = np.random.default_rng(17)

    fails = []

    # ── A. coherent portrait — concepts that belong together (near phases) → CLOSES ──
    print("=== A. coherent portrait → cycle CLOSES (high completion) ===")
    base = rng.uniform(0.0, 2 * np.pi, n)
    coherent = {f"c{i}": (base + rng.normal(0.0, 0.35, n)) % (2 * np.pi) for i in range(4)}
    closed = _completion(rt, coherent)
    print(f"   completion (coherent) = {closed:.3f}   {_ok(closed > 0.6)}")
    if not closed > 0.6:
        fails.append(f"A: a coherent portrait didn't close the cycle ({closed:.3f})")

    # ── B. scattered portrait — unrelated distant concepts → WON'T CLOSE ──
    print("\n=== B. scattered portrait → cycle WON'T close (low completion) ===")
    scattered = {f"s{i}": rng.uniform(0.0, 2 * np.pi, n) for i in range(4)}
    scat = _completion(rt, scattered)
    print(f"   completion (scattered) = {scat:.3f}   {_ok(scat < closed)}")
    if not scat < closed:
        fails.append(f"B: a scattered portrait closed as much as a coherent one ({scat:.3f} vs {closed:.3f})")

    # ── C. usable signal — a clear separation ──
    print("\n=== C. completion separates closed vs scattered ===")
    sep = closed - scat
    print(f"   separation = {sep:.3f}   {_ok(sep > 0.1)}  (closed {closed:.3f} ↔ scattered {scat:.3f})")
    if not sep > 0.1:
        fails.append(f"C: completion doesn't separate the two states ({sep:.3f})")

    print("\n=== verdict ===")
    if fails:
        print("  **FAIL** — cycle-completion isn't a usable signal:")
        for f in fails:
            print(f"    ✗ {f}")
        sys.exit(1)
    print("  PASS — a coherent portrait closes its cycle (high), a scattered one won't (low), and the two")
    print("  separate cleanly. The 962424 signal works. NEXT: drive an INTERNAL fray + a success read off it.")


if __name__ == "__main__":
    main()
