"""persona_probe — a starter persona gives a cold substrate an honest POSTURE.

Each persona seeds modest inhibition kernels at the chem regions it avoids; the
subtractive SDE should then drift the cold substrate toward the persona's named-state
(vs a blank substrate that sits neutral). And the lean must be a POSTURE, not fabricated
experience — phase_memory / action_log stay empty. Pure dynamics, no LLM.

Run from repo root:  python scripts/persona_probe.py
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

from core.main_loop import MainLoop
from core.persona import PERSONAS, seed_persona
from core.projections import named_state_proximities
from core.soul import Substrate


def _ok(cond: bool) -> str:
    return "PASS" if cond else "**FAIL**"


def _settle(sub: Substrate, n: int = 1500, seed: int = 0) -> dict:
    """Tick the substrate so the seeded posture manifests in chem → named-state."""
    loop = MainLoop(sub)
    rng = np.random.default_rng(seed)
    for _ in range(n):
        loop.tick(rng=rng)
    return named_state_proximities(loop.state)


# The named-state(s) each persona should lean TOWARD (focus / explore / stable family).
_EXPECT = {
    "analyst": {"focus", "insight"},
    "creator": {"explore", "insight", "flow"},
    "calm":    {"stable", "apathy"},
}


def main() -> None:
    checks: list[bool] = []

    # Blank cold substrate — the honest default (no lean). Reference distribution.
    blank = Substrate.fresh(seed=11)
    blank_prox = _settle(blank, seed=11)
    blank_top = max(blank_prox, key=blank_prox.get)
    print(f"=== blank cold substrate (honest default) → top «{blank_top}» ===")

    for pid, p in PERSONAS.items():
        print(f"\n=== «{p['label']}» ({pid}) — {p['blurb']} ===")
        sub = Substrate.fresh(seed=11)
        ok_seed = seed_persona(sub, pid)
        # Honesty: seeding touches ONLY chem posture — the episodic organs stay empty.
        # Measured right after the seed (before any ticks, which DO record snaps).
        mem_after_seed = len(sub.phase_memory)
        honest = mem_after_seed == 0 and len(getattr(sub, "action_log", [])) == 0
        prox = _settle(sub, seed=11)
        top = max(prox, key=prox.get)
        want = _EXPECT[pid]
        leaned = top in want
        # The persona's named-state(s) should weigh MORE than on the blank substrate.
        want_mass = sum(prox.get(s, 0.0) for s in want)
        blank_mass = sum(blank_prox.get(s, 0.0) for s in want)
        stronger = want_mass > blank_mass + 0.02
        print(f"   seeded ok:                  {_ok(ok_seed)}")
        print(f"   posture only (memory empty):{_ok(honest)}  "
              f"(phase_memory after seed={mem_after_seed})")
        print(f"   drifts to {sorted(want)}: {_ok(leaned)}  (top «{top}»)")
        print(f"   stronger than blank:        {_ok(stronger)}  "
              f"(mass {want_mass:.2f} vs blank {blank_mass:.2f})")
        checks += [ok_seed, honest, leaned, stronger]

    print(f"\n{'=' * 56}\n{sum(checks)}/{len(checks)} checks passed")
    sys.exit(0 if all(checks) else 1)


if __name__ == "__main__":
    main()
