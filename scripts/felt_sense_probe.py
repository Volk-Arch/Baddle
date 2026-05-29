"""Felt-sense probe — verify the slow 3-D interoceptive self-model.

Run from repo root:  python scripts/felt_sense_probe.py

Checks (prints a report — read it, no blocking asserts):
  1. fresh substrate + idle ticks: no crash, felt in range, aux tracks felt.
  2. emergent timescale: burnout-felt under SUSTAINED stress climbs over
     THOUSANDS of ticks (hours @5Hz), not ~40 ticks (the old 8-second flicker).
  3. no cold-start spike: a single stress tick does NOT slam felt to extremes.
  4. precision accumulates → step size shrinks (inertia grows with experience).
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows cp1251 console → utf-8
except Exception:
    pass

import numpy as np

from core.felt_sense import update_felt
from core.main_loop import MainLoop
from core.projections import _named_state_memberships
from core.soul import Substrate
from core.suppression_posterior import KERNEL_DECAY_PER_TICK


def _burnout_chem() -> np.ndarray:
    # named_state burnout = DA(0) lo, NE(2) hi, ACh(3) lo
    c = np.full(5, 0.5)
    c[0], c[2], c[3] = 0.15, 0.9, 0.15
    return c


def main() -> None:
    print("=== 0. sanity: _named_state_memberships returns burnout ===")
    memb = _named_state_memberships(_burnout_chem())
    print("   burnout membership on burnout-chem:", round(float(memb["burnout"]), 3))
    print("   (healthy chem):",
          round(float(_named_state_memberships(np.full(5, 0.5))["burnout"]), 3))

    print("\n=== 1. fresh substrate, 200 idle ticks ===")
    sub = Substrate.fresh(seed=42)
    loop = MainLoop(sub)
    rng = np.random.default_rng(0)
    print("   init felt:", np.round(sub.felt, 4), "precision:", np.round(sub.felt_precision, 1))
    for _ in range(200):
        loop.tick(rng=rng)
    print("   after 200: felt:", np.round(sub.felt, 4), "precision:", np.round(sub.felt_precision, 1))
    print("   aux:", np.round(loop.state.aux, 4), "(should sit near felt — aux relaxes toward it)")
    print("   valence property == felt[0]:", abs(sub.valence - float(sub.felt[0])) < 1e-9)

    print("\n=== 2+3. sustained burnout stress — climb timescale & no spike ===")
    sub2 = Substrate.fresh(seed=1)
    loop2 = MainLoop(sub2)
    rng2 = np.random.default_rng(1)
    print("   tick 0 felt[2]=", round(float(sub2.felt[2]), 4))
    marks = {1: None, 100: None, 1000: None, 5000: None, 20000: None}
    for i in range(1, 20001):
        loop2.state.chem[:] = _burnout_chem()   # force stress each tick
        loop2.tick(rng=rng2)
        if i in marks:
            marks[i] = (round(float(sub2.felt[2]), 4),
                        round(float(sub2.felt_precision[2]), 0))
    print("   burnout-felt[2] (felt, precision) under sustained stress:")
    for t in sorted(marks):
        print(f"     tick {t:>6} (~{t/5/60:5.1f} min @5Hz): {marks[t]}")
    print("   -> tick-1 should be near init (NO spike to ~1.0); persists once up.")

    print("\n=== 3b. recovery — stress removed, burnt-out felt should fall SLOWLY ===")
    print("   start felt[2]=", round(float(sub2.felt[2]), 4),
          "precision[2]=", round(float(sub2.felt_precision[2]), 0))
    rmarks = {1: None, 1000: None, 10000: None, 40000: None}
    for i in range(1, 40001):
        loop2.tick(rng=rng2)   # healthy/idle chem now — no forced stress
        if i in rmarks:
            rmarks[i] = round(float(sub2.felt[2]), 4)
    for t in sorted(rmarks):
        print(f"     +{t:>6} ticks (~{t/5/60:5.1f} min): felt[2]={rmarks[t]}")
    print("   -> should decline over many minutes, NOT snap back in seconds.")

    print("\n=== 4. update_felt unit — ticks to reach 0.5 under constant evidence ===")
    felt = np.zeros(3)
    prec = np.full(3, 30.0)
    ev = np.array([np.nan, np.nan, 1.0])
    t_half = None
    for t in range(1, 2_000_000):
        felt, prec = update_felt(felt, prec, ev, KERNEL_DECAY_PER_TICK)
        if t_half is None and felt[2] >= 0.5:
            t_half = t
            break
    if t_half:
        print(f"   burnout 0→0.5 under constant evidence: {t_half} ticks "
              f"= {t_half/5/60:.1f} min @5Hz (was ~8s = 40 ticks before)")
    print(f"   equilibrium precision ≈ 1/decay = {1/KERNEL_DECAY_PER_TICK:.0f} "
          f"→ steady-state mood horizon ~{(1/KERNEL_DECAY_PER_TICK)/5/3600:.1f} h")

    print("\n=== 5. felt->chem LOOP — idle long run (autonomous, no input) ===")
    sub5 = Substrate.fresh(seed=7)
    loop5 = MainLoop(sub5)
    rng5 = np.random.default_rng(7)
    for _ in range(50000):
        loop5.tick(rng=rng5)
    print("   after 50k idle ticks: felt=", np.round(sub5.felt, 4),
          "chem=", np.round(loop5.state.chem, 3))
    print("   -> bounded & near-healthy expected (loop gain ~0 at low burnout).")

    print("\n=== 6. sustained bad period — felt->chem DEPRESSED but STABLE eq ===")
    sub6 = Substrate.fresh(seed=9)
    loop6 = MainLoop(sub6)
    rng6 = np.random.default_rng(9)
    marks6 = {1000: None, 10000: None, 30000: None, 60000: None}
    for i in range(1, 60001):
        loop6._pending_felt_valence = -0.6   # relentless negative appraisal
        loop6._pending_felt_agency = -0.6    # and failure (low agency)
        loop6.tick(rng=rng6)
        if i in marks6:
            marks6[i] = (np.round(sub6.felt, 3).tolist(),
                         round(float(loop6.state.chem[0]), 3))
    print("   (felt[val,agency,burnout], chem[0]=DA) under sustained bad input:")
    for t in sorted(marks6):
        print(f"     tick {t:>6} (~{t/5/60:5.1f} min): felt={marks6[t][0]} DA={marks6[t][1]}")
    print("   -> valence/agency negative, burnout up, DA sags — ALL bounded")
    print("      (no runaway to the 0.05 chem floor). That IS mood inertia.")


if __name__ == "__main__":
    main()
