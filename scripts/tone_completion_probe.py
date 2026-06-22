"""tone_completion_probe — does a COLLECTED thought speak with a confident tone (Habr 962424)?

Igor 2026-06-22, the success-signal — CORRECTED concept. The 962424 result: a closed cortical cycle
predicts SUCCESS. That is NOT a reward (DA stays phasic RPE — `_reward_curiosity` / novelty_da, untouched);
it is TONE. So `belief_core.cycle_completion` (the held portrait's collectedness) feeds a THIRD layer of
`substrate_llm_params`, SEPARATE from Q (cortical precision of the moment) and the chem nudges: a portrait
that settled onto its attractor (собралась мысль) narrows temperature → the substrate sounds surer; a
scattered one doesn't. This probe drives the real path (a live belief_core → completion → sampling params):

  A. COLLECTED → CONFIDENT — a coherent (settled) portrait lowers temperature vs a no-portrait baseline;
                             a scattered portrait stays ≈ neutral (only collectedness ABOVE ~0.5 sharpens).
  B. A SEPARATE AXIS       — at a FIXED Q, collectedness shifts temperature on its own (it is not Q); and it
                             does so across different Q's (the two axes compose, neither collapses the other).
  C. BASELINE INTACT       — cycle_completion=None reproduces the pure Q→temp baseline exactly (legacy
                             callers / the p4 stateless-tone vital are untouched).
  D. RICHNESS GATE         — a near-empty portrait's completion is trivially ~1.0 (emptiness, NOT
                             collectedness); the caller MUST gate on _CYCLE_MIN_NODES, else silence sounds
                             maximally confident. This asserts the trap is real and the gate closes it.

Run:  python scripts/tone_completion_probe.py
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

from core.projections import substrate_llm_params, _LLM_TEMP_MIN


def _ok(c):
    return "PASS" if c else "**FAIL**"


def _completion(rt, concepts):
    """Plant a portrait into a fresh belief_core and read its cycle completion (the held-state path)."""
    bc = rt.substrate.belief_core
    bc.reset()
    bc._hold.clear()
    bc._hold_phases.clear()
    for k, ph in concepts.items():
        bc.plant_node(k, ph)
    return bc.n_nodes, bc.cycle_completion()


def _temp(q, comp=None):
    return substrate_llm_params(q, state=None, cycle_completion=comp)["temperature"]


def main() -> None:
    from api.runtime import Runtime
    from process.open_question import _CYCLE_MIN_NODES
    rt = Runtime(auto_load=False)
    n = rt.substrate.belief_core.n
    rng = np.random.default_rng(17)
    fails = []

    # Build the two portraits (same construction as cycle_completion_probe).
    base = rng.uniform(0.0, 2 * np.pi, n)
    coherent = {f"c{i}": (base + rng.normal(0.0, 0.35, n)) % (2 * np.pi) for i in range(4)}
    scattered = {f"s{i}": rng.uniform(0.0, 2 * np.pi, n) for i in range(4)}
    _, comp_coh = _completion(rt, coherent)
    _, comp_scat = _completion(rt, scattered)

    Q = 0.5
    base_temp = _temp(Q)                  # no portrait → pure Q optics
    t_coh = _temp(Q, comp_coh)
    t_scat = _temp(Q, comp_scat)

    # ── A. collected → confident tone (lower temp); scattered → neutral ──
    print("=== A. a collected portrait sharpens the tone; a scattered one stays neutral ===")
    print(f"   completion: coherent {comp_coh:.3f} ↔ scattered {comp_scat:.3f}")
    print(f"   temp @Q={Q}: baseline {base_temp:.3f} · coherent {t_coh:.3f} · scattered {t_scat:.3f}")
    a1 = t_coh < base_temp - 0.05
    a2 = abs(t_scat - base_temp) < 0.05
    print(f"   collected sharpens (coh < base−0.05)   {_ok(a1)}")
    print(f"   scattered ≈ neutral (|scat−base|<0.05) {_ok(a2)}")
    if not a1:
        fails.append(f"A: a collected portrait didn't sharpen the tone ({t_coh:.3f} vs {base_temp:.3f})")
    if not a2:
        fails.append(f"A: a scattered portrait moved the tone ({t_scat:.3f} vs {base_temp:.3f})")

    # ── B. a SEPARATE axis from Q — collectedness shifts temp at fixed Q, across Q's ──
    print("\n=== B. collectedness is a separate axis — it shifts temp at fixed Q, across Q's ===")
    seps = []
    for q in (0.3, 0.7):
        d = _temp(q) - _temp(q, comp_coh)
        seps.append(d)
        print(f"   Q={q}: base {_temp(q):.3f} → collected {_temp(q, comp_coh):.3f}   Δ={d:.3f}")
    b = all(d > 0.05 for d in seps)
    print(f"   collectedness lowers temp at every Q (Δ>0.05)   {_ok(b)}")
    if not b:
        fails.append(f"B: collectedness didn't act as its own axis across Q ({[round(s,3) for s in seps]})")

    # ── C. baseline intact — None reproduces pure Q→temp exactly ──
    print("\n=== C. cycle_completion=None reproduces the Q-only baseline exactly ===")
    c = all(abs(_temp(q) - max(_LLM_TEMP_MIN, 1.0 - q)) < 1e-9 for q in (0.05, 0.5, 0.95))
    print(f"   None ≡ 1−Q (no completion → untouched)   {_ok(c)}")
    if not c:
        fails.append("C: passing no completion changed the Q-only baseline")

    # ── D. richness gate — a near-empty portrait is trivially 'complete' but must NOT sound confident ──
    print("\n=== D. richness gate — silence isn't confidence (a 1-node portrait is trivially ~1.0) ===")
    n_tiny, comp_tiny = _completion(rt, {"only": base})
    print(f"   tiny portrait: n_nodes={n_tiny} completion={comp_tiny:.3f}  (vs coherent {comp_coh:.3f})")
    trap = comp_tiny >= comp_coh                 # the trap: emptiness reads as MORE collected
    gated = n_tiny < _CYCLE_MIN_NODES            # the caller's gate closes it (passes None)
    print(f"   trap is real (tiny ≥ coherent)           {_ok(trap)}")
    print(f"   gate closes it (n_tiny < _CYCLE_MIN_NODES={_CYCLE_MIN_NODES})   {_ok(gated)}")
    if not trap:
        fails.append(f"D: expected a near-empty portrait to read trivially collected ({comp_tiny:.3f})")
    if not gated:
        fails.append(f"D: the richness gate wouldn't exclude a {n_tiny}-node portrait")

    print("\n=== verdict ===")
    if fails:
        print("  **FAIL** — the collectedness→tone signal is off:")
        for f in fails:
            print(f"    ✗ {f}")
        sys.exit(1)
    print("  PASS — a collected thought speaks surer (lower temp), a scattered one stays neutral, the axis is")
    print("  SEPARATE from Q, the baseline is intact, and the richness gate keeps silence from sounding sure.")


if __name__ == "__main__":
    main()
