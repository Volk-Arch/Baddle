"""Clinical-perturbation probe — psychiatric regimes EMERGE from substrate dynamics.

Validates the depressive basin (`docs/substrate-now.ru.md` § 13a: 5HT decays without Hebbian reinforcement) and the roadmap
«Clinical-perturbation validation» candidate. No tuned pathology code: push the
substrate with sustained appraisal and read the emergent phenomenology + recovery.

DEPRESSION (machinery exists). Sustained −valence / −agency →
  • the felt-sense locks negative as precision (inertia) accumulates;
  • the felt→baseline offset sags the DA (gain) AND 5HT (hyst) set-points — anhedonia
    / psychomotor-slow live here (core.diffusion_dynamics.felt_baseline_offset);
  • ONE good moment barely moves the locked mood (the basin / hysteresis, §7);
  • recovery is slow but never frozen (it always tracks sustained counter-evidence);
  • the depressed equilibrium is STABLE — mood inertia, not runaway to the floor.

AUTISM (candidate). Inflexible high precision (focus = Q-factor) makes the substrate
trust the sharp local «thread» predictor over the broad «weather» one →
  • surprise-intolerance on an off-thread input;
  • detail-over-gestalt (follows the local detail, unbothered by a gestalt mismatch).
Shown both at the appraisal-function level (focus hand-set) AND at the substrate level
(focus = the REAL Q-factor read off a confident-posterior + locked-rhythm state). NB:
Kuramoto body-coherence ≠ cognitive «central coherence» — a high-Q lock produces LOW
reliance on the global predictor, so the weak-central-coherence / detail-bound phenotype
is what emerges.

Run from repo root:  python scripts/clinical_probe.py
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

from core.main_loop import MainLoop
from core.projections import posterior_confidence, q_factor
from core.soul import Substrate


def _ok(cond: bool) -> str:
    return "PASS" if cond else "**FAIL**"


def _run(loop: MainLoop, rng, n: int, v=None, ag=None) -> None:
    """Tick n times, optionally injecting sustained felt valence/agency evidence
    each tick (tick() consumes + clears the pending buffers)."""
    for _ in range(n):
        if v is not None:
            loop._pending_felt_valence = v
        if ag is not None:
            loop._pending_felt_agency = ag
        loop.tick(rng=rng)


def _mean_chem(loop: MainLoop, seed: int, n: int, v=None, ag=None) -> np.ndarray:
    """Tick n times (optionally perturbed) under a fixed RNG seed; return the mean
    5-axis chem over the window. Same seed across two loops → identical noise +
    timewave phase, so a difference of means isolates the systematic (felt) effect."""
    rng = np.random.default_rng(seed)
    acc = np.zeros(5)
    for _ in range(n):
        if v is not None:
            loop._pending_felt_valence = v
        if ag is not None:
            loop._pending_felt_agency = ag
        loop.tick(rng=rng)
        acc += loop.state.chem
    return acc / n


def _one_good_moment(loop: MainLoop, seed: int) -> float:
    """Apply ONE strongly-positive valence tick; return Δfelt[0] it produced."""
    before = float(loop.substrate.felt[0])
    loop._pending_felt_valence = 1.0
    loop.tick(rng=np.random.default_rng(seed))
    return float(loop.substrate.felt[0]) - before


def main() -> None:
    checks: list[bool] = []

    # ===================== DEPRESSION =====================
    print("=== DEPRESSION — sustained negative appraisal drives the basin ===")
    # Drive a substrate into a depressed regime: relentless −valence + −agency
    # (failure). 8000 ticks ≈ 27 min @5Hz of consistent bad input.
    dep = Substrate.fresh(seed=3)
    dloop = MainLoop(dep)
    _run(dloop, np.random.default_rng(3), 8000, v=-0.6, ag=-0.6)
    fv, fa, fb = float(dep.felt[0]), float(dep.felt[1]), float(dep.felt[2])
    pv = float(dep.felt_precision[0])

    # D1 — felt valence + agency lock negative (the phenomenology), precision grew.
    d1 = fv < -0.3 and fa < -0.3 and pv > 1000.0
    print(f"   D1 felt locks negative + inertia↑:  {_ok(d1)}  "
          f"(val={fv:.3f} agency={fa:.3f} burnout={fb:.3f} prec={pv:.0f})")

    # Healthy twin: same seed → same noise + circadian, only the felt offset differs.
    hea = Substrate.fresh(seed=3)
    hloop = MainLoop(hea)
    _run(hloop, np.random.default_rng(3), 8000)  # idle: ambient +valence only

    # Measure both over the SAME 2000-tick window (seed 99 → identical noise/phase).
    dep_chem = _mean_chem(dloop, 99, 2000, v=-0.6, ag=-0.6)
    hea_chem = _mean_chem(hloop, 99, 2000)

    # D2 — DA (gain) set-point sags: anhedonia / psychomotor-slow.
    d2 = dep_chem[0] < hea_chem[0] - 0.015
    print(f"   D2 DA set-point sags (anhedonia):   {_ok(d2)}  "
          f"(depressed DA={dep_chem[0]:.3f} < healthy {hea_chem[0]:.3f})")

    # D3 — 5HT (hyst/stability) also sags — a distinct depressive-chem facet.
    d3 = dep_chem[1] < hea_chem[1] - 0.003
    print(f"   D3 5HT/stability sags too:          {_ok(d3)}  "
          f"(depressed 5HT={dep_chem[1]:.3f} < healthy {hea_chem[1]:.3f})")

    # D4 — THE BASIN (§7): one good moment barely moves the LOCKED mood, while the
    # same tick visibly moves a FRESH substrate (low precision = labile).
    d_locked = _one_good_moment(dloop, 1)
    fresh = Substrate.fresh(seed=5)
    floop = MainLoop(fresh)
    d_fresh = _one_good_moment(floop, 5)
    d4 = d_locked < 0.005 and d_fresh > 0.02 and d_locked < 0.15 * d_fresh
    print(f"   D4 basin — 1 good moment ≈ no-op:   {_ok(d4)}  "
          f"(Δfelt locked={d_locked:.4f} vs fresh={d_fresh:.4f}, "
          f"{d_fresh / max(d_locked, 1e-9):.0f}× stickier)")

    # D5 — recovery is SLOW but real: sustained +valence climbs back gradually
    # (100 ticks not enough) and never freezes (still climbing over a long stretch).
    v0 = float(dep.felt[0])
    _run(dloop, np.random.default_rng(11), 100, v=0.6, ag=0.6)
    v_short = float(dep.felt[0])
    _run(dloop, np.random.default_rng(12), 20000, v=0.6, ag=0.6)
    v_long = float(dep.felt[0])
    d5 = v_short > v0 and v_short < 0.0 and v_long > v_short
    print(f"   D5 recovery slow but never frozen:  {_ok(d5)}  "
          f"(val {v0:.3f} → +100t {v_short:.3f} → +20000t {v_long:.3f})")

    # D6 — bounded: stable depressed equilibrium, DA never pinned to the 0.05 floor.
    d6 = dep_chem[0] > 0.1 and -1.0 <= fv <= 1.0 and 0.0 <= fb <= 1.0
    print(f"   D6 bounded (mood inertia, no crash): {_ok(d6)}  "
          f"(DA={dep_chem[0]:.3f} well above 0.05 floor)")

    checks += [d1, d2, d3, d4, d5, d6]

    # ⊗ 09-14: раздел «autism / Q-lock» снят — судил `precision_weighted_surprise`, снесённый как примитив без читателя

    print(f"\n=== {sum(bool(x) for x in checks)}/{len(checks)} checks passed ===")


if __name__ == "__main__":
    main()
