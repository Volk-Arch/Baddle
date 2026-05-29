"""Felt-sense — the substrate's slow interoceptive self-model.

Three axes (valence / agency / burnout) — `StateVector.aux` — form a held
«чувство того, как я» that the substrate cannot describe as numbers but
*feels*. It is NOT a readout handed to the LLM. It works через the substrate's
own machinery:

  - it is the slow `baseline_aux` that `aux` relaxes toward each tick, so the
    fast state always carries the slow feeling as its centre of mass;
  - it sits in `_state_phase_signature`, so `state_resonance` recalls «what I
    expressed when I felt like NOW» — the feeling reaches the LLM as resonant
    *memory*, never as injected metric values.

Emergent timescale — NO tuned mood constant. Each axis is a running mean whose
inertia GROWS with accumulated evidence (`precision`). Cold/fresh → labile (a
feeling takes shape fast); once consistent evidence has piled up → sticky (the
mood resists a single contrary moment). The only rate is the substrate's
EXISTING universal forgetting (`KERNEL_DECAY_PER_TICK`, the same leak the
posterior kernel banks use), passed in as `decay`. At equilibrium the per-tick
gain ≈ `decay`, so the felt-sense timescale ≈ `1/decay` ticks — inherited from
how the substrate already forgets everything else, not a new knob. The mood
therefore lives on the substrate's own memory horizon (hours), not on the
8-second chem-relaxation horizon.

What falls out for free (not coded as rules):
  - **Depression** = a high-precision negative valence: many consistent bad
    moments have accumulated, so one good interaction barely moves it; it lifts
    only as counter-evidence accumulates (or when plasticity re-opens — see the
    ACh-thaw note below).
  - **Burnout that sticks** = `aux[2]` integrates the chem burnout-pattern over
    hours instead of flickering, so it can no longer cycle twice an hour.

Chunk-2 refinement (deferred): boost `decay` by phasic ACh (chem[3] above its
autonomous baseline = a learning/surprise moment) so a jolt re-opens the
feeling faster — making the timescale state-dependent rather than fixed.
Non-trivial to do constant-free + meaningful (phasic ACh is small and ~0±noise
at calm — raw as `decay` it's negligible or fires on calm-noise); see
planning/roadmap.md «ACh-thaw» for the difficulty + design hints.
"""

from __future__ import annotations

import numpy as np


def update_felt(
    felt: np.ndarray,
    precision: np.ndarray,
    evidence: np.ndarray,
    decay: float,
) -> tuple[np.ndarray, np.ndarray]:
    """One emergent felt-sense step. Returns new `(felt, precision)` arrays.

    Args:
        felt: current slow interoceptive state, shape (3,) — valence/agency/
            burnout.
        precision: accumulated evidence count per axis, shape (3,) — the inertia.
        evidence: this tick's evidence per axis, shape (3,). Use `np.nan` for an
            axis with no evidence this tick (sparse signals: valence on input,
            agency on action outcome); that axis is not updated, only decays.
        decay: per-tick precision leak — pass the substrate's universal
            `KERNEL_DECAY_PER_TICK`. Sets the emergent timescale (~1/decay ticks).

    The update is a Bayesian running mean with growing inertia:
        gain = 1 / (precision + 1)          # shrinks as evidence accumulates
        felt += gain · (evidence − felt)    # only where evidence is finite
        precision = (precision + 1_evidence) · (1 − decay)
    Never freezes: at equilibrium gain ≈ decay > 0, so the feeling always
    tracks sustained evidence — just slowly (over ~1/decay ticks).
    """
    felt = np.asarray(felt, dtype=float).copy()
    precision = np.asarray(precision, dtype=float).copy()
    e = np.asarray(evidence, dtype=float)
    have = np.isfinite(e)

    gain = np.where(have, 1.0 / (precision + 1.0), 0.0)
    felt = felt + gain * np.where(have, e - felt, 0.0)
    precision = np.where(have, precision + 1.0, precision) * (1.0 - float(decay))

    # Stay in interoceptive ranges (evidence is in-range so the convex running
    # mean is too; clip guards against a stray out-of-range evidence value).
    felt[0] = min(1.0, max(-1.0, felt[0]))   # valence  ∈ [-1, 1]
    felt[1] = min(1.0, max(-1.0, felt[1]))   # agency   ∈ [-1, 1]
    felt[2] = min(1.0, max(0.0, felt[2]))    # burnout  ∈ [0, 1]
    return felt, precision
