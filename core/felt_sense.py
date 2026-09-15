"""Felt-sense — the slow interoceptive self-model: valence / agency / burnout, the baseline `StateVector.aux` relaxes to.

Each axis is a running mean whose inertia grows with accumulated evidence (`precision`): fresh → labile, after much
consistent evidence → sticky. The only rate is the substrate's universal forgetting (`KERNEL_DECAY_PER_TICK`), so the
mood lives on ≈ 1/decay ticks. A surprising input adds a one-tick thaw to `decay` — the phasic-ACh injection taken at
the appraisal, not read off chem[3], whose own noise is as slow and as large as a real bump.
"""

from __future__ import annotations

import numpy as np


def update_felt(
    felt: np.ndarray,
    precision: np.ndarray,
    evidence: np.ndarray,
    decay: float,
) -> tuple[np.ndarray, np.ndarray]:
    """One felt-sense step → new `(felt, precision)`.

    `felt`, `precision`, `evidence` have shape (3,) — valence / agency / burnout. `np.nan` in `evidence` means no
    evidence on that axis this tick: it is not updated, its precision only decays. `decay` — the per-tick precision
    leak (`KERNEL_DECAY_PER_TICK` ⊕ the thaw).
    Running mean with growing inertia: gain = 1/(precision + 1), precision ← (precision + 1_evidence)·(1 − decay).
    At equilibrium gain ≈ decay > 0, so the feeling never freezes.
    """
    felt = np.asarray(felt, dtype=float).copy()
    precision = np.asarray(precision, dtype=float).copy()
    e = np.asarray(evidence, dtype=float)
    have = np.isfinite(e)

    gain = np.where(have, 1.0 / (precision + 1.0), 0.0)
    felt = felt + gain * np.where(have, e - felt, 0.0)
    precision = np.where(have, precision + 1.0, precision) * (1.0 - float(decay))

    # a running mean of in-range evidence stays in range; the clip guards against a stray out-of-range value
    felt[0] = min(1.0, max(-1.0, felt[0]))   # valence  ∈ [-1, 1]
    felt[1] = min(1.0, max(-1.0, felt[1]))   # agency   ∈ [-1, 1]
    felt[2] = min(1.0, max(0.0, felt[2]))    # burnout  ∈ [0, 1]
    return felt, precision
