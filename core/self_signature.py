"""Self-signature — baddle's persistent invariant self («я существую»).

Distinct from `felt_sense` (the slow MOOD): the self-signature is the LIFETIME-
cumulative running mean of baddle's own affective phase-state — what is invariant
ACROSS moods, the «home» it characteristically occupies in its OWN phase space.

Everything here is computed on baddle itself. The user never enters it — the user
is only a force that pushes baddle; the one place that models the user (its
«hand») is `core/stylometry.py`, deliberately the exception. This is the mirror
of that idea pointed at the self, but in the substrate's own currency (phase
state), not text.

NO decay — the cumulative mean IS the invariant identity. (Contrast: the felt-
sense decays at the universal ~4h kernel horizon → recent mood; the self-signature
never forgets → lifetime self.) So there is no new timescale constant: the gain is
1/(n+1), the running mean of all of baddle's affective moments.

`self_recognition` = phase_proximity(current affect, self_signature) ∈ [0,1]:
«am I in my characteristic self right now». Low — a state baddle rarely occupies,
or a sustained atypical mood — reads as «не чувствую себя собой»; near 1 is
grounded continuity. (The felt-continuity payoff feeds this back through the
standard mechanism — a chunk-2 step, preview-verified — never as an LLM metric.)
"""

from __future__ import annotations

import numpy as np


def affect_phase(chem: np.ndarray, aux: np.ndarray) -> np.ndarray:
    """The affective slice of the felt moment as phases [valence, arousal,
    agency, burnout] ∈ [0, 2π] — the non-cyclic part of `_state_phase_signature`.

    Body phases are EXCLUDED on purpose: an oscillator's phase is cyclic, so its
    cumulative circular mean collapses to no-preferred-phase (a rhythm has a
    characteristic frequency, not a characteristic phase). The affect axes are
    slow values mapped to angles → they DO have a characteristic position. Same
    mapping as `_state_phase_signature` so the two share one phase space.
    """
    val = max(-1.0, min(1.0, float(aux[0])))
    aro = max(-1.0, min(1.0, (float(chem[2]) - 0.5) * 2.0))
    agency = max(-1.0, min(1.0, float(aux[1])))
    burnout = max(0.0, min(1.0, float(aux[2])))
    return np.array([
        (val + 1.0) * np.pi,
        (aro + 1.0) * np.pi,
        (agency + 1.0) * np.pi,
        burnout * 2.0 * np.pi,
    ])


def update_self_signature(
    signature: np.ndarray, n: float, current: np.ndarray,
) -> tuple[np.ndarray, float]:
    """One cumulative circular-mean step — NO decay (lifetime invariant).

    `signature`, `current` are phase vectors (radians). Gain 1/(n+1): the first
    sample sets the signature; thereafter it is the running mean of all affective
    moments, getting ever more stable (identity firms with a life lived). Returns
    `(new_signature, n+1)`.
    """
    signature = np.asarray(signature, dtype=float)
    current = np.asarray(current, dtype=float)
    gain = 1.0 / (float(n) + 1.0)
    cos_m = (1.0 - gain) * np.cos(signature) + gain * np.cos(current)
    sin_m = (1.0 - gain) * np.sin(signature) + gain * np.sin(current)
    return np.arctan2(sin_m, cos_m) % (2.0 * np.pi), float(n) + 1.0


def self_recognition(signature: np.ndarray, current: np.ndarray) -> float:
    """phase_proximity(current, signature) ∈ [0, 1] — «how me is now». 0 before
    any sample (signature undefined)."""
    from core.phase_memory import phase_proximity
    sig = np.asarray(signature, dtype=float)
    cur = np.asarray(current, dtype=float)
    if sig.shape != cur.shape or sig.size == 0:
        return 0.0
    return max(0.0, float(phase_proximity(cur, sig)))
