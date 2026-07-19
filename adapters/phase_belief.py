"""belief_core → cortical-channel encoding — the wave neocortex joins the binding field.

Replaces the RAG channel, which carried a stable HASH of a retrieved graph node's id at a
rank-dependent slot. That code has no metric: two semantically close nodes get unrelated phases, so
STDP could only ever bind exact repeats. Measured with a controlled probe (`scripts/rag_binding.py`,
plus an unrelated-pair baseline it lacked): training on a shared retrieval pushed the RELATED pair
apart while the unrelated one drifted together — binding specificity −0.102. Anti-binding, not weak
binding. And the graph is the organ that is retiring; belief is the one that recognises
(`docs/graph-roles.ru.md`).

belief's own phases DO carry a metric — measured against embedder cosine on real learned concepts,
correlation +0.83 with the full range in use (холод/мороз 0.47, гитара/воспоминание ≈ 0.00 against a
0.0003 random floor). So the field finally gets a memory channel whose distances mean something.

WHY A SUBSET AND NOT A PROJECTION. belief is 256 units and the slot is narrower, so something has to
give. Measured both ways at every width from 4 to 128: taking a fixed random SUBSET of belief's
oscillators preserves the portrait's metric BETTER than a Gaussian projection of it, everywhere
(at 64: 0.633 vs 0.513; at 128: 0.836 vs 0.653). Phase is not a linear quantity — mixing many
oscillators with random weights is a random walk on the circle and destroys pairwise relations, while
a subset keeps the exact phases of the units it samples. Same reason the substrate compares phases
channel-wise everywhere else.

WIDTH. 64 keeps 0.633 of the full portrait's metric; 128 would keep 0.836 but would make belief half
of the field's entire input and drown the sensory modalities — `W_in` scales as 1/√n_channels, so
every existing slot's share shrinks as this one grows. 64 matches the semantic slot, which is the
other wide meaning-carrier.
"""

from __future__ import annotations

import numpy as np


# Width of belief's slot in the cortical field. See the module docstring: 64 preserves 0.633 of the
# held portrait's metric while leaving the sensory slots their share of the field.
BELIEF_DIM = 64

# Which of belief's oscillators are tapped. Seed-deterministic, so the same units feed the same
# channels across restarts and STDP keeps learning against a stable mapping — the property the old
# node-id hash was reaching for, on a code that actually carries distance.
_TAP_SEED = 4242
_taps: "dict[int, np.ndarray]" = {}


def belief_taps(n_units: int, n_channels: int = BELIEF_DIM) -> np.ndarray:
    """Indices of the belief oscillators wired to the cortical slot (cached per width)."""
    key = (n_units << 16) | n_channels
    idx = _taps.get(key)
    if idx is None:
        if n_channels >= n_units:
            idx = np.arange(n_units)
        else:
            idx = np.sort(np.random.default_rng(_TAP_SEED).choice(
                n_units, size=n_channels, replace=False))
        _taps[key] = idx
    return idx


def encode_portrait(portrait_phases, n_channels: int = BELIEF_DIM) -> np.ndarray:
    """The held portrait → (n_channels,) phases. Empty portrait → zeros (a silent channel).

    `portrait_phases` is `belief_core.held_portrait()[0]` — the superposition of everything the wave
    neocortex currently holds, i.e. «что сейчас в голове целиком». Silent rather than noisy when
    nothing is held: a zero phase against a non-zero sensory pattern simply doesn't bind.
    """
    out = np.zeros(n_channels, dtype=float)
    if portrait_phases is None:
        return out
    ph = np.asarray(portrait_phases, dtype=float).reshape(-1)
    if ph.size == 0:
        return out
    idx = belief_taps(ph.size, n_channels)
    take = min(n_channels, idx.size)
    out[:take] = ph[idx[:take]] % (2.0 * np.pi)
    return out
