"""RAG → cortical-channel encoding.

Companion к the phonemic channel: where phonemic carries the FORM of a message
(text → IPA → cochlear → 21 phases), RAG carries WHICH past nodes resonated с
this message (top-K cosine retrievals → K phases). Together они let
CorticalResonator's STDP tie a phonemic pattern к the units that activate when
specific past nodes are retrieved — the substrate's path к binding form к
concept (e.g. «кот» and «кошка» retrieve overlapping nodes → STDP gradually
ties both phonemic patterns к the same activation cluster).

The mapping node_id → phase is a stable deterministic hash, so each graph node
has a permanent angle on the circle. Restarts preserve identities; STDP can
keep learning across sessions.
"""

from __future__ import annotations

import hashlib

import numpy as np


# Top-K RAG channels into the cortical input. 4 is modest — top-3 retrievals
# from the LLM gateway leave one slot of headroom, and the layout stays
# 21+3+4+3 = 31 total channels.
RAG_DIM = 4

# Hash modulus for node_id → phase. Big enough that 2π / M is fine-grained
# beyond practical phase precision; small enough к stay в Python int.
_HASH_MOD = 10_000_000


def node_id_to_phase(node_id: int) -> float:
    """Stable angle ∈ [0, 2π) for a graph node id. Deterministic SHA-1 hash."""
    h = hashlib.sha1(str(int(node_id)).encode("utf-8")).hexdigest()
    bucket = int(h[:12], 16) % _HASH_MOD
    return (bucket / _HASH_MOD) * 2.0 * np.pi


def encode_retrieved(
    retrieved: list[tuple[int, float]] | None,
    n_channels: int = RAG_DIM,
) -> np.ndarray:
    """Map a retrieval list [(node_id, similarity), ...] к (n_channels,) phases.

    Input is already sorted desc by similarity (graph.retrieve_similar's
    contract). The strongest match lands at slot 0, etc. Fewer than n_channels
    hits → remaining slots stay at 0 (silent channel — STDP simply doesn't
    bind on a zero phase against a non-zero phonemic).
    """
    out = np.zeros(n_channels, dtype=float)
    if not retrieved:
        return out
    for i, hit in enumerate(retrieved[:n_channels]):
        try:
            nid = int(hit[0])
        except (TypeError, ValueError, IndexError):
            continue
        out[i] = node_id_to_phase(nid)
    return out
