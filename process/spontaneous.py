"""Spontaneous emission — V1 generator.spontaneous() porteр.

Surface a past pattern when current phase config matches it as a
z-score outlier above the rest of memory. Anti-duplicate gate prevents
re-firing same emission on consecutive ticks while phase config stable.

«Wave engine думает о…» — content surfaces сама когда current state
resonates с specific memory.

См. v1/src/wave_engine/generator.py spontaneous (lines 121-166).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from core.suppression_posterior import NEAR_SATURATED


# Conventions
SPONTANEOUS_MIN_MEMORY = 5      # below this — substrate too sparse (domain)
SPONTANEOUS_Z_THRESHOLD = 2.0   # 2σ outlier — universal stats convention
SPONTANEOUS_DUP_THRESHOLD = NEAR_SATURATED  # ≈ 0.95 «near-duplicate» gate
SPONTANEOUS_MIN_AGE_SECONDS = 2.0  # skip «just-arrived» entries (domain)


def spontaneous_recall(
    runtime,
    z_threshold: float = SPONTANEOUS_Z_THRESHOLD,
    duplicate_threshold: float = SPONTANEOUS_DUP_THRESHOLD,
    min_age_seconds: float = SPONTANEOUS_MIN_AGE_SECONDS,
    exclude_sources: Optional[set] = None,
) -> Optional[dict]:
    """Returns z-score outlier text-bound memory entry OR None.

    Pipeline (V1 generator.spontaneous):
      1. Build current phase probe (body + timewaves)
      2. Retrieve all text-bound entries past min_age
      3. Filter out exclude_sources (default {'voice'} — substrate doesn't
         echo own voice frames, only meaningful text emerges spontaneously)
      4. Anti-duplicate: skip if current ≈ last emission signature
      5. Z-score: top_sim - rest_mean / rest_std > threshold
      6. Mark signature, return {text, sim, z, age, source}
    """
    if exclude_sources is None:
        exclude_sources = {"voice"}
    memory = runtime.substrate.phase_memory
    if len(memory) < SPONTANEOUS_MIN_MEMORY:
        return None

    # Query от substrate's current semantic context — cortical_text slot
    # [0,8). 8-d encoding matches stored text-bound entries (post-restructure).
    cortical = getattr(runtime, "_cortical_channels", None)
    if cortical is None or cortical.shape[0] < 8:
        return None
    query = np.asarray(cortical[0:8], dtype=float) % (2 * np.pi)
    # No context yet — zero slot means no text input has happened
    if float(np.abs(query).sum()) < 0.01:
        return None
    now = runtime.loop.ts

    # Anti-duplicate: same query как last emission → skip
    last_sig = getattr(runtime, "_spontaneous_last_signature", None)
    if last_sig is not None and last_sig.shape == query.shape:
        from core.phase_memory import circular_similarity
        if circular_similarity(query, last_sig) > duplicate_threshold:
            return None

    results = memory.retrieve(
        query, top_k=len(memory), min_similarity=0.0,
        min_age_seconds=min_age_seconds, now=now,
    )
    # Filter к text-bound entries, exclude noisy/echo sources
    text_matches = [
        (sim, snap) for _idx, sim, snap in results
        if snap.context and snap.context.get("text")
           and snap.context.get("source") not in exclude_sources
    ]
    if len(text_matches) < 3:
        return None  # need enough rest для statistically meaningful z

    sims = np.array([s for s, _ in text_matches])
    top_sim, top_snap = text_matches[0]
    rest = sims[1:]
    rest_mean = float(rest.mean())
    rest_std = float(rest.std())
    if rest_std < 1e-6:
        return None  # degenerate distribution — no signal
    z = (top_sim - rest_mean) / rest_std
    if z <= z_threshold:
        return None

    # Mark signature к suppress same emission on next ticks
    runtime._spontaneous_last_signature = query.copy()
    return {
        "text": str(top_snap.context.get("text", ""))[:200],
        "source": str(top_snap.context.get("source", "")),
        "kind": str(top_snap.context.get("kind", "")),
        "sim": float(top_sim),
        "z": float(z),
        "age_seconds": float(max(0.0, now - top_snap.ts)),
    }


# ── Time-keyed «rhythmic déjà vu» recall ──────────────────────────────────


TIME_RECALL_MIN_SIMILARITY = 0.7   # circadian-resonance threshold (domain)
TIME_RECALL_MIN_GRAPH_NODES = 10   # below this — substrate too sparse
TIME_RECALL_MIN_NODE_AGE_HOURS = 2.0  # don't déjà vu «sec ago» creations


def time_keyed_recall(runtime) -> Optional[dict]:
    """Rhythmic déjà vu — graph nodes from a similar circadian / weekly
    point in the past surface when current time-of-day pattern matches.

    Parallel к `spontaneous_recall` but probes via `TimeWaves.phases_at`
    instead of cortical-text phases — «помнишь, в это время в прошлый
    вторник ты думал о X».

    Pipeline:
      1. Skip if graph too sparse (< MIN_GRAPH_NODES)
      2. Query `resonant_at_time(week_offset=None)` — current moment
         projected on circadian/ultradian/infradian carriers
      3. Filter к nodes older than MIN_NODE_AGE_HOURS (no fresh creations)
      4. Anti-duplicate via `_time_recall_last_node_id`
      5. Return top-similarity hit когда above threshold

    Returns dict {text, source='time_recall', kind, sim, age_seconds,
    node_id} OR None.
    """
    try:
        if len(runtime.graph.nodes) < TIME_RECALL_MIN_GRAPH_NODES:
            return None
    except Exception:
        return None

    try:
        hits = runtime.resonant_at_time(
            week_offset_seconds=None,
            top_k=10,
            min_similarity=TIME_RECALL_MIN_SIMILARITY,
        )
    except Exception:
        return None
    if not hits:
        return None

    now = runtime.loop.ts
    min_age_sec = TIME_RECALL_MIN_NODE_AGE_HOURS * 3600.0
    last_node_id = getattr(runtime, "_time_recall_last_node_id", None)

    for hit in hits:
        node_id = hit.get("node_id") or hit.get("id")
        if node_id is None:
            continue
        if last_node_id is not None and int(node_id) == int(last_node_id):
            continue
        node = runtime.graph.nodes.get(int(node_id))
        if node is None:
            continue
        age = float(max(0.0, now - float(getattr(node, "ts", now))))
        if age < min_age_sec:
            continue
        text = (
            getattr(node, "content", "")
            or hit.get("text")
            or ""
        )
        if not text:
            continue
        # Mark signature к prevent re-firing same déjà vu
        runtime._time_recall_last_node_id = int(node_id)
        return {
            "text": str(text)[:200],
            "source": "time_recall",
            "kind": str(getattr(node, "type", "graph_node")),
            "sim": float(hit.get("similarity", 0.0)),
            "age_seconds": age,
            "node_id": int(node_id),
        }
    return None
