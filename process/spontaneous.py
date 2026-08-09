"""Spontaneous emission — V1 generator.spontaneous() porteр.

Surface a past pattern when current felt-state matches a stored snapshot as a
z-score outlier above the rest of memory. Anti-duplicate gate prevents re-firing
same emission on consecutive ticks while state stable.

«Wave engine думает о…» — content surfaces сама когда current state resonates
с specific memory. DMN-like mood-congruent autonomous recall: substrate в
idle reaches for memories STAMPED with a similar felt moment (Bower's mood-
congruent recall).

Query — `_state_phase_signature` (5-d body⊕affect) против `snap.context
['state_phases']`. Same pattern as `state_resonant_memories` (search_memory.py),
different sink: this fires as emission stream on z-score outlier, state_resonant
is an explicit pull. См. v1/src/wave_engine/generator.py spontaneous (lines 121-166).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from core.phase_memory import phase_proximity
from core.suppression_posterior import NEAR_SATURATED
from utils.swallow import swallowed


# Conventions
SPONTANEOUS_MIN_MEMORY = 5      # below this — substrate too sparse (domain)
SPONTANEOUS_Z_THRESHOLD = 2.0   # 2σ outlier — universal stats convention
SPONTANEOUS_DUP_THRESHOLD = NEAR_SATURATED  # ≈ 0.95 «near-duplicate» gate
SPONTANEOUS_MIN_AGE_SECONDS = 2.0  # skip «just-arrived» entries (domain)

# State signature weights — affect (valence/arousal) drives mood-congruent
# recall more strongly than body rhythm; same convention как state_resonant_
# memories (search_memory.py:103). 5-d shape from _state_phase_signature:
# body[0..3] + affect[2].
# felt-resonance weights are dim-aware now — search_memory.felt_resonance_weights


def spontaneous_recall(
    runtime,
    z_threshold: float = SPONTANEOUS_Z_THRESHOLD,
    duplicate_threshold: float = SPONTANEOUS_DUP_THRESHOLD,
    min_age_seconds: float = SPONTANEOUS_MIN_AGE_SECONDS,
    exclude_sources: Optional[set] = None,
) -> Optional[dict]:
    """Returns z-score outlier state-stamped memory entry OR None.

    Pipeline:
      1. Build state query from `_state_phase_signature` (5-d body⊕affect).
      2. Score every text+state-stamped snapshot via `phase_proximity` — same
         metric the explicit `state_resonant_memories` retrieval uses.
      3. Filter out exclude_sources (default {'voice'} — substrate doesn't
         echo own voice frames; only meaningful text emerges spontaneously).
      4. Anti-duplicate: skip if current state ≈ last emission signature.
      5. Z-score: (top - rest_mean) / rest_std > threshold — emission fires
         only когда ONE memory резонирует резко sharper than the rest. No
         outlier → silence (idle), не lazy top-1 emission.
      6. Mark signature, return {text, proximity, z, age, source}.
    """
    if exclude_sources is None:
        exclude_sources = {"voice"}
    memory = runtime.substrate.phase_memory
    if len(memory) < SPONTANEOUS_MIN_MEMORY:
        return None

    # State-phase query — substrate's «как мне сейчас». DMN-like recall reaches
    # для memories stamped с a similar felt moment.
    try:
        query = np.asarray(runtime._state_phase_signature(), dtype=float)
    except Exception:
        return None
    if query.size == 0:
        return None
    from process.search_memory import felt_resonance_weights
    weights = felt_resonance_weights(int(query.shape[0]))

    now = runtime.loop.ts

    # Anti-duplicate: same state как last emission → skip (substrate's mood
    # hasn't moved, no new emission). Compared в state-space, not phase-space.
    last_sig = getattr(runtime, "_spontaneous_last_signature", None)
    if last_sig is not None and last_sig.shape == query.shape:
        # phase_proximity ∈ [-1,1]; threshold convention близко с circular_sim.
        if float(phase_proximity(query, last_sig, weights=weights)) \
                > duplicate_threshold:
            return None

    # Score every text-bound state-stamped snapshot (shared scan; min_age skips
    # «just-arrived» entries, exclude_sources drops own voice frames).
    from process.search_memory import score_state_resonant
    scored = score_state_resonant(
        runtime, query, weights,
        exclude_sources=exclude_sources, min_age_seconds=min_age_seconds,
    )

    if len(scored) < 3:
        return None  # need enough rest для statistically meaningful z

    scored.sort(key=lambda x: x[0], reverse=True)
    top_prox, top_snap = scored[0]
    rest = np.array([p for p, _ in scored[1:]], dtype=float)
    rest_mean = float(rest.mean())
    rest_std = float(rest.std())
    if rest_std < 1e-6:
        return None  # degenerate distribution — no signal
    z = (top_prox - rest_mean) / rest_std
    if z <= z_threshold:
        return None

    # Mark signature к suppress same emission on next ticks
    runtime._spontaneous_last_signature = query.copy()
    return {
        "text": str(top_snap.context.get("text", ""))[:200],
        "source": str(top_snap.context.get("source", "")),
        "kind": str(top_snap.context.get("kind", "")),
        "sim": float(top_prox),
        "z": float(z),
        "age_seconds": float(max(0.0, now - top_snap.ts)),
        # Daydream re-seed payload — the surfaced memory's felt signature + mood,
        # so an idle substrate can REINSTATE it (runtime._daydream_drift) and
        # walk to a neighbour next recall. Empty/None when the snap predates it.
        "state_phases": list(top_snap.context.get("state_phases") or []),
        "valence": top_snap.context.get("valence"),
        # The surfaced snap's OWN signature phases (e.g. a seen frame's Gabor phases) so a
        # modality-specific reinstatement can re-light its cortical slot — a visual daydream
        # re-lights the visual slot, not just the felt body. Empty list if absent.
        "phases": [float(p) for p in getattr(top_snap, "phases", [])],
    }


# ── Time-keyed «rhythmic déjà vu» recall ──────────────────────────────────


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
            week_offset_seconds=None, top_k=10,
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


def maybe_fire_time_recall(runtime) -> None:
    """Per-tick autonomous time-keyed recall (autonomic Drive fire fn).

    Wraps `time_keyed_recall` and emits spontaneous event если found.
    Surfacing condition (recall actually happens) handled by the recall
    fn itself; this hook just adapts shape для urge-dispatch + event bus.
    """
    try:
        tr = time_keyed_recall(runtime)
        if tr and tr.get("text"):
            runtime._emit_event("spontaneous", tr)
            runtime._record_s1("time_recall")
    except Exception:
        swallowed()
