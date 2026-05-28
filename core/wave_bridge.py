"""WaveBridge — cross-subsystem phase coherence query (universal address space).

Per `docs/wave-paradigm.md` § «Phase signature as universal address space»:
brain integrates components без friction через phase coupling as universal
protocol. Cortical clusters communicate когда their phases align — что fires
together gets phase-coupled together.

Baddle equivalent — phase signature as metadata convention. Production events
across subsystems (PhaseMemory snapshots, ActionGraph nodes, dispatcher
Signals, LLM responses) tag output с phases_at_creation. WaveBridge provides
unified query primitive `find_resonant(probe_phases, sources, ...)` that
scans all registered sources, returning ranked coherent items.

**Capabilities unlocked:**
- Cross-subsystem recall — graph nodes + memory + interventions surface
  together when their creation-time phases resonate с current state
- Sleep cycle consolidation spans components, не только PhaseMemory
- Attention substrate-driven — high-coherence items surface без explicit
  attention manager
- DMN/insight emerges from cross-component resonance
- LLM gating без explicit rules — LLM call fires только when graph + memory
  phases give insufficient resonance (substrate «нужно достроить»)

**Implementation pattern — minimal metadata convention.** Не infrastructure
overhaul. Каждое extension small (subsystem registers query function,
production sites pass phases at creation). Cumulative effect — frictionless
integration.

Canonical phase signature: substrate's cortical_text slot [0, 8) — current
semantic context per companion paradigm. Other subsystems могут use
different lengths; WaveBridge skips mismatched shapes (no error).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np


# Source query function contract:
#   fn(probe_phases: np.ndarray, min_similarity: float, top_k: int)
#       -> list[dict] с keys:
#         - similarity: float ∈ [0, 1] — higher = more resonant
#         - kind: str — source-specific subclassification ('memory_snapshot',
#           'graph_node', 'signal', etc.)
#         - text: str — human-readable summary
#         - ts: float | None — production timestamp
#         - payload: dict — source-specific extras (node_id, snapshot_idx, etc.)
SourceQueryFn = Callable[[np.ndarray, float, int], list[dict[str, Any]]]


class WaveBridge:
    """Cross-subsystem phase coherence lookup.

    Sources register query functions; find_resonant aggregates + ranks
    across registered sources. Universal address space через phase signature.
    """

    def __init__(self) -> None:
        self._sources: dict[str, SourceQueryFn] = {}

    def register(self, name: str, query_fn: SourceQueryFn) -> None:
        """Register source с query function.

        query_fn(probe, min_similarity, top_k) → list of dicts.
        Each result item must have `similarity` key; other fields documented
        in module docstring.
        """
        self._sources[name] = query_fn

    def unregister(self, name: str) -> None:
        self._sources.pop(name, None)

    def sources(self) -> list[str]:
        return list(self._sources.keys())

    def find_resonant(
        self,
        probe_phases: np.ndarray,
        sources: list[str] | None = None,
        top_k: int = 10,
        min_similarity: float = 0.0,
        per_source_top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Query всех registered sources (or subset) + return ranked results.

        Args:
            probe_phases: phase vector to match against
            sources: subset of source names; None = all registered
            top_k: max total results returned
            min_similarity: cutoff threshold (sources may have own floor)
            per_source_top_k: max from each source before global merge.
                Default = top_k * 2 (give each source generous quota так
                что cross-source ranking has enough к compare).

        Returns: list of dicts sorted by similarity desc. Each dict includes
            'source' key с registered name plus source's own fields.
        """
        probe = np.asarray(probe_phases, dtype=float)
        if probe.size == 0:
            return []
        if per_source_top_k is None:
            per_source_top_k = max(top_k * 2, top_k)

        names = sources if sources is not None else list(self._sources.keys())
        all_results: list[dict[str, Any]] = []
        for name in names:
            fn = self._sources.get(name)
            if fn is None:
                continue
            try:
                items = fn(probe, min_similarity, per_source_top_k)
            except Exception:
                # Source failure isolated — other sources still queried.
                # WaveBridge is read-only; никогда не должна крашить tick chain.
                continue
            for item in items:
                if "similarity" not in item:
                    continue
                # Inject source provenance (overwrites any colliding key).
                item = dict(item)
                item["source"] = name
                all_results.append(item)

        all_results.sort(
            key=lambda r: float(r.get("similarity", 0.0)),
            reverse=True,
        )
        return all_results[:top_k]


# ── Source query helpers ──────────────────────────────────────────────────


def query_phase_memory(memory) -> SourceQueryFn:
    """Build SourceQueryFn for PhaseMemory snapshots.

    `memory` = PhaseMemory instance. Uses circular_similarity via existing
    `retrieve` method.
    """
    def _fn(probe: np.ndarray, min_similarity: float, top_k: int) -> list[dict]:
        hits = memory.retrieve(
            probe, top_k=top_k, min_similarity=min_similarity,
        )
        out: list[dict] = []
        for idx, sim, snap in hits:
            ctx = dict(snap.context or {})
            out.append({
                "similarity": float(sim),
                "kind": "memory_snapshot",
                "text": str(ctx.get("text", "")),
                "ts": float(snap.ts),
                "payload": {
                    "snapshot_idx": int(idx),
                    "weight": float(snap.weight),
                    "context": ctx,
                },
            })
        return out
    return _fn


def query_action_graph(graph) -> SourceQueryFn:
    """Build SourceQueryFn for ActionGraph nodes tagged с phases_at_creation.

    Iterates nodes; skips deleted, untagged, or shape-mismatched. Uses
    circular_similarity (V1 math) to preserve phase periodicity.

    Threshold is substrate-relative — adaptive `mean + 2σ` outlier criterion
    on the candidates' own distribution (same primitive `phase_memory.retrieve`
    uses). `min_similarity` parameter becomes a hard floor that adaptive can
    only raise. Sharp resonance tightens the filter automatically; broad
    noise → falls back к the floor.
    """
    from .phase_memory import adaptive_resonance_threshold, circular_similarity

    def _fn(probe: np.ndarray, min_similarity: float, top_k: int) -> list[dict]:
        candidates: list[tuple[float, dict]] = []
        for node in graph.nodes:
            if node.scope == "deleted":
                continue
            # Signal-event nodes («signal:novelty/recall/dissonance») —
            # substrate's dispatcher event-log (timeline/dedup/history), НЕ
            # семантическая память. Их текст = литерал-метка, эмбедится
            # одинаково → дубли-шум в резонансе. Держим в графе (event-log),
            # но из resonance retrieval исключаем у источника.
            if node.type == "signal":
                continue
            tag = (node.extras or {}).get("phases_at_creation")
            if not tag:
                continue
            phases = np.asarray(tag, dtype=float)
            if phases.shape != probe.shape:
                continue
            sim = circular_similarity(probe, phases)
            candidates.append((sim, {
                "similarity": float(sim),
                "kind": "graph_node",
                "text": str(node.text)[:200],
                "ts": (node.extras or {}).get("phases_ts"),
                "payload": {
                    "node_id": int(node.id),
                    "node_type": str(node.type),
                    "topic": str(node.topic),
                    "confidence": float(node.confidence),
                    "replay_touches": int(node.replay_touches),
                },
            }))

        if not candidates:
            return []

        sims = np.array([c[0] for c in candidates], dtype=float)
        effective_min = adaptive_resonance_threshold(
            sims, hard_floor=float(min_similarity),
        )
        results = [item for (sim, item) in candidates if sim >= effective_min]
        results.sort(key=lambda r: r["similarity"], reverse=True)
        return results[:top_k]
    return _fn


# Per-channel weights for the timewave-source [circadian, ultradian,
# infradian]. Circadian-dominant — «same hour of day» is the common
# «оценка динамики» query; ultradian down-weighted (it swings fast within
# the 90-min cycle and would otherwise add noise). Infradian carries «same
# point in the week». См. V3 merger plan Phase 3a ⚠-item.
DEFAULT_TIMEWAVE_WEIGHTS = (0.55, 0.10, 0.35)


def query_timewaves(graph, weights=DEFAULT_TIMEWAVE_WEIGHTS) -> SourceQueryFn:
    """Build SourceQueryFn for time-keyed retrieval over ActionGraph nodes.

    Each node's 3-channel timewave signature (circadian / ultradian /
    infradian) is derived от its `created_at` timestamp — time IS the
    address, no stored tag. Ranks by weighted `phase_proximity`, NOT
    `circular_similarity`: the latter is shift-invariant, so it matches
    distant moments whose Δ-vector is uniform — wrong for time-keyed
    retrieval (см. tools/time_reverse_experiment.py).

    The probe must be a 3-d timewave signature (`TimeWaves.phases_at`);
    query via `find_resonant(probe, sources=["timewaves"])` so 8-d
    semantic probes don't reach here — the shape guard skips them anyway.
    Negative proximity (opposite moments) clamps к 0 — not a match.

    Threshold substrate-relative — adaptive `mean + 2σ` outlier criterion
    same primitive as `query_action_graph` (metric-agnostic). `min_similarity`
    parameter is a hard floor adaptive can only raise.
    """
    from .phase_memory import adaptive_resonance_threshold, phase_proximity
    from .timewaves import TimeWaves, week_seconds_from_iso

    w = np.asarray(weights, dtype=float)

    def _fn(probe: np.ndarray, min_similarity: float, top_k: int) -> list[dict]:
        if probe.shape != (TimeWaves.N_CHANNELS,):
            return []  # not a timewave probe — semantic 8-d skipped here
        candidates: list[tuple[float, dict]] = []
        for node in graph.nodes:
            if node.scope == "deleted":
                continue
            week_secs = week_seconds_from_iso(node.created_at)
            if week_secs is None:
                continue
            sig = TimeWaves.phases_at(week_secs)
            sim = max(0.0, phase_proximity(probe, sig, weights=w))
            candidates.append((sim, {
                "similarity": float(sim),
                "kind": "timewave_node",
                "text": str(node.text)[:200],
                "ts": node.created_at,
                "payload": {
                    "node_id": int(node.id),
                    "node_type": str(node.type),
                },
            }))

        if not candidates:
            return []

        sims = np.array([c[0] for c in candidates], dtype=float)
        effective_min = adaptive_resonance_threshold(
            sims, hard_floor=float(min_similarity),
        )
        results = [item for (sim, item) in candidates if sim >= effective_min]
        results.sort(key=lambda r: r["similarity"], reverse=True)
        return results[:top_k]
    return _fn
