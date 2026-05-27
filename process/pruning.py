"""Content-graph pruning + Hebbian confidence decay.

Port of v1/src/memory/consolidation.py (decay_unused_nodes +
consolidate_content_graph). Substitutes V1 _graph dict + _remove_node
с V2 ActionGraph + soft-delete (scope='deleted').

«Забывание — это фича, не баг». Без decay+prune граф растёт linearly,
attention diluted by stale candidates.

Triggers:
  - Manual: prune_graph(graph) endpoint
  - Nightly: process/night_cycle.py wires это в REM cycle
"""

from __future__ import annotations

import datetime as _dt
import logging
from typing import Optional

from memory.graph import ActionGraph

log = logging.getLogger(__name__)


# ── Tunable thresholds (V1 carry-over, tested at ~100-day half-life) ──

DECAY_PER_RUN_BASE = 0.005
"""Structural base decay rate. V1-calibrated к ~100-day half-life
(0.8 start → 0.3 prune threshold). Callers MAY pass a chem-modulated rate:
substrate-aware caller computes `DECAY_PER_RUN_BASE · (1.5 − chem[1])` so
high 5HT (substrate stable, confident в priors) → slower decay (memories
stable); low 5HT (volatile, uncertain) → faster decay (substrate forgets
easier). Same chem-modulation pattern as recall threshold (chunk #17)."""

# Backward-compat alias — existing default-arg callers see the base rate.
DECAY_PER_RUN = DECAY_PER_RUN_BASE

DECAY_MIN_CONFIDENCE = 0.05
"""Floor — confidence не опускается ниже. Forgotten nodes держат chance
re-activation via random encounter, но remain under prune threshold."""

DECAY_GRACE_DAYS = 1.0
"""Grace period: новые ноды не decay'ятся первые сутки после created/
last_accessed. Даёт время natural access pattern до начала decay."""

CONTENT_CONFIDENCE_THRESHOLD = 0.3
"""Below this → prune candidate (if also old + unprotected). Domain
calibration к ~100-day half-life DECAY_PER_RUN; operational lifecycle
threshold, не paradigm primitive."""

CONTENT_AGE_DAYS = 30.0
"""Min age (last_accessed or created) before prune eligible."""

SIGNAL_MAX_AGE_DAYS = 7.0
"""Signal-event ноды (dispatcher event-log: signal:novelty/recall/...) —
НЕ семантическая память, ценны только недавние (timeline). Они не в
DECAYABLE/PROTECTOR, поэтому без отдельной чистки растут безгранично
(диспетчер коммитит каждый принятый сигнал, до ~10/min). Prune старше окна."""

# V2 type taxonomy → decay/prune behavior
DECAYABLE_TYPES = frozenset({
    "thought",
    "hypothesis",
    "baddle_response",
    "wave_response",
    "scout_seed",       # renamed (был "scout_thought" — отстал от scout.py)
    "pump_thought",     # renamed (был "pump_node" — отстал от pump.py)
    "bridge",           # pump bridge-узлы
    "book_text",
    "synthesis",        # thought_tools / cognitive_engine / dialectic
    "elaboration",      # thought_tools
    "thesis",           # thought_tools dialectic
    "antithesis",       # thought_tools dialectic
    "consolidated",     # nightly consolidation
    "raw_idea",         # idea_pool seeds
    "meta_reflection",  # substrate self-reflection (Igor: пусть выцветает)
    "analogy_bridge",   # internal analogical transfer (process/analogy.maybe_bridge)
})
"""Nodes that participate in decay/prune — производные мыслительные артефакты
(LLM-generated). User input + goals + tasks + briefings + actions/outcomes/
facts — sacred (PROTECTOR_TYPES), never decay/prune. Список синхронизирован
с реальными node_type (audit 2026-05-20 — таблица отставала от переименований)."""

PROTECTOR_TYPES = frozenset({
    "goal",
    "task",
    "briefing",
    "action",
    "outcome",
    "user_message",
    "fact",
})
"""Edges FROM these node types protect destination from prune (downstream
nodes are «remembered as relevant» by virtue of strong-typed reference)."""

PROTECTOR_RELATIONS = frozenset({
    "supports",
    "caused_by",
    "evidence_for",
    "subgoal_of",
})
"""Relations that, when from a PROTECTOR_TYPES source, shield target."""


# ── Age helper ────────────────────────────────────────────────────────────


def _age_days(iso_timestamp: str | None) -> Optional[float]:
    """Days between iso_timestamp and now (UTC). None если не парсится."""
    if not iso_timestamp:
        return None
    try:
        ts = _dt.datetime.fromisoformat(
            str(iso_timestamp).replace("Z", "+00:00"),
        )
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=_dt.timezone.utc)
        return (_dt.datetime.now(_dt.timezone.utc) - ts).total_seconds() / 86400.0
    except Exception:
        return None


# ── Hebbian decay ─────────────────────────────────────────────────────────


def decay_unused_nodes(
    graph: ActionGraph,
    decay_per_run: float = DECAY_PER_RUN,
    min_confidence: float = DECAY_MIN_CONFIDENCE,
    grace_days: float = DECAY_GRACE_DAYS,
    decayable_types: frozenset[str] = DECAYABLE_TYPES,
    dry_run: bool = False,
) -> dict:
    """Decay confidence у DECAYABLE_TYPES nodes без recent access.

    Hebbian-правило: touch() boosts confidence (см. ActionGraph.touch).
    Без touch — slow decay. Свежие nodes (age < grace_days) untouched.
    Floor at min_confidence — даже забытые сохраняют chance re-activation.

    Returns:
        {decayed: int, indices: list[int], min_confidence_after: float,
         decay_per_run: float, grace_days: float, dry_run: bool}
    """
    decayed_count = 0
    decayed_indices: list[int] = []
    min_after = 1.0

    for node in graph.nodes:
        if node.scope == "deleted":
            continue
        if node.type not in decayable_types:
            continue
        age = _age_days(node.last_accessed or node.created_at)
        if age is None or age < grace_days:
            continue
        if node.confidence <= min_confidence:
            continue

        new_conf = max(min_confidence, round(node.confidence - decay_per_run, 3))
        if new_conf >= node.confidence:
            continue

        if not dry_run:
            node.confidence = new_conf
        decayed_count += 1
        decayed_indices.append(node.id)
        if new_conf < min_after:
            min_after = new_conf

    if decayed_count and not dry_run:
        log.info(
            "[pruning] decay applied to %d nodes (-%.3f each, min %.3f)",
            decayed_count, decay_per_run, min_after,
        )

    return {
        "decayed": decayed_count,
        "indices": decayed_indices[:50],
        "min_confidence_after": min_after if decayed_count else 0.0,
        "decay_per_run": decay_per_run,
        "grace_days": grace_days,
        "dry_run": dry_run,
    }


# ── Content-graph prune ───────────────────────────────────────────────────


def _collect_protected_targets(graph: ActionGraph) -> set[int]:
    """IDs защищённых от prune nodes — те, к которым ведёт edge от
    PROTECTOR_TYPES source через PROTECTOR_RELATIONS."""
    protected: set[int] = set()
    for relation, pairs in graph.edges.items():
        if relation not in PROTECTOR_RELATIONS:
            continue
        for src_id, dst_id in pairs:
            src = graph.get_node(src_id)
            if src is None or src.scope == "deleted":
                continue
            if src.type in PROTECTOR_TYPES:
                protected.add(dst_id)
    return protected


def consolidate_content_graph(
    graph: ActionGraph,
    confidence_threshold: float = CONTENT_CONFIDENCE_THRESHOLD,
    age_days: float = CONTENT_AGE_DAYS,
    decayable_types: frozenset[str] = DECAYABLE_TYPES,
    dry_run: bool = False,
) -> dict:
    """Soft-delete weak DECAYABLE nodes that:
      - confidence < confidence_threshold
      - last_accessed (or created) older than age_days
      - NOT protected by edge from PROTECTOR_TYPES (см. PROTECTOR_RELATIONS)

    Soft-delete = scope='deleted' (V2 convention), preserves edge integrity.

    Returns:
        {removed: int, candidates: list[int], total_before: int,
         total_active_after: int, dry_run: bool}
    """
    total_before = sum(1 for n in graph.nodes if n.scope != "deleted")
    if total_before == 0:
        return {
            "removed": 0, "candidates": [],
            "total_before": 0, "total_active_after": 0,
            "dry_run": dry_run,
        }

    protected = _collect_protected_targets(graph)

    candidates: list[int] = []
    for node in graph.nodes:
        if node.scope == "deleted":
            continue
        if node.type not in decayable_types:
            continue
        if node.confidence >= confidence_threshold:
            continue
        if node.id in protected:
            continue
        age = _age_days(node.last_accessed or node.created_at)
        if age is None or age < age_days:
            continue
        candidates.append(node.id)

    if dry_run:
        return {
            "removed": 0,
            "candidates": candidates,
            "total_before": total_before,
            "total_active_after": total_before,
            "dry_run": True,
        }

    for nid in candidates:
        graph.delete_node(nid)

    total_active_after = sum(1 for n in graph.nodes if n.scope != "deleted")
    if candidates:
        log.info(
            "[pruning] content pruned %d nodes (%d active before → %d after)",
            len(candidates), total_before, total_active_after,
        )

    return {
        "removed": len(candidates),
        "candidates": candidates,
        "total_before": total_before,
        "total_active_after": total_active_after,
        "dry_run": False,
    }


# ── Signal-event log prune ────────────────────────────────────────────────


def prune_signal_nodes(
    graph: ActionGraph,
    max_age_days: float = SIGNAL_MAX_AGE_DAYS,
    dry_run: bool = False,
) -> dict:
    """Soft-delete signal-event nodes (type='signal') older than max_age_days.

    Event-log, не контент: короткий retention, без confidence/protection
    проверок (они не decayable и не protected, иначе копились бы вечно).
    Recent сигналы остаются для timeline; старше окна — архивируются.
    """
    candidates: list[int] = []
    for node in graph.nodes:
        if node.scope == "deleted" or node.type != "signal":
            continue
        age = _age_days(node.last_accessed or node.created_at)
        if age is None or age < max_age_days:
            continue
        candidates.append(node.id)

    if not dry_run:
        for nid in candidates:
            graph.delete_node(nid)
        if candidates:
            log.info(
                "[pruning] signal-log pruned %d nodes (>%.0fd)",
                len(candidates), max_age_days,
            )

    return {
        "removed": 0 if dry_run else len(candidates),
        "candidates": candidates,
        "dry_run": dry_run,
    }


# ── Combined entry ────────────────────────────────────────────────────────


def consolidate_all(
    graph: ActionGraph,
    decay_per_run: float = DECAY_PER_RUN,
    decay_min_confidence: float = DECAY_MIN_CONFIDENCE,
    decay_grace_days: float = DECAY_GRACE_DAYS,
    confidence_threshold: float = CONTENT_CONFIDENCE_THRESHOLD,
    age_days: float = CONTENT_AGE_DAYS,
    dry_run: bool = False,
) -> dict:
    """Sequential: (1) decay → (2) prune. Order matters — decay drops
    weakly-used nodes под threshold, then prune archives them.

    Returns: {"decay": <decay_result>, "prune": <prune_result>}.
    """
    decay = decay_unused_nodes(
        graph,
        decay_per_run=decay_per_run,
        min_confidence=decay_min_confidence,
        grace_days=decay_grace_days,
        dry_run=dry_run,
    )
    prune = consolidate_content_graph(
        graph,
        confidence_threshold=confidence_threshold,
        age_days=age_days,
        dry_run=dry_run,
    )
    # Signal-event log — отдельная короткая чистка (не decayable/protected).
    signals = prune_signal_nodes(graph, dry_run=dry_run)
    return {"decay": decay, "prune": prune, "signals": signals, "dry_run": dry_run}
