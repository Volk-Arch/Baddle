"""Substrate-balanced graph pruning — relative, не absolute thresholds.

Per Igor 2026-05-27: V1's 100-day half-life + 30-day age + 0.3 confidence
threshold were calibration constants under biology cosplay, not real biology.
Real cycle: substrate strengthens used content (confidence climbs via touch
+ replay); unused stays at baseline. Pruning at REM cycle drops nodes that
weren't touched since the previous REM AND sit below the active distribution's
median confidence — relative, не magic-threshold-driven.

No automatic decay (confidence subtraction). Confidence only goes UP from
use; «fading» is the relative position drop as other nodes climb.

Triggers:
  - Nightly: REM cycle calls `consolidate_all(graph, previous_rem_ts)`
"""

from __future__ import annotations

import datetime as _dt
import logging
from typing import Optional

from memory.graph import ActionGraph

log = logging.getLogger(__name__)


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
"""Nodes that participate в decay/prune — производные мыслительные артефакты
(LLM-generated). User input + goals + tasks + briefings + actions/outcomes/
facts — sacred (PROTECTOR_TYPES), never decay/prune."""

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


# Signal-event log — short retention (UI timeline only), not semantic memory.
# Kept as а small absolute window because signal nodes don't participate в
# the relative-confidence cycle (no use, no replay, just timeline ledger).
# Operational constraint (UI buffer), not paradigm.
SIGNAL_MAX_AGE_DAYS = 7.0


# ── Helpers ───────────────────────────────────────────────────────────────


def _parse_iso(iso_timestamp: str | None) -> Optional[_dt.datetime]:
    """Parse ISO timestamp к timezone-aware datetime. None если не парсится."""
    if not iso_timestamp:
        return None
    try:
        ts = _dt.datetime.fromisoformat(
            str(iso_timestamp).replace("Z", "+00:00"),
        )
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=_dt.timezone.utc)
        return ts
    except Exception:
        return None


def _age_days(iso_timestamp: str | None) -> Optional[float]:
    """Days between iso_timestamp and now (UTC). None если не парсится."""
    ts = _parse_iso(iso_timestamp)
    if ts is None:
        return None
    return (_dt.datetime.now(_dt.timezone.utc) - ts).total_seconds() / 86400.0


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


# ── Relative prune — substrate-balanced cycle ─────────────────────────────


CIRCADIAN_HOURS: float = 24.0
"""REM cycle period (biological circadian). Pruning window — nodes not
touched в last CIRCADIAN_HOURS counted as «didn't survive this cycle».
Hours, not days; substrate's natural rhythm, не magic constant."""


def consolidate_content_graph(
    graph: ActionGraph,
    cycle_hours: float = CIRCADIAN_HOURS,
    decayable_types: frozenset[str] = DECAYABLE_TYPES,
    dry_run: bool = False,
) -> dict:
    """Soft-delete decayable nodes that:
      - NOT touched in last `cycle_hours` (last_accessed older than cutoff)
      - AND below the active distribution's median `replay_touches`
      - AND not protected by edge from PROTECTOR_TYPES

    «Substrate-balanced» — relative thresholds от own distribution (median),
    not magic-calibrated constants. Cycle window IS the biological circadian
    period (24h, matches REM_COOLDOWN_HOURS); each REM, untouched-below-
    median fade out; recently-used ones survive.

    `replay_touches` IS the usage signal — incremented by `wave_replay`
    consolidation when REM matches a snap к the node. Substrate's lived
    data, не arbitrary `+0.02` confidence boost (Igor 2026-05-27).
    `confidence` field is Bayes-only (hypothesis/evidence updates).

    Returns:
        {removed: int, candidates: list[int], total_before: int,
         total_active_after: int, median_touches: float, dry_run: bool}
    """
    total_before = sum(1 for n in graph.nodes if n.scope != "deleted")
    if total_before == 0:
        return {
            "removed": 0, "candidates": [],
            "total_before": 0, "total_active_after": 0,
            "median_touches": 0.0, "dry_run": dry_run,
        }

    cutoff = (
        _dt.datetime.now(_dt.timezone.utc)
        - _dt.timedelta(hours=float(cycle_hours))
    )
    protected = _collect_protected_targets(graph)

    # Active decayable distribution — replay_touches counts that participate
    # в the relative comparison.
    active: list = []
    for node in graph.nodes:
        if node.scope == "deleted":
            continue
        if node.type not in decayable_types:
            continue
        if node.id in protected:
            continue
        active.append(node)

    if not active:
        return {
            "removed": 0, "candidates": [],
            "total_before": total_before, "total_active_after": total_before,
            "median_touches": 0.0, "dry_run": dry_run,
        }

    touches = sorted(int(n.replay_touches) for n in active)
    median = touches[len(touches) // 2]

    candidates: list[int] = []
    for node in active:
        if int(node.replay_touches) >= median:
            continue
        ts = _parse_iso(node.last_accessed or node.created_at)
        if ts is None or ts >= cutoff:
            # Touched within current circadian cycle → survived
            continue
        candidates.append(node.id)

    if dry_run:
        return {
            "removed": 0,
            "candidates": candidates,
            "total_before": total_before,
            "total_active_after": total_before,
            "median_touches": float(median),
            "dry_run": True,
        }

    for nid in candidates:
        graph.delete_node(nid)

    total_active_after = sum(1 for n in graph.nodes if n.scope != "deleted")
    if candidates:
        log.info(
            "[pruning] relative prune dropped %d nodes (median_touches=%.1f; "
            "%d active before → %d after)",
            len(candidates), median, total_before, total_active_after,
        )

    return {
        "removed": len(candidates),
        "candidates": candidates,
        "total_before": total_before,
        "total_active_after": total_active_after,
        "median_touches": float(median),
        "dry_run": False,
    }


# ── Signal-event log prune ────────────────────────────────────────────────


def prune_signal_nodes(
    graph: ActionGraph,
    max_age_days: float = SIGNAL_MAX_AGE_DAYS,
    dry_run: bool = False,
) -> dict:
    """Soft-delete signal-event nodes (type='signal') older than max_age_days.

    Event-log (timeline ledger), не контент: short retention without
    confidence/protection checks. Recent signals stay для timeline; older
    archived. Operational UI constraint, not paradigm primitive.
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
    cycle_hours: float = CIRCADIAN_HOURS,
    dry_run: bool = False,
) -> dict:
    """REM-cycle pruning step. Relative prune + signal-log cleanup."""
    prune = consolidate_content_graph(
        graph, cycle_hours=cycle_hours, dry_run=dry_run,
    )
    signals = prune_signal_nodes(graph, dry_run=dry_run)
    return {"prune": prune, "signals": signals, "dry_run": dry_run}
