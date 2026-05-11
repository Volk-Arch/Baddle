"""Goals — long-running intents over ActionGraph nodes.

V1 had heavyweight event-sourced goals_store. V2 mirror: goal = graph node
type='goal' с extras для kind/status/deadline/etc. No new class hierarchy —
plain functional API над ActionGraph.

Three kinds:
- oneshot: status open → done/abandoned, completed once
- recurring: status open forever, accumulates instances list
- constraint: status open forever, polarity avoid/prefer, accumulates violations

См. ../../planning/roadmap.md § V1 features port queue P7.
"""

from __future__ import annotations

import datetime as _dt
from typing import Any

from memory.graph import ActionGraph, Node


GOAL_KINDS = ("oneshot", "recurring", "constraint")
GOAL_STATUSES = ("open", "done", "abandoned")


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def _get_goal(graph: ActionGraph, goal_id: int) -> Node | None:
    n = graph.get_node(goal_id)
    if n is None or n.type != "goal":
        return None
    return n


# ── CRUD ─────────────────────────────────────────────────────────────────


def add_goal(
    graph: ActionGraph,
    text: str,
    kind: str = "oneshot",
    priority: float = 0.5,
    deadline: float | None = None,
    category: str | None = None,
    schedule: dict[str, Any] | None = None,
    polarity: str | None = None,
) -> int:
    """Create goal node. Returns node_id.

    Args:
        kind: 'oneshot' | 'recurring' | 'constraint'
        priority: [0, 1]
        deadline: unix timestamp или None
        category: free-form tag
        schedule: only meaningful для kind='recurring' (e.g. {times_per_day: 3})
        polarity: only meaningful для kind='constraint' — 'avoid' | 'prefer'
    """
    if kind not in GOAL_KINDS:
        raise ValueError(f"unknown goal kind: {kind}")
    if kind == "constraint" and polarity not in ("avoid", "prefer"):
        raise ValueError("constraint kind requires polarity 'avoid' or 'prefer'")

    extras: dict[str, Any] = {
        "kind": kind,
        "status": "open",
        "priority": max(0.0, min(1.0, float(priority))),
        "deadline": deadline,
        "category": category,
        "completed_at": None,
        "abandoned_at": None,
        "abandon_reason": None,
    }
    if kind == "recurring":
        extras["schedule"] = dict(schedule or {})
        extras["instances"] = []
    if kind == "constraint":
        extras["polarity"] = polarity
        extras["violations"] = []

    return graph.add_node(text, node_type="goal", topic="goal", extras=extras)


def get_goal(graph: ActionGraph, goal_id: int) -> Node | None:
    return _get_goal(graph, goal_id)


def list_goals(
    graph: ActionGraph,
    status: str | None = None,
    category: str | None = None,
    kind: str | None = None,
    limit: int | None = None,
) -> list[Node]:
    """Filtered list of goal nodes (excludes archived/deleted)."""
    out: list[Node] = []
    for n in graph.nodes:
        if n.type != "goal" or n.scope != "graph":
            continue
        ex = n.extras
        if status is not None and ex.get("status") != status:
            continue
        if category is not None and ex.get("category") != category:
            continue
        if kind is not None and ex.get("kind") != kind:
            continue
        out.append(n)
    if limit is not None:
        out = out[:limit]
    return out


# ── State transitions ───────────────────────────────────────────────────


def complete_goal(graph: ActionGraph, goal_id: int, reason: str = "") -> bool:
    """Mark goal done. Meaningful primarily для oneshot kind."""
    n = _get_goal(graph, goal_id)
    if n is None:
        return False
    if n.extras.get("status") != "open":
        return False
    n.extras["status"] = "done"
    n.extras["completed_at"] = _now_iso()
    if reason:
        n.extras["complete_reason"] = reason
    return True


def abandon_goal(graph: ActionGraph, goal_id: int, reason: str = "") -> bool:
    n = _get_goal(graph, goal_id)
    if n is None:
        return False
    if n.extras.get("status") != "open":
        return False
    n.extras["status"] = "abandoned"
    n.extras["abandoned_at"] = _now_iso()
    n.extras["abandon_reason"] = reason
    return True


def update_goal(graph: ActionGraph, goal_id: int, **fields: Any) -> bool:
    """Update mutable fields. Allowed: text, priority, deadline, category, schedule."""
    n = _get_goal(graph, goal_id)
    if n is None:
        return False
    if "text" in fields:
        n.text = str(fields["text"])
    for key in ("priority", "deadline", "category", "schedule"):
        if key in fields:
            n.extras[key] = fields[key]
    if "priority" in fields:
        n.extras["priority"] = max(0.0, min(1.0, float(n.extras["priority"])))
    return True


# ── Recurring / constraint accumulators ─────────────────────────────────


def record_instance(graph: ActionGraph, goal_id: int, note: str = "") -> bool:
    """Append instance к recurring goal. False if not found или wrong kind."""
    n = _get_goal(graph, goal_id)
    if n is None or n.extras.get("kind") != "recurring":
        return False
    n.extras.setdefault("instances", []).append({"ts": _now_iso(), "note": note})
    return True


def record_violation(graph: ActionGraph, goal_id: int, note: str = "") -> bool:
    """Append violation к constraint goal."""
    n = _get_goal(graph, goal_id)
    if n is None or n.extras.get("kind") != "constraint":
        return False
    n.extras.setdefault("violations", []).append({"ts": _now_iso(), "note": note})
    return True


# ── Stats ────────────────────────────────────────────────────────────────


def goal_stats(graph: ActionGraph) -> dict[str, Any]:
    """Aggregate counts by status / kind / category + completion_rate."""
    goals = [n for n in graph.nodes if n.type == "goal" and n.scope == "graph"]
    by_status: dict[str, int] = {}
    by_kind: dict[str, int] = {}
    by_category: dict[str, int] = {}
    for g in goals:
        s = g.extras.get("status", "unknown")
        k = g.extras.get("kind", "unknown")
        c = g.extras.get("category") or "(none)"
        by_status[s] = by_status.get(s, 0) + 1
        by_kind[k] = by_kind.get(k, 0) + 1
        by_category[c] = by_category.get(c, 0) + 1
    total = len(goals)
    completion_rate = by_status.get("done", 0) / total if total else 0.0
    return {
        "total": total,
        "by_status": by_status,
        "by_kind": by_kind,
        "by_category": by_category,
        "completion_rate": round(completion_rate, 3),
    }
