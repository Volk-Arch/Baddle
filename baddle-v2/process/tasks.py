"""Tasks — actionable units linked to goals.

V1 had heavyweight task store с Power inputs (V/U/interest/contours) +
estimation accuracy substrate hooks + capacity-aware briefing selection.
V2 chunk 1: minimal task lifecycle (add/schedule/complete/defer/abandon/touch)
+ parent goal edges (relation='parent_goal'). Power inputs deferred to
later chunk.

Edge convention: graph.add_edge(task_id, goal_id, "parent_goal") — task
points к its parent goals.

См. ../../planning/roadmap.md § V1 features port queue P7.
"""

from __future__ import annotations

import datetime as _dt
from typing import Any

from memory.graph import ActionGraph, Node


TASK_STATUSES = (
    "backlog", "scheduled", "in_progress", "done", "deferred", "abandoned",
)
TERMINAL_STATUSES = ("done", "abandoned")


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def _now_ts() -> float:
    return _dt.datetime.now(_dt.timezone.utc).timestamp()


def _get_task(graph: ActionGraph, task_id: int) -> Node | None:
    n = graph.get_node(task_id)
    if n is None or n.type != "task":
        return None
    return n


# ── CRUD ─────────────────────────────────────────────────────────────────


def add_task(
    graph: ActionGraph,
    text: str,
    category: str | None = None,
    deadline: float | None = None,
    parent_goal_ids: list[int] | None = None,
) -> int:
    """Create task node. Optionally link к parent goals via 'parent_goal' edges.

    Returns task node_id. Invalid goal_ids в parent_goal_ids silently skipped.
    """
    extras: dict[str, Any] = {
        "status": "backlog",
        "category": category,
        "deadline": deadline,
        "scheduled_for": None,
        "completed_at": None,
        "deferred_to": None,
        "abandoned_at": None,
        "abandon_reason": None,
        "touched_today": False,
    }
    task_id = graph.add_node(text, node_type="task", topic="task", extras=extras)
    if parent_goal_ids:
        for gid in parent_goal_ids:
            graph.add_edge(task_id, gid, "parent_goal")
    return task_id


def get_task(graph: ActionGraph, task_id: int) -> Node | None:
    return _get_task(graph, task_id)


def list_tasks(
    graph: ActionGraph,
    status: str | None = None,
    category: str | None = None,
    deadline_before: float | None = None,
    limit: int | None = None,
) -> list[Node]:
    """Filtered task list. Excludes deleted/archived."""
    out: list[Node] = []
    for n in graph.nodes:
        if n.type != "task" or n.scope != "graph":
            continue
        ex = n.extras
        if status is not None and ex.get("status") != status:
            continue
        if category is not None and ex.get("category") != category:
            continue
        if deadline_before is not None:
            dl = ex.get("deadline")
            if dl is None or dl > deadline_before:
                continue
        out.append(n)
    if limit is not None:
        out = out[:limit]
    return out


# ── State transitions ───────────────────────────────────────────────────


def schedule_task(
    graph: ActionGraph, task_id: int, scheduled_for: float | None = None,
) -> bool:
    """Mark task scheduled. scheduled_for default = now."""
    n = _get_task(graph, task_id)
    if n is None:
        return False
    if n.extras.get("status") in TERMINAL_STATUSES:
        return False
    n.extras["status"] = "scheduled"
    n.extras["scheduled_for"] = (
        scheduled_for if scheduled_for is not None else _now_ts()
    )
    return True


def complete_task(graph: ActionGraph, task_id: int) -> bool:
    """Mark task done. Auto-ends any active session for this task."""
    n = _get_task(graph, task_id)
    if n is None:
        return False
    if n.extras.get("status") in TERMINAL_STATUSES:
        return False

    # Local import avoids circular dependency на module load
    from . import activity as _act
    sess = _act.current_session(graph)
    if sess is not None and sess.extras.get("task_id") == task_id:
        _act.end_session(graph, sess.id, reason="complete")

    n.extras["status"] = "done"
    n.extras["completed_at"] = _now_iso()
    return True


def defer_task(
    graph: ActionGraph, task_id: int, new_deadline: float | None = None,
) -> bool:
    """Mark task deferred. Optionally update deadline."""
    n = _get_task(graph, task_id)
    if n is None:
        return False
    if n.extras.get("status") in TERMINAL_STATUSES:
        return False

    from . import activity as _act
    sess = _act.current_session(graph)
    if sess is not None and sess.extras.get("task_id") == task_id:
        _act.end_session(graph, sess.id, reason="defer")

    n.extras["status"] = "deferred"
    n.extras["deferred_to"] = new_deadline
    if new_deadline is not None:
        n.extras["deadline"] = new_deadline
    return True


def abandon_task(graph: ActionGraph, task_id: int, reason: str = "") -> bool:
    n = _get_task(graph, task_id)
    if n is None:
        return False
    if n.extras.get("status") in TERMINAL_STATUSES:
        return False

    from . import activity as _act
    sess = _act.current_session(graph)
    if sess is not None and sess.extras.get("task_id") == task_id:
        _act.end_session(graph, sess.id, reason="abandon")

    n.extras["status"] = "abandoned"
    n.extras["abandoned_at"] = _now_iso()
    n.extras["abandon_reason"] = reason
    return True


# ── Touched-today flag (для evening retro) ──────────────────────────────


def touch_task(graph: ActionGraph, task_id: int) -> bool:
    n = _get_task(graph, task_id)
    if n is None:
        return False
    n.extras["touched_today"] = True
    return True


def reset_touched_flags(graph: ActionGraph) -> int:
    """Clear touched_today flags на всех tasks. Returns count cleared."""
    count = 0
    for n in graph.nodes:
        if (
            n.type == "task" and n.scope == "graph"
            and n.extras.get("touched_today")
        ):
            n.extras["touched_today"] = False
            count += 1
    return count


def get_touched_today(graph: ActionGraph) -> list[Node]:
    return [
        n for n in graph.nodes
        if n.type == "task" and n.scope == "graph"
        and n.extras.get("touched_today")
    ]


# ── Goal linking ────────────────────────────────────────────────────────


def get_parent_goal_ids(graph: ActionGraph, task_id: int) -> list[int]:
    """Goal ids parent к этому task."""
    return [c for (p, c) in graph.get_edges("parent_goal") if p == task_id]


def get_tasks_for_goal(graph: ActionGraph, goal_id: int) -> list[Node]:
    """Tasks linked к этому goal."""
    task_ids = [p for (p, c) in graph.get_edges("parent_goal") if c == goal_id]
    out: list[Node] = []
    for tid in task_ids:
        n = graph.get_node(tid)
        if n is not None and n.scope == "graph":
            out.append(n)
    return out


def set_parent_goals(
    graph: ActionGraph, task_id: int, goal_ids: list[int],
) -> bool:
    """Replace parent goal links для task. Skips invalid goal_ids."""
    n = _get_task(graph, task_id)
    if n is None:
        return False
    existing = graph.edges.get("parent_goal", [])
    graph.edges["parent_goal"] = [
        (p, c) for (p, c) in existing if p != task_id
    ]
    for gid in goal_ids:
        target = graph.get_node(gid)
        if target is not None and target.type == "goal":
            graph.add_edge(task_id, gid, "parent_goal")
    return True
