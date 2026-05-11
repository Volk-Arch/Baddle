"""Activity sessions — running task sessions (TaskTracker primitive).

Session = running instance of working on a task. Lifecycle:
- start_session(task_id) creates activity node + edge, sets task в in_progress,
  ends any current session first (idempotent если same task)
- end_session(activity_id, reason) marks ended_at + end_reason; reverts task
  status к scheduled если still in_progress
- pick_next_task picks next pending task (deadline ascending, None last)
- advance_to_next ends current с reason='next' + starts new session
  (excludes current task)

Edge convention: graph.add_edge(activity_id, task_id, "session_of") —
activity points к its task.

См. ../../planning/roadmap.md § V1 features port queue P7 (TaskTracker).
"""

from __future__ import annotations

import datetime as _dt

from memory.graph import ActionGraph, Node


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def _get_activity(graph: ActionGraph, activity_id: int) -> Node | None:
    n = graph.get_node(activity_id)
    if n is None or n.type != "activity":
        return None
    return n


# ── Current session detection ───────────────────────────────────────────


def current_session(graph: ActionGraph) -> Node | None:
    """Most recently started activity без ended_at. None if no active session."""
    active = [
        n for n in graph.nodes
        if n.type == "activity" and n.scope == "graph"
        and n.extras.get("ended_at") is None
    ]
    if not active:
        return None
    return max(active, key=lambda n: n.extras.get("started_at", ""))


# ── Session lifecycle ───────────────────────────────────────────────────


def start_session(graph: ActionGraph, task_id: int) -> int | None:
    """Create activity node linked к task, set task status = in_progress.

    Behavior:
    - Returns existing session id if task already в active session (idempotent)
    - Otherwise ends any other current session с reason='interrupted'
    - Sets task.status = 'in_progress' + touched_today = True
    - Creates activity node + edge

    Returns activity_id или None if task invalid/terminal.
    """
    task = graph.get_node(task_id)
    if task is None or task.type != "task" or task.scope != "graph":
        return None
    if task.extras.get("status") in ("done", "abandoned"):
        return None

    cur = current_session(graph)
    if cur is not None:
        if cur.extras.get("task_id") == task_id:
            return cur.id  # idempotent — same task already running
        end_session(graph, cur.id, reason="interrupted")

    task.extras["status"] = "in_progress"
    task.extras["touched_today"] = True

    activity_id = graph.add_node(
        task.text,
        node_type="activity",
        topic="activity",
        extras={
            "task_id": task_id,
            "started_at": _now_iso(),
            "ended_at": None,
            "end_reason": None,
        },
    )
    graph.add_edge(activity_id, task_id, "session_of")
    return activity_id


def end_session(
    graph: ActionGraph, activity_id: int, reason: str = "paused",
) -> bool:
    """Set ended_at + end_reason. Reverts task к 'scheduled' если still in_progress.

    Does NOT mark task as done/abandoned — that's caller's responsibility
    (tasks.complete_task / tasks.abandon_task handle их terminal transitions
    + auto-end this session).

    Returns False if activity not found или already ended.
    """
    a = _get_activity(graph, activity_id)
    if a is None:
        return False
    if a.extras.get("ended_at") is not None:
        return False
    a.extras["ended_at"] = _now_iso()
    a.extras["end_reason"] = reason

    task_id = a.extras.get("task_id")
    if task_id is not None:
        task = graph.get_node(int(task_id))
        if task is not None and task.extras.get("status") == "in_progress":
            task.extras["status"] = "scheduled"
    return True


def get_sessions_for_task(graph: ActionGraph, task_id: int) -> list[Node]:
    """All activities linked к этому task (by edge), sorted by started_at."""
    activity_ids = [
        p for (p, c) in graph.get_edges("session_of") if c == task_id
    ]
    out: list[Node] = []
    for aid in activity_ids:
        a = graph.get_node(aid)
        if a is not None and a.scope == "graph":
            out.append(a)
    out.sort(key=lambda n: n.extras.get("started_at", ""))
    return out


# ── Next-task selection ─────────────────────────────────────────────────


def pick_next_task(
    graph: ActionGraph,
    exclude_ids: list[int] | None = None,
) -> Node | None:
    """Pick next task to start. Strategy: status ∈ {scheduled, backlog},
    sorted by (has-deadline?, deadline, created_at) ascending — soonest first,
    no-deadline tasks last.
    """
    exclude = set(exclude_ids or [])
    candidates: list[Node] = []
    for n in graph.nodes:
        if n.type != "task" or n.scope != "graph":
            continue
        if n.id in exclude:
            continue
        if n.extras.get("status") not in ("scheduled", "backlog"):
            continue
        candidates.append(n)

    if not candidates:
        return None

    def _sort_key(n: Node):
        dl = n.extras.get("deadline")
        return (dl is None, dl if dl is not None else 0.0, n.created_at)

    candidates.sort(key=_sort_key)
    return candidates[0]


def advance_to_next(
    graph: ActionGraph,
    current_activity_id: int,
    end_reason: str = "next",
) -> int | None:
    """End current session, pick next task, start new session.

    Excludes current task from next-pick (so "next" doesn't loop on itself).
    Returns new activity_id или None if no next task available.
    """
    a = _get_activity(graph, current_activity_id)
    if a is None:
        return None
    current_task_id = a.extras.get("task_id")

    end_session(graph, current_activity_id, reason=end_reason)

    exclude = [int(current_task_id)] if current_task_id is not None else None
    next_t = pick_next_task(graph, exclude_ids=exclude)
    if next_t is None:
        return None
    return start_session(graph, next_t.id)
