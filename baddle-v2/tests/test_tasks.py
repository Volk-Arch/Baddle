"""Tasks primitive tests."""

from memory.graph import ActionGraph
from process.goals import add_goal
from process.tasks import (
    abandon_task,
    add_task,
    complete_task,
    defer_task,
    get_parent_goal_ids,
    get_task,
    get_tasks_for_goal,
    get_touched_today,
    list_tasks,
    reset_touched_flags,
    schedule_task,
    set_parent_goals,
    touch_task,
)


# ── add_task ────────────────────────────────────────────────────────────


def test_add_task_defaults():
    g = ActionGraph()
    tid = add_task(g, "write report")
    n = g.get_node(tid)
    assert n.type == "task"
    assert n.topic == "task"
    assert n.text == "write report"
    assert n.extras["status"] == "backlog"
    assert n.extras["category"] is None
    assert n.extras["deadline"] is None
    assert n.extras["touched_today"] is False


def test_add_task_with_parent_goals_creates_edges():
    g = ActionGraph()
    g1 = add_goal(g, "ship product")
    g2 = add_goal(g, "improve docs")
    tid = add_task(g, "draft outline", parent_goal_ids=[g1, g2])
    assert sorted(get_parent_goal_ids(g, tid)) == sorted([g1, g2])


def test_add_task_with_invalid_parent_goal_creates_invalid_edge():
    """add_edge validates existence — invalid goals silently dropped."""
    g = ActionGraph()
    valid = add_goal(g, "real")
    tid = add_task(g, "x", parent_goal_ids=[valid, 999])
    assert get_parent_goal_ids(g, tid) == [valid]


# ── state transitions ──────────────────────────────────────────────────


def test_schedule_task_sets_status_and_default_time():
    g = ActionGraph()
    tid = add_task(g, "x")
    assert schedule_task(g, tid) is True
    n = g.get_node(tid)
    assert n.extras["status"] == "scheduled"
    assert n.extras["scheduled_for"] is not None


def test_schedule_task_with_explicit_time():
    g = ActionGraph()
    tid = add_task(g, "x")
    schedule_task(g, tid, scheduled_for=1234567890.0)
    assert g.get_node(tid).extras["scheduled_for"] == 1234567890.0


def test_complete_task_sets_done():
    g = ActionGraph()
    tid = add_task(g, "x")
    assert complete_task(g, tid) is True
    n = g.get_node(tid)
    assert n.extras["status"] == "done"
    assert n.extras["completed_at"] is not None


def test_complete_terminal_returns_false():
    g = ActionGraph()
    tid = add_task(g, "x")
    complete_task(g, tid)
    assert complete_task(g, tid) is False


def test_defer_task_sets_status_and_optional_deadline():
    g = ActionGraph()
    tid = add_task(g, "x", deadline=100.0)
    assert defer_task(g, tid, new_deadline=500.0) is True
    n = g.get_node(tid)
    assert n.extras["status"] == "deferred"
    assert n.extras["deferred_to"] == 500.0
    assert n.extras["deadline"] == 500.0


def test_defer_task_without_new_deadline_keeps_old():
    g = ActionGraph()
    tid = add_task(g, "x", deadline=100.0)
    defer_task(g, tid)
    n = g.get_node(tid)
    assert n.extras["status"] == "deferred"
    assert n.extras["deadline"] == 100.0


def test_abandon_task_sets_abandoned():
    g = ActionGraph()
    tid = add_task(g, "x")
    assert abandon_task(g, tid, reason="not relevant") is True
    n = g.get_node(tid)
    assert n.extras["status"] == "abandoned"
    assert n.extras["abandon_reason"] == "not relevant"


def test_complete_unknown_returns_false():
    g = ActionGraph()
    assert complete_task(g, 99) is False


def test_complete_non_task_returns_false():
    g = ActionGraph()
    gid = add_goal(g, "goal")
    assert complete_task(g, gid) is False


# ── auto-ending active session ──────────────────────────────────────────


def test_complete_task_ends_active_session():
    from process.activity import current_session, start_session
    g = ActionGraph()
    tid = add_task(g, "x")
    schedule_task(g, tid)
    sess_id = start_session(g, tid)
    complete_task(g, tid)
    sess = g.get_node(sess_id)
    assert sess.extras["ended_at"] is not None
    assert sess.extras["end_reason"] == "complete"
    assert current_session(g) is None


def test_abandon_task_ends_active_session():
    from process.activity import start_session
    g = ActionGraph()
    tid = add_task(g, "x")
    schedule_task(g, tid)
    sess_id = start_session(g, tid)
    abandon_task(g, tid)
    sess = g.get_node(sess_id)
    assert sess.extras["end_reason"] == "abandon"


# ── touched flags ───────────────────────────────────────────────────────


def test_touch_task_sets_flag():
    g = ActionGraph()
    tid = add_task(g, "x")
    assert touch_task(g, tid) is True
    assert g.get_node(tid).extras["touched_today"] is True


def test_reset_touched_flags_clears_all():
    g = ActionGraph()
    a = add_task(g, "a")
    b = add_task(g, "b")
    touch_task(g, a)
    touch_task(g, b)
    count = reset_touched_flags(g)
    assert count == 2
    assert g.get_node(a).extras["touched_today"] is False


def test_get_touched_today_filters():
    g = ActionGraph()
    a = add_task(g, "a")
    b = add_task(g, "b")
    touch_task(g, a)
    touched = get_touched_today(g)
    assert [n.id for n in touched] == [a]


# ── list / get ──────────────────────────────────────────────────────────


def test_list_tasks_filters_by_status():
    g = ActionGraph()
    a = add_task(g, "a")
    b = add_task(g, "b")
    complete_task(g, a)
    open_only = list_tasks(g, status="backlog")
    done_only = list_tasks(g, status="done")
    assert [n.id for n in open_only] == [b]
    assert [n.id for n in done_only] == [a]


def test_list_tasks_filters_by_deadline_before():
    g = ActionGraph()
    add_task(g, "near", deadline=100.0)
    add_task(g, "far", deadline=1000.0)
    add_task(g, "none")  # no deadline
    soon = list_tasks(g, deadline_before=500.0)
    assert len(soon) == 1
    assert soon[0].text == "near"


def test_get_task_returns_node():
    g = ActionGraph()
    tid = add_task(g, "x")
    assert get_task(g, tid).text == "x"
    assert get_task(g, 99) is None


# ── goal linking ────────────────────────────────────────────────────────


def test_get_tasks_for_goal_returns_linked():
    g = ActionGraph()
    g1 = add_goal(g, "ship")
    g2 = add_goal(g, "docs")
    t1 = add_task(g, "draft", parent_goal_ids=[g1])
    t2 = add_task(g, "review", parent_goal_ids=[g1, g2])
    add_task(g, "unrelated")
    ship_tasks = get_tasks_for_goal(g, g1)
    assert sorted(n.id for n in ship_tasks) == sorted([t1, t2])


def test_set_parent_goals_replaces_links():
    g = ActionGraph()
    g1 = add_goal(g, "g1")
    g2 = add_goal(g, "g2")
    g3 = add_goal(g, "g3")
    tid = add_task(g, "t", parent_goal_ids=[g1, g2])
    assert set_parent_goals(g, tid, [g3]) is True
    assert get_parent_goal_ids(g, tid) == [g3]


def test_set_parent_goals_skips_invalid_ids():
    g = ActionGraph()
    g1 = add_goal(g, "g1")
    tid = add_task(g, "t")
    set_parent_goals(g, tid, [g1, 999])
    assert get_parent_goal_ids(g, tid) == [g1]


def test_set_parent_goals_skips_non_goal_targets():
    """Target node должен быть type='goal' to count as link target."""
    g = ActionGraph()
    g1 = add_goal(g, "g1")
    not_goal = g.add_node("thought", node_type="thought")
    tid = add_task(g, "t")
    set_parent_goals(g, tid, [g1, not_goal])
    assert get_parent_goal_ids(g, tid) == [g1]
