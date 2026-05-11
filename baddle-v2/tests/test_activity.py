"""Activity sessions tests (TaskTracker primitive)."""

import time

from memory.graph import ActionGraph
from process.activity import (
    advance_to_next,
    current_session,
    end_session,
    get_sessions_for_task,
    pick_next_task,
    start_session,
)
from process.tasks import add_task, complete_task, schedule_task


# ── start_session ───────────────────────────────────────────────────────


def test_start_session_creates_activity_node():
    g = ActionGraph()
    tid = add_task(g, "x")
    aid = start_session(g, tid)
    assert aid is not None
    a = g.get_node(aid)
    assert a.type == "activity"
    assert a.topic == "activity"
    assert a.extras["task_id"] == tid
    assert a.extras["started_at"] is not None
    assert a.extras["ended_at"] is None


def test_start_session_links_activity_to_task():
    g = ActionGraph()
    tid = add_task(g, "x")
    aid = start_session(g, tid)
    edges = g.get_edges("session_of")
    assert (aid, tid) in edges


def test_start_session_flips_task_to_in_progress():
    g = ActionGraph()
    tid = add_task(g, "x")
    start_session(g, tid)
    assert g.get_node(tid).extras["status"] == "in_progress"
    assert g.get_node(tid).extras["touched_today"] is True


def test_start_session_idempotent_for_same_task():
    g = ActionGraph()
    tid = add_task(g, "x")
    aid1 = start_session(g, tid)
    aid2 = start_session(g, tid)
    assert aid1 == aid2  # idempotent — same session returned


def test_start_session_ends_previous_session():
    g = ActionGraph()
    t1 = add_task(g, "first")
    t2 = add_task(g, "second")
    a1 = start_session(g, t1)
    a2 = start_session(g, t2)
    assert a2 != a1
    n1 = g.get_node(a1)
    assert n1.extras["ended_at"] is not None
    assert n1.extras["end_reason"] == "interrupted"
    assert current_session(g).id == a2


def test_start_session_returns_none_for_terminal_task():
    g = ActionGraph()
    tid = add_task(g, "x")
    complete_task(g, tid)
    assert start_session(g, tid) is None


def test_start_session_returns_none_for_unknown_task():
    g = ActionGraph()
    assert start_session(g, 99) is None


def test_start_session_returns_none_for_non_task_node():
    g = ActionGraph()
    nid = g.add_node("not a task", node_type="thought")
    assert start_session(g, nid) is None


# ── end_session ─────────────────────────────────────────────────────────


def test_end_session_sets_ended_and_reason():
    g = ActionGraph()
    tid = add_task(g, "x")
    aid = start_session(g, tid)
    assert end_session(g, aid, reason="paused") is True
    a = g.get_node(aid)
    assert a.extras["ended_at"] is not None
    assert a.extras["end_reason"] == "paused"


def test_end_session_reverts_task_to_scheduled_if_in_progress():
    g = ActionGraph()
    tid = add_task(g, "x")
    aid = start_session(g, tid)
    end_session(g, aid)
    assert g.get_node(tid).extras["status"] == "scheduled"


def test_end_session_does_not_revert_already_terminal_task():
    """Если task completed → end_session не возвращает status назад."""
    g = ActionGraph()
    tid = add_task(g, "x")
    aid = start_session(g, tid)
    # Manually mark task done before ending session
    g.get_node(tid).extras["status"] = "done"
    end_session(g, aid)
    assert g.get_node(tid).extras["status"] == "done"


def test_end_session_idempotent_no_double_end():
    g = ActionGraph()
    tid = add_task(g, "x")
    aid = start_session(g, tid)
    end_session(g, aid)
    assert end_session(g, aid) is False


def test_end_session_unknown_returns_false():
    g = ActionGraph()
    assert end_session(g, 99) is False


# ── current_session ─────────────────────────────────────────────────────


def test_current_session_returns_active():
    g = ActionGraph()
    tid = add_task(g, "x")
    aid = start_session(g, tid)
    cur = current_session(g)
    assert cur is not None
    assert cur.id == aid


def test_current_session_none_after_end():
    g = ActionGraph()
    tid = add_task(g, "x")
    aid = start_session(g, tid)
    end_session(g, aid)
    assert current_session(g) is None


def test_current_session_picks_most_recent():
    g = ActionGraph()
    t1 = add_task(g, "first")
    t2 = add_task(g, "second")
    start_session(g, t1)
    time.sleep(0.001)
    a2 = start_session(g, t2)
    cur = current_session(g)
    assert cur.id == a2


# ── pick_next_task ──────────────────────────────────────────────────────


def test_pick_next_task_prefers_earlier_deadline():
    g = ActionGraph()
    far = add_task(g, "far", deadline=1000.0)
    schedule_task(g, far)
    near = add_task(g, "near", deadline=100.0)
    schedule_task(g, near)
    nxt = pick_next_task(g)
    assert nxt.id == near


def test_pick_next_task_puts_no_deadline_last():
    g = ActionGraph()
    none = add_task(g, "no deadline")
    schedule_task(g, none)
    deadlined = add_task(g, "with deadline", deadline=500.0)
    schedule_task(g, deadlined)
    nxt = pick_next_task(g)
    assert nxt.id == deadlined


def test_pick_next_task_excludes_terminal_and_in_progress():
    g = ActionGraph()
    done = add_task(g, "done one")
    complete_task(g, done)
    backlog = add_task(g, "available")
    nxt = pick_next_task(g)
    assert nxt.id == backlog


def test_pick_next_task_respects_exclude_ids():
    g = ActionGraph()
    a = add_task(g, "a")
    schedule_task(g, a)
    b = add_task(g, "b")
    schedule_task(g, b)
    nxt = pick_next_task(g, exclude_ids=[a])
    assert nxt.id == b


def test_pick_next_task_empty_returns_none():
    g = ActionGraph()
    assert pick_next_task(g) is None


def test_pick_next_task_includes_backlog_and_scheduled():
    g = ActionGraph()
    backlog = add_task(g, "backlog item")  # status=backlog
    scheduled = add_task(g, "scheduled item")
    schedule_task(g, scheduled)
    # Both eligible, sorted by created_at → backlog first (it was created first)
    nxt = pick_next_task(g)
    assert nxt.id == backlog


# ── advance_to_next ─────────────────────────────────────────────────────


def test_advance_to_next_ends_current_and_starts_next():
    g = ActionGraph()
    t1 = add_task(g, "first")
    t2 = add_task(g, "second")
    schedule_task(g, t2)
    a1 = start_session(g, t1)
    a2 = advance_to_next(g, a1)
    assert a2 is not None
    assert g.get_node(a1).extras["end_reason"] == "next"
    assert g.get_node(a2).extras["task_id"] == t2


def test_advance_to_next_excludes_current_task_from_next():
    """Чтобы Next не loop'ил на той же задаче."""
    g = ActionGraph()
    only = add_task(g, "only one")
    a1 = start_session(g, only)
    a2 = advance_to_next(g, a1)
    assert a2 is None  # no other task to pick


def test_advance_to_next_with_no_other_tasks():
    g = ActionGraph()
    t = add_task(g, "x")
    a = start_session(g, t)
    result = advance_to_next(g, a)
    assert result is None
    # Current session should still be ended
    assert g.get_node(a).extras["ended_at"] is not None


def test_advance_to_next_unknown_returns_none():
    g = ActionGraph()
    assert advance_to_next(g, 99) is None


# ── get_sessions_for_task ───────────────────────────────────────────────


def test_get_sessions_for_task_returns_all_linked():
    g = ActionGraph()
    tid = add_task(g, "x")
    a1 = start_session(g, tid)
    end_session(g, a1)
    a2 = start_session(g, tid)
    sessions = get_sessions_for_task(g, tid)
    ids = [n.id for n in sessions]
    assert ids == [a1, a2]  # sorted by started_at


def test_get_sessions_for_task_empty():
    g = ActionGraph()
    tid = add_task(g, "x")
    assert get_sessions_for_task(g, tid) == []
