"""Tasks primitive — paradigm sanity tests.

Per `feedback_minimal_test_surface.md` — math safety + integration smoke
+ state-machine sanity. CRUD / multi-goal linking / activity accumulator
/ touched_today cron / origin scaffold / find_active_task_fuzzy.

Substrate hooks (Chunk 5) + selection algorithm (Chunk 2) tested
separately when those land.
"""

from __future__ import annotations

import time

import pytest

from memory.graph import ActionGraph
from process.tasks import (
    LIVE_STATUSES,
    ORIGIN_SUBSTRATE,
    ORIGIN_USER,
    STATUS_ABANDONED,
    STATUS_BACKLOG,
    STATUS_DEFERRED,
    STATUS_DONE,
    STATUS_IN_PROGRESS,
    STATUS_SCHEDULED,
    abandon_task,
    add_task,
    complete_task,
    defer_task,
    find_active_task_fuzzy,
    get_task,
    list_tasks,
    reset_touched_flags,
    schedule_task,
    set_task_goals,
    start_task,
    stop_task,
    task_stats,
    touch_task,
    update_task_estimates,
)


@pytest.fixture()
def graph() -> ActionGraph:
    return ActionGraph()


# ── Create / read ────────────────────────────────────────────────────────


def test_add_task_minimal_creates_backlog_node(graph):
    tid = add_task(graph, "read a book")
    n = get_task(graph, tid)
    assert n is not None
    assert n.type == "task"
    assert n.extras["status"] == STATUS_BACKLOG
    assert n.extras["origin"] == ORIGIN_USER
    assert n.extras["parent_goal_ids"] == []
    assert n.extras["accumulated_seconds"] == 0.0
    # Power inputs не seed без explicit values — None preserves «not yet
    # estimated» state.
    assert "V" not in n.extras


def test_add_task_partial_power_seeds_defaults(graph):
    """Passing one Power input fills the rest от defaults — enables
    estimate_task_cost without forcing UI к provide all four."""
    tid = add_task(graph, "code review", v=0.7)
    n = get_task(graph, tid)
    assert n.extras["V"] == 0.7
    assert "U" in n.extras
    assert "interest" in n.extras
    assert "contours" in n.extras


def test_add_task_rejects_empty_text(graph):
    with pytest.raises(ValueError):
        add_task(graph, "")
    with pytest.raises(ValueError):
        add_task(graph, "   ")


def test_add_task_rejects_invalid_origin(graph):
    with pytest.raises(ValueError):
        add_task(graph, "x", origin="alien")


# ── State machine ────────────────────────────────────────────────────────


def test_lifecycle_happy_path(graph):
    tid = add_task(graph, "write tests")
    assert schedule_task(graph, tid)
    assert get_task(graph, tid).extras["status"] == STATUS_SCHEDULED
    assert start_task(graph, tid, now_ts=100.0)
    assert get_task(graph, tid).extras["status"] == STATUS_IN_PROGRESS
    assert complete_task(graph, tid, now_ts=160.0)
    n = get_task(graph, tid)
    assert n.extras["status"] == STATUS_DONE
    # Accumulated final segment (60s).
    assert n.extras["accumulated_seconds"] == pytest.approx(60.0)
    # done_ts ISO string set.
    assert isinstance(n.extras["done_ts"], str)
    # realized_cost captured (mirrors goal completion).
    assert "realized_cost" in n.extras


def test_complete_idempotent_when_terminal(graph):
    tid = add_task(graph, "x")
    complete_task(graph, tid)
    assert complete_task(graph, tid) is False
    assert abandon_task(graph, tid) is False


def test_stop_returns_к_backlog_no_flag(graph):
    tid = add_task(graph, "x")
    start_task(graph, tid, now_ts=10.0)
    assert stop_task(graph, tid, now_ts=70.0)
    n = get_task(graph, tid)
    assert n.extras["status"] == STATUS_BACKLOG
    assert n.extras["touched_today"] is False
    assert n.extras["accumulated_seconds"] == pytest.approx(60.0)


def test_touch_sets_flag_and_returns_к_backlog(graph):
    tid = add_task(graph, "x")
    start_task(graph, tid, now_ts=10.0)
    assert touch_task(graph, tid, now_ts=40.0)
    n = get_task(graph, tid)
    assert n.extras["status"] == STATUS_BACKLOG
    assert n.extras["touched_today"] is True
    assert n.extras["accumulated_seconds"] == pytest.approx(30.0)


def test_segments_accumulate_across_starts(graph):
    """Multiple start/stop cycles накапливают total time."""
    tid = add_task(graph, "long work")
    start_task(graph, tid, now_ts=0.0)
    stop_task(graph, tid, now_ts=30.0)   # +30s
    start_task(graph, tid, now_ts=100.0)
    touch_task(graph, tid, now_ts=145.0)  # +45s
    assert get_task(graph, tid).extras["accumulated_seconds"] == pytest.approx(75.0)


def test_defer_preserves_deadline_or_overrides(graph):
    tid = add_task(graph, "x", deadline_ts=1000.0)
    start_task(graph, tid, now_ts=10.0)
    defer_task(graph, tid, new_deadline_ts=2000.0, now_ts=40.0)
    n = get_task(graph, tid)
    assert n.extras["status"] == STATUS_DEFERRED
    assert n.extras["deadline_ts"] == 2000.0
    assert n.extras["accumulated_seconds"] == pytest.approx(30.0)


def test_abandon_records_reason(graph):
    tid = add_task(graph, "x")
    abandon_task(graph, tid, reason="not relevant")
    n = get_task(graph, tid)
    assert n.extras["status"] == STATUS_ABANDONED
    assert n.extras["abandon_reason"] == "not relevant"


# ── Multi-goal linking ──────────────────────────────────────────────────


def test_multi_goal_linking_dedupes_coerces(graph):
    tid = add_task(graph, "x", parent_goal_ids=[1, 2, "3", 1])
    assert get_task(graph, tid).extras["parent_goal_ids"] == [1, 2, 3]


def test_set_task_goals_replaces_list(graph):
    tid = add_task(graph, "x", parent_goal_ids=[1, 2])
    assert set_task_goals(graph, tid, [5, 6, 7])
    assert get_task(graph, tid).extras["parent_goal_ids"] == [5, 6, 7]
    # Empty list = unlink all.
    assert set_task_goals(graph, tid, [])
    assert get_task(graph, tid).extras["parent_goal_ids"] == []


# ── Filters / queries ───────────────────────────────────────────────────


def test_list_tasks_filters_by_status_and_origin(graph):
    a = add_task(graph, "user todo")
    b = add_task(graph, "baddle reflection", origin=ORIGIN_SUBSTRATE)
    complete_task(graph, b)
    user_live = list_tasks(graph, origin=ORIGIN_USER)
    substrate_done = list_tasks(graph, status=STATUS_DONE, origin=ORIGIN_SUBSTRATE)
    assert {n.id for n in user_live} == {a}
    assert {n.id for n in substrate_done} == {b}


def test_find_active_task_fuzzy_substring_and_ratio(graph):
    add_task(graph, "позвонить врачу")
    target = add_task(graph, "ужин с семьёй")
    # Substring shortcut (V1 паттерн).
    assert find_active_task_fuzzy(graph, "приготовил ужин с семьёй сегодня") == target
    # Different enough → no match.
    assert find_active_task_fuzzy(graph, "купить молоко") is None


def test_find_fuzzy_skips_terminal_tasks(graph):
    tid = add_task(graph, "report draft")
    complete_task(graph, tid)
    assert find_active_task_fuzzy(graph, "report draft") is None


# ── Touched-today cron ──────────────────────────────────────────────────


def test_reset_touched_flags_clears_only_flagged(graph):
    a = add_task(graph, "a")
    b = add_task(graph, "b")
    start_task(graph, a, now_ts=10.0)
    touch_task(graph, a, now_ts=20.0)
    assert get_task(graph, a).extras["touched_today"] is True
    cleared = reset_touched_flags(graph)
    assert cleared == 1
    assert get_task(graph, a).extras["touched_today"] is False
    # Untouched task untouched.
    assert get_task(graph, b).extras["touched_today"] is False


# ── Updates ─────────────────────────────────────────────────────────────


def test_update_task_estimates_partial(graph):
    tid = add_task(graph, "x")
    assert update_task_estimates(graph, tid, v=0.6, complexity=0.5)
    n = get_task(graph, tid)
    assert n.extras["V"] == 0.6
    assert n.extras["complexity"] == 0.5


def test_update_task_estimates_returns_false_when_no_op(graph):
    tid = add_task(graph, "x")
    assert update_task_estimates(graph, tid) is False


# ── Stats ───────────────────────────────────────────────────────────────


def test_task_stats_default_to_user_origin(graph):
    add_task(graph, "u1")
    add_task(graph, "u2")
    sub = add_task(graph, "s1", origin=ORIGIN_SUBSTRATE)
    complete_task(graph, sub)
    user = task_stats(graph)
    assert user["total"] == 2
    assert user["by_status"][STATUS_BACKLOG] == 2
    assert user["completion_rate"] == 0.0
    all_origins = task_stats(graph, origin=None)
    assert all_origins["total"] == 3
    assert all_origins["by_status"][STATUS_DONE] == 1


# ── Smoke ───────────────────────────────────────────────────────────────


def test_live_statuses_cover_pre_terminal(graph):
    """LIVE_STATUSES is the ground truth для what `select_tasks_for_day`
    + find_active_task_fuzzy treat как «still doable»."""
    assert set(LIVE_STATUSES) == {
        STATUS_BACKLOG, STATUS_SCHEDULED, STATUS_DEFERRED, STATUS_IN_PROGRESS,
    }
