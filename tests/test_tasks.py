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
    category_recovery_load,
    complete_task,
    defer_task,
    find_active_task_fuzzy,
    get_task,
    list_backlog_for_day,
    list_tasks,
    reset_touched_flags,
    schedule_task,
    select_tasks_for_day,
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


# ── Daily selection ─────────────────────────────────────────────────────


def _zero_pressure() -> dict:
    return {"phys": 0.0, "affect": 0.0, "cogload": 0.0}


def _heavy_pressure() -> dict:
    return {"phys": 0.85, "affect": 0.85, "cogload": 0.85}


def test_list_backlog_priority_order(graph):
    """V1 priority: deadline_urgent > touched_today > deferred > scheduled > backlog."""
    now = 1000.0
    plain = add_task(graph, "plain backlog")
    sched = add_task(graph, "scheduled today")
    schedule_task(graph, sched)
    deferred = add_task(graph, "deferred work")
    defer_task(graph, deferred)
    touched = add_task(graph, "touched today")
    start_task(graph, touched, now_ts=now - 100)
    touch_task(graph, touched, now_ts=now - 50)
    urgent = add_task(graph, "deadline soon", deadline_ts=now + 3600)

    order = [n.id for n in list_backlog_for_day(graph, now_ts=now)]
    assert order == [urgent, touched, deferred, sched, plain]


def test_list_backlog_excludes_terminal_and_other_date(graph):
    """Done/abandoned drop out, scheduled-for-other-date excluded unless touched."""
    keep = add_task(graph, "alive")
    done = add_task(graph, "done")
    complete_task(graph, done)
    other = add_task(graph, "tomorrow")
    schedule_task(graph, other, for_date="2099-12-31")

    ids = {n.id for n in list_backlog_for_day(graph, target_date="2026-05-19")}
    assert ids == {keep}


def test_select_tasks_for_day_count_under_low_pressure(graph):
    """Зero pressure → up to 4 tasks; full pressure → 0."""
    for i in range(6):
        add_task(graph, f"t{i}", complexity=0.3, category=f"cat{i}")
    rest = select_tasks_for_day(graph, _zero_pressure())
    assert len(rest) == 4
    full = select_tasks_for_day(graph, {"phys": 1.0, "affect": 1.0, "cogload": 1.0})
    assert full == []


def test_select_drops_high_complexity_under_pressure(graph):
    """Peak pressure 0.85 → max_complexity = 1 − 0.7×0.85 = 0.405. Tasks above
    that threshold (bias=1) drop out."""
    easy = add_task(graph, "easy", complexity=0.2, category="a")
    hard = add_task(graph, "hard", complexity=0.7, category="b")
    selected = select_tasks_for_day(graph, _heavy_pressure(), max_count=5)
    ids = {n.id for n in selected}
    assert easy in ids
    assert hard not in ids


def test_select_diversifies_by_category(graph):
    """One of each category first, then fill by priority. With cap=3 + two
    cat=work + one cat=health + one no-category → expect work + health + none."""
    w1 = add_task(graph, "w1", complexity=0.2, category="work")
    w2 = add_task(graph, "w2", complexity=0.2, category="work")
    h = add_task(graph, "h", complexity=0.2, category="health")
    none = add_task(graph, "none", complexity=0.2)
    selected = select_tasks_for_day(graph, _zero_pressure(), max_count=3)
    ids = {n.id for n in selected}
    # Each category represented before second-of-кategory pulled in.
    assert h in ids
    assert none in ids
    assert {w1, w2} & ids   # one of them at least
    assert len({"work", "health", "_none"} & {
        (get_task(graph, i).extras.get("category") or "_none") for i in ids
    }) == 3


def test_select_capacity_gate_drops_overweight_task(graph):
    """can_take_task drops tasks whose cost exceeds any contour's headroom."""
    # High cost task — V=1.0, U=1.0, interest=0.0, cogload-heavy.
    heavy = add_task(
        graph, "expensive", complexity=0.3, category="work",
        v=1.0, u=1.0, interest=0.0,
        contours={"phys": 0.0, "affect": 0.0, "cogload": 1.0},
    )
    light = add_task(graph, "cheap", complexity=0.3, category="health",
                     v=0.1, u=0.1, interest=0.9,
                     contours={"phys": 0.3, "affect": 0.3, "cogload": 0.4})
    # Cogload pressure already half-saturated — heavy cogload task should drop.
    pressure = {"phys": 0.0, "affect": 0.0, "cogload": 0.5}
    selected = select_tasks_for_day(graph, pressure, max_count=5)
    ids = {n.id for n in selected}
    assert light in ids
    assert heavy not in ids


def test_select_keeps_unestimated_tasks(graph):
    """Tasks without Power inputs pass through cost gate (UI flow estimates
    them later — don't auto-drop)."""
    unestimated = add_task(graph, "draft idea", complexity=0.2, category="learning")
    selected = select_tasks_for_day(graph, _heavy_pressure(), max_count=5)
    # Complexity 0.2 fits, no Power inputs to гate — should pass.
    assert unestimated in {n.id for n in selected}


def test_select_complexity_bias_per_category(graph):
    """complexity_bias multiplier lifts/depresses category sort gate. Bias > 1
    can push otherwise-easy task above the gate."""
    easy = add_task(graph, "easy", complexity=0.4, category="work")
    pressure = {"phys": 0.6, "affect": 0.6, "cogload": 0.6}
    # max_complexity = 1 − 0.7 × 0.6 = 0.58 → bias=1.0 passes easy (0.4).
    base = select_tasks_for_day(graph, pressure, max_count=5)
    assert easy in {n.id for n in base}
    # bias=2.0 → adjusted 0.8 > 0.58 → drop.
    biased = select_tasks_for_day(
        graph, pressure, max_count=5, complexity_bias={"work": 2.0},
    )
    assert easy not in {n.id for n in biased}


# ── Per-category recovery projection (Chunk 5a) ─────────────────────────


def _set_done_ts(graph, tid: int, ts: float):
    import datetime as _dt
    graph.get_node(tid).extras["done_ts"] = _dt.datetime.fromtimestamp(
        ts, _dt.timezone.utc,
    ).isoformat()


def test_recovery_load_empty_graph(graph):
    assert category_recovery_load(graph, now_ts=1000.0) == {}


def test_recovery_load_groups_by_category(graph):
    """Each completed task contributes weight to its category bucket."""
    now = 10_000.0
    a = add_task(graph, "x", category="work")
    b = add_task(graph, "y", category="work")
    c = add_task(graph, "z", category="health")
    for tid in (a, b, c):
        complete_task(graph, tid)
        _set_done_ts(graph, tid, now)
    load = category_recovery_load(graph, now_ts=now)
    # weight = 1.0 для each just-completed → work=2.0, health=1.0.
    assert load["work"] == pytest.approx(2.0, abs=1e-3)
    assert load["health"] == pytest.approx(1.0, abs=1e-3)


def test_recovery_load_decays_over_time(graph):
    """Half-life ago = 0.5 weight."""
    now = 30_000.0
    half = 14400.0
    tid = add_task(graph, "x", category="work")
    complete_task(graph, tid)
    _set_done_ts(graph, tid, now - half)
    load = category_recovery_load(graph, now_ts=now, half_life_seconds=half)
    assert load["work"] == pytest.approx(0.5, abs=1e-3)


def test_recovery_load_untyped_lands_in_none_bucket(graph):
    """Tasks без category land в "_none" key."""
    now = 1000.0
    tid = add_task(graph, "untyped")
    complete_task(graph, tid)
    _set_done_ts(graph, tid, now)
    load = category_recovery_load(graph, now_ts=now)
    assert load == {"_none": pytest.approx(1.0, abs=1e-3)}


def test_recovery_load_ignores_substrate_origin_by_default(graph):
    """User filter excludes substrate tasks unless origin=None."""
    now = 1000.0
    u = add_task(graph, "u", category="work")
    s = add_task(graph, "s", category="work", origin=ORIGIN_SUBSTRATE)
    complete_task(graph, u)
    complete_task(graph, s)
    _set_done_ts(graph, u, now)
    _set_done_ts(graph, s, now)
    user_load = category_recovery_load(graph, now_ts=now)
    all_load = category_recovery_load(graph, now_ts=now, origin=None)
    assert user_load["work"] == pytest.approx(1.0, abs=1e-3)
    assert all_load["work"] == pytest.approx(2.0, abs=1e-3)


def test_recovery_load_drives_complexity_bias_in_selection(graph):
    """End-to-end: recently completed cat → bias > 1 → cat task drops по
    complexity gate. Composed via _task_complexity_bias на real Runtime
    pattern: bias = {cat: 1.0 + load}."""
    now = 1000.0
    # Two equal-complexity backlog tasks, one cat already overworked.
    overworked = add_task(graph, "overworked", complexity=0.45, category="work")
    fresh = add_task(graph, "fresh", complexity=0.45, category="health")
    # Three recent completions в work → bias[work] = 1.0 + 3.0 = 4.0.
    for i in range(3):
        tid = add_task(graph, f"prior{i}", category="work")
        complete_task(graph, tid)
        _set_done_ts(graph, tid, now)
    load = category_recovery_load(graph, now_ts=now)
    bias = {cat: 1.0 + w for cat, w in load.items()}
    assert bias["work"] >= 3.0
    # Moderate pressure → max_complexity = 1.0 − 0.7×0.6 = 0.58
    pressure = {"phys": 0.6, "affect": 0.6, "cogload": 0.6}
    selected = select_tasks_for_day(
        graph, pressure, max_count=5, complexity_bias=bias,
    )
    ids = {n.id for n in selected}
    # «fresh» (bias=1.0 → 0.45) passes; «overworked» (bias=4.0 → 1.8) drops.
    assert fresh in ids
    assert overworked not in ids


# ── Smoke ───────────────────────────────────────────────────────────────


def test_live_statuses_cover_pre_terminal(graph):
    """LIVE_STATUSES is the ground truth для what `select_tasks_for_day`
    + find_active_task_fuzzy treat как «still doable»."""
    assert set(LIVE_STATUSES) == {
        STATUS_BACKLOG, STATUS_SCHEDULED, STATUS_DEFERRED, STATUS_IN_PROGRESS,
    }
