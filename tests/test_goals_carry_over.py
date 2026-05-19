"""goals_carry_over projection — paradigm sanity tests.

Replaces retired focus_residue scalar (2026-05-18) as long-tail task
carry-over signal. Pure function over realized_cost records на completed
goal/task nodes — substrate's «cognitive carry» derives от actual work
history, not from stored scalar bumped per event.

Wired into Runtime._capacity_pressure as а floor для cogload contour.
"""

from __future__ import annotations

import datetime as _dt
import math

import pytest

from memory.graph import ActionGraph
from process.goals import _parse_done_ts, goals_carry_over
from process.tasks import add_task, complete_task


def _iso(ts: float) -> str:
    return _dt.datetime.fromtimestamp(ts, _dt.timezone.utc).isoformat()


@pytest.fixture()
def graph() -> ActionGraph:
    return ActionGraph()


def test_empty_graph_returns_zero(graph):
    assert goals_carry_over(graph, now_ts=1000.0) == 0.0


def test_no_completed_work_returns_zero(graph):
    tid = add_task(graph, "x", v=0.5)
    assert goals_carry_over(graph, now_ts=1000.0) == 0.0
    # Even completed work без realized_cost dict — defensive.
    n = graph.get_node(tid)
    n.extras["status"] = "done"
    n.extras["done_ts"] = _iso(900.0)
    n.extras["realized_cost"] = "not a dict"
    assert goals_carry_over(graph, now_ts=1000.0) == 0.0


def test_recent_completion_contributes_near_full_cost(graph):
    """Just-completed work → weight ≈ 1.0 → carry-over ≈ realized_cost."""
    now = 10_000.0
    tid = add_task(graph, "deep work", v=0.8, u=0.2, interest=0.3,
                   contours={"phys": 0.0, "affect": 0.0, "cogload": 1.0})
    complete_task(graph, tid)
    # Override done_ts к exactly now (just finished).
    n = graph.get_node(tid)
    n.extras["done_ts"] = _iso(now)
    carry = goals_carry_over(graph, now_ts=now)
    cost = n.extras["realized_cost"]["cogload"]
    assert carry == pytest.approx(cost, abs=1e-3)
    assert carry > 0.0


def test_half_life_decay_correct(graph):
    """At exactly half_life ago, weight = 0.5."""
    now = 20_000.0
    half_life = 14400.0  # 4h default
    tid = add_task(graph, "x", v=0.6, u=0.4, interest=0.4,
                   contours={"phys": 0.0, "affect": 0.0, "cogload": 1.0})
    complete_task(graph, tid)
    n = graph.get_node(tid)
    n.extras["done_ts"] = _iso(now - half_life)
    carry = goals_carry_over(graph, now_ts=now, half_life_seconds=half_life)
    expected = n.extras["realized_cost"]["cogload"] * 0.5
    assert carry == pytest.approx(expected, abs=1e-3)


def test_outside_window_returns_zero(graph):
    """Beyond 5 half-lives (≈3% weight) cutoff drops contribution."""
    now = 1_000_000.0
    tid = add_task(graph, "x", v=0.9, u=0.5, interest=0.0,
                   contours={"phys": 0.0, "affect": 0.0, "cogload": 1.0})
    complete_task(graph, tid)
    n = graph.get_node(tid)
    n.extras["done_ts"] = _iso(now - 10 * 14400.0)  # 10 half-lives ago
    carry = goals_carry_over(graph, now_ts=now, half_life_seconds=14400.0)
    assert carry == 0.0


def test_multiple_completions_accumulate(graph):
    """Two recent completions stack additively (then clamped к 1.0)."""
    now = 5_000.0
    contours = {"phys": 0.0, "affect": 0.0, "cogload": 1.0}
    a = add_task(graph, "a", v=0.5, u=0.5, interest=0.5, contours=contours)
    b = add_task(graph, "b", v=0.5, u=0.5, interest=0.5, contours=contours)
    complete_task(graph, a)
    complete_task(graph, b)
    for tid in (a, b):
        graph.get_node(tid).extras["done_ts"] = _iso(now)
    each_cost = graph.get_node(a).extras["realized_cost"]["cogload"]
    expected = min(1.0, 2 * each_cost)
    carry = goals_carry_over(graph, now_ts=now)
    assert carry == pytest.approx(expected, abs=1e-3)


def test_clamped_к_one(graph):
    """Many concurrent completions can over-sum но clamp к [0, 1]."""
    now = 1000.0
    contours = {"phys": 0.0, "affect": 0.0, "cogload": 1.0}
    for i in range(10):
        tid = add_task(graph, f"t{i}", v=1.0, u=1.0, interest=0.0,
                       contours=contours)
        complete_task(graph, tid)
        graph.get_node(tid).extras["done_ts"] = _iso(now)
    carry = goals_carry_over(graph, now_ts=now)
    assert carry == 1.0


def test_walks_goals_and_tasks(graph):
    """Both completed goal AND task nodes contribute."""
    from process.goals import add_goal, complete_goal
    now = 1000.0
    contours = {"phys": 0.0, "affect": 0.0, "cogload": 1.0}
    gid = add_goal(graph, "g", contours=contours, v=0.5, u=0.5, interest=0.5)
    tid = add_task(graph, "t", v=0.5, u=0.5, interest=0.5, contours=contours)
    complete_goal(graph, gid)
    complete_task(graph, tid)
    graph.get_node(gid).extras["done_ts"] = _iso(now)
    graph.get_node(tid).extras["done_ts"] = _iso(now)
    carry = goals_carry_over(graph, now_ts=now)
    # Two contributions ≈ 2 × 0.34375 ≈ 0.6875.
    assert carry > 0.5


def test_per_contour_query(graph):
    """contour kwarg pulls phys / affect projection — same shape."""
    now = 1000.0
    tid = add_task(graph, "x", v=1.0, u=0.0, interest=0.5,
                   contours={"phys": 1.0, "affect": 0.0, "cogload": 0.0})
    complete_task(graph, tid)
    graph.get_node(tid).extras["done_ts"] = _iso(now)
    cog = goals_carry_over(graph, now_ts=now, contour="cogload")
    phys = goals_carry_over(graph, now_ts=now, contour="phys")
    assert cog == 0.0
    assert phys > 0.0


def test_parse_done_ts_iso_and_numeric():
    """ISO string + numeric ts both round-trip к unix seconds."""
    iso = _dt.datetime.fromtimestamp(1700000000.0, _dt.timezone.utc).isoformat()
    assert _parse_done_ts(iso) == pytest.approx(1700000000.0, abs=1.0)
    assert _parse_done_ts(1700000000.0) == 1700000000.0
    assert _parse_done_ts(None) is None
    assert _parse_done_ts("not a date") is None
