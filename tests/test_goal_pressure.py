"""goal_pressure — the one measured backlog-load primitive valence couples to
(replaces the old summed magic mood-deltas). Load ∈ [0,1]; completion relief emerges."""
import pytest

from memory.graph import ActionGraph
from process.tasks import add_task, complete_task
from process.goals import goal_pressure


def test_empty_graph_zero_pressure():
    assert goal_pressure(ActionGraph(), now_ts=1000.0) == 0.0


def test_pressure_scales_with_active_count():
    g = ActionGraph()
    add_task(g, "a")
    p1 = goal_pressure(g, now_ts=1000.0)
    for i in range(4):
        add_task(g, f"t{i}")
    p5 = goal_pressure(g, now_ts=1000.0)
    assert 0.0 < p1 < p5
    assert p5 == pytest.approx(5.0 / 10.0)         # 5 tasks, no deadlines, full=10


def test_looming_deadline_weighs_more():
    now = 10_000.0
    g_far = ActionGraph()
    g_far.get_node(add_task(g_far, "x")).extras["deadline_ts"] = now + 10 * 24 * 3600
    g_near = ActionGraph()
    g_near.get_node(add_task(g_near, "x")).extras["deadline_ts"] = now + 3600  # 1h
    assert goal_pressure(g_near, now_ts=now) > goal_pressure(g_far, now_ts=now)


def test_completion_relieves_pressure():
    now = 10_000.0
    g = ActionGraph()
    ids = [add_task(g, f"t{i}") for i in range(4)]
    before = goal_pressure(g, now_ts=now)
    complete_task(g, ids[0])
    complete_task(g, ids[1])
    after = goal_pressure(g, now_ts=now)
    assert after < before                          # load drops → relief emerges


def test_substrate_origin_excluded():
    g = ActionGraph()
    g.get_node(add_task(g, "x")).extras["origin"] = "substrate"
    assert goal_pressure(g, now_ts=1000.0) == 0.0
