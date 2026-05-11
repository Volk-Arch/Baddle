"""Goals primitive tests."""

from memory.graph import ActionGraph
from process.goals import (
    abandon_goal,
    add_goal,
    complete_goal,
    get_goal,
    goal_stats,
    list_goals,
    record_instance,
    record_violation,
    update_goal,
)


# ── add_goal ─────────────────────────────────────────────────────────────


def test_add_oneshot_goal_defaults():
    g = ActionGraph()
    gid = add_goal(g, "ship release")
    n = g.get_node(gid)
    assert n.type == "goal"
    assert n.topic == "goal"
    assert n.text == "ship release"
    assert n.extras["kind"] == "oneshot"
    assert n.extras["status"] == "open"
    assert n.extras["priority"] == 0.5
    assert n.extras["deadline"] is None
    assert n.extras["category"] is None
    assert "instances" not in n.extras
    assert "violations" not in n.extras


def test_add_recurring_goal_has_instances_list():
    g = ActionGraph()
    gid = add_goal(
        g, "ходить в зал", kind="recurring",
        schedule={"times_per_week": 3},
    )
    n = g.get_node(gid)
    assert n.extras["kind"] == "recurring"
    assert n.extras["schedule"] == {"times_per_week": 3}
    assert n.extras["instances"] == []


def test_add_constraint_goal_has_violations_list():
    g = ActionGraph()
    gid = add_goal(
        g, "не сидеть до ночи", kind="constraint", polarity="avoid",
    )
    n = g.get_node(gid)
    assert n.extras["kind"] == "constraint"
    assert n.extras["polarity"] == "avoid"
    assert n.extras["violations"] == []


def test_add_constraint_requires_polarity():
    g = ActionGraph()
    try:
        add_goal(g, "x", kind="constraint")
    except ValueError as e:
        assert "polarity" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_add_unknown_kind_raises():
    g = ActionGraph()
    try:
        add_goal(g, "x", kind="unknown")
    except ValueError as e:
        assert "kind" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_add_clamps_priority():
    g = ActionGraph()
    gid = add_goal(g, "x", priority=1.5)
    assert g.get_node(gid).extras["priority"] == 1.0
    gid2 = add_goal(g, "y", priority=-0.5)
    assert g.get_node(gid2).extras["priority"] == 0.0


# ── state transitions ──────────────────────────────────────────────────


def test_complete_oneshot_sets_done():
    g = ActionGraph()
    gid = add_goal(g, "x")
    assert complete_goal(g, gid, reason="done it") is True
    n = g.get_node(gid)
    assert n.extras["status"] == "done"
    assert n.extras["completed_at"] is not None
    assert n.extras.get("complete_reason") == "done it"


def test_complete_already_terminal_returns_false():
    g = ActionGraph()
    gid = add_goal(g, "x")
    complete_goal(g, gid)
    assert complete_goal(g, gid) is False


def test_abandon_sets_abandoned():
    g = ActionGraph()
    gid = add_goal(g, "x")
    assert abandon_goal(g, gid, reason="changed mind") is True
    n = g.get_node(gid)
    assert n.extras["status"] == "abandoned"
    assert n.extras["abandoned_at"] is not None
    assert n.extras["abandon_reason"] == "changed mind"


def test_complete_unknown_returns_false():
    g = ActionGraph()
    assert complete_goal(g, 99) is False


def test_complete_non_goal_node_returns_false():
    g = ActionGraph()
    nid = g.add_node("not a goal", node_type="thought")
    assert complete_goal(g, nid) is False


# ── recurring / constraint accumulators ────────────────────────────────


def test_record_instance_appends_to_recurring():
    g = ActionGraph()
    gid = add_goal(g, "drink water", kind="recurring")
    assert record_instance(g, gid, note="glass 1") is True
    assert record_instance(g, gid, note="glass 2") is True
    n = g.get_node(gid)
    assert len(n.extras["instances"]) == 2
    assert n.extras["instances"][0]["note"] == "glass 1"
    assert "ts" in n.extras["instances"][0]


def test_record_instance_wrong_kind_returns_false():
    g = ActionGraph()
    gid = add_goal(g, "x", kind="oneshot")
    assert record_instance(g, gid) is False


def test_record_violation_appends_to_constraint():
    g = ActionGraph()
    gid = add_goal(g, "x", kind="constraint", polarity="avoid")
    assert record_violation(g, gid, note="slipped") is True
    n = g.get_node(gid)
    assert len(n.extras["violations"]) == 1
    assert n.extras["violations"][0]["note"] == "slipped"


def test_record_violation_wrong_kind_returns_false():
    g = ActionGraph()
    gid = add_goal(g, "x", kind="oneshot")
    assert record_violation(g, gid) is False


# ── update ───────────────────────────────────────────────────────────────


def test_update_goal_changes_fields():
    g = ActionGraph()
    gid = add_goal(g, "x", priority=0.3, category="work")
    assert update_goal(g, gid, text="x2", priority=0.9, category="life") is True
    n = g.get_node(gid)
    assert n.text == "x2"
    assert n.extras["priority"] == 0.9
    assert n.extras["category"] == "life"


def test_update_unknown_returns_false():
    g = ActionGraph()
    assert update_goal(g, 99, text="z") is False


# ── list / stats ────────────────────────────────────────────────────────


def test_list_goals_filters_by_status():
    g = ActionGraph()
    a = add_goal(g, "a")
    b = add_goal(g, "b")
    complete_goal(g, a)
    open_only = list_goals(g, status="open")
    done_only = list_goals(g, status="done")
    assert [n.id for n in open_only] == [b]
    assert [n.id for n in done_only] == [a]


def test_list_goals_filters_by_kind_and_category():
    g = ActionGraph()
    add_goal(g, "a", category="work")
    add_goal(g, "b", kind="recurring", category="health")
    add_goal(g, "c", kind="constraint", polarity="avoid", category="health")
    assert len(list_goals(g, kind="recurring")) == 1
    assert len(list_goals(g, category="health")) == 2


def test_list_goals_excludes_non_goal_nodes():
    g = ActionGraph()
    add_goal(g, "g")
    g.add_node("thought", node_type="thought")
    assert len(list_goals(g)) == 1


def test_get_goal_returns_node():
    g = ActionGraph()
    gid = add_goal(g, "x")
    assert get_goal(g, gid).text == "x"
    assert get_goal(g, 99) is None


def test_goal_stats_aggregates_counts():
    g = ActionGraph()
    a = add_goal(g, "a", category="work")
    add_goal(g, "b", kind="recurring")
    complete_goal(g, a)
    stats = goal_stats(g)
    assert stats["total"] == 2
    assert stats["by_status"] == {"open": 1, "done": 1}
    assert stats["by_kind"] == {"oneshot": 1, "recurring": 1}
    assert stats["completion_rate"] == 0.5


def test_goal_stats_empty():
    g = ActionGraph()
    stats = goal_stats(g)
    assert stats["total"] == 0
    assert stats["completion_rate"] == 0.0
