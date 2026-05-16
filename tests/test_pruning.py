"""V1 content-graph pruning + Hebbian decay tests.

Pure-function (ActionGraph manipulation, no Runtime instantiation).
"""

from __future__ import annotations

import datetime as _dt

from memory.graph import ActionGraph
from process.pruning import (
    CONTENT_AGE_DAYS,
    CONTENT_CONFIDENCE_THRESHOLD,
    DECAY_GRACE_DAYS,
    DECAY_MIN_CONFIDENCE,
    DECAY_PER_RUN,
    _age_days,
    consolidate_all,
    consolidate_content_graph,
    decay_unused_nodes,
)


# ── Helpers ───────────────────────────────────────────────────────────────


def _iso_days_ago(days: float) -> str:
    """ISO timestamp N days ago (UTC)."""
    return (_dt.datetime.now(_dt.timezone.utc)
             - _dt.timedelta(days=days)).isoformat()


def _make_graph_with(
    *,
    thought_confs: list[float] | None = None,
    thought_ages: list[float] | None = None,
    types: list[str] | None = None,
) -> ActionGraph:
    """Build a graph with nodes parameterized by (type, conf, age_days)."""
    g = ActionGraph()
    confs = thought_confs or [0.5]
    ages = thought_ages or [10.0]
    node_types = types or ["thought"] * len(confs)
    for t, c, age in zip(node_types, confs, ages):
        nid = g.add_node(f"text-{t}-{c}-{age}", node_type=t, confidence=c)
        g.nodes[nid].last_accessed = _iso_days_ago(age)
        g.nodes[nid].created_at = _iso_days_ago(age)
    return g


# ── _age_days ──────────────────────────────────────────────────────────────


def test_age_days_parses_iso_and_returns_positive():
    iso = _iso_days_ago(5.0)
    age = _age_days(iso)
    assert age is not None
    assert 4.99 < age < 5.01


def test_age_days_none_for_empty_string():
    assert _age_days("") is None
    assert _age_days(None) is None


def test_age_days_none_for_garbage():
    assert _age_days("not-a-date") is None


# ── decay_unused_nodes ─────────────────────────────────────────────────────


def test_decay_skips_fresh_nodes_in_grace_period():
    """Node < grace_days old → confidence unchanged."""
    g = _make_graph_with(
        thought_confs=[0.8],
        thought_ages=[0.5],  # less than DECAY_GRACE_DAYS = 1.0
    )
    initial_conf = g.nodes[0].confidence
    decay_unused_nodes(g)
    assert g.nodes[0].confidence == initial_conf


def test_decay_applies_to_aged_decayable_type():
    """Aged thought → confidence drops by decay_per_run."""
    g = _make_graph_with(
        thought_confs=[0.8],
        thought_ages=[5.0],  # past grace period
    )
    decay_unused_nodes(g)
    assert g.nodes[0].confidence == 0.795  # 0.8 - 0.005


def test_decay_floor_at_min_confidence():
    """Confidence at floor stays at floor."""
    g = _make_graph_with(
        thought_confs=[DECAY_MIN_CONFIDENCE],
        thought_ages=[5.0],
    )
    result = decay_unused_nodes(g)
    assert g.nodes[0].confidence == DECAY_MIN_CONFIDENCE
    assert result["decayed"] == 0


def test_decay_skips_non_decayable_types():
    """Goals/briefings/user_messages не trolling."""
    g = _make_graph_with(
        thought_confs=[0.8, 0.8, 0.8],
        thought_ages=[5.0, 5.0, 5.0],
        types=["goal", "briefing", "user_message"],
    )
    decay_unused_nodes(g)
    for n in g.nodes:
        assert n.confidence == 0.8


def test_decay_dry_run_does_not_modify():
    """dry_run=True → no state mutation."""
    g = _make_graph_with(thought_confs=[0.8], thought_ages=[5.0])
    initial = g.nodes[0].confidence
    result = decay_unused_nodes(g, dry_run=True)
    assert g.nodes[0].confidence == initial
    assert result["decayed"] == 1  # counts candidate но не applies
    assert result["dry_run"] is True


def test_decay_skips_deleted_nodes():
    """scope='deleted' → not decayed."""
    g = _make_graph_with(thought_confs=[0.8], thought_ages=[5.0])
    g.nodes[0].scope = "deleted"
    initial = g.nodes[0].confidence
    result = decay_unused_nodes(g)
    assert g.nodes[0].confidence == initial
    assert result["decayed"] == 0


# ── consolidate_content_graph ──────────────────────────────────────────────


def test_prune_removes_low_conf_aged_unprotected_node():
    """Below threshold + old + unprotected → pruned."""
    g = _make_graph_with(
        thought_confs=[0.2],
        thought_ages=[CONTENT_AGE_DAYS + 1],
    )
    result = consolidate_content_graph(g)
    assert result["removed"] == 1
    assert g.nodes[0].scope == "deleted"


def test_prune_keeps_high_confidence_node():
    """confidence >= threshold → kept regardless of age."""
    g = _make_graph_with(
        thought_confs=[CONTENT_CONFIDENCE_THRESHOLD + 0.1],
        thought_ages=[CONTENT_AGE_DAYS + 10],
    )
    result = consolidate_content_graph(g)
    assert result["removed"] == 0
    assert g.nodes[0].scope == "graph"


def test_prune_keeps_fresh_low_conf_node():
    """confidence low but fresh (age < threshold) → kept."""
    g = _make_graph_with(
        thought_confs=[0.1],
        thought_ages=[5.0],  # young
    )
    result = consolidate_content_graph(g)
    assert result["removed"] == 0


def test_prune_keeps_protected_node_via_goal_edge():
    """Node referenced by goal через supports → protected."""
    g = ActionGraph()
    goal_id = g.add_node("strategic goal", node_type="goal", confidence=0.9)
    weak_id = g.add_node("thought", node_type="thought", confidence=0.1)
    g.nodes[weak_id].last_accessed = _iso_days_ago(CONTENT_AGE_DAYS + 10)
    g.nodes[weak_id].created_at = _iso_days_ago(CONTENT_AGE_DAYS + 10)
    g.add_edge(goal_id, weak_id, relation="supports")
    result = consolidate_content_graph(g)
    assert result["removed"] == 0


def test_prune_keeps_user_message_type():
    """user_message untouched даже при low conf + old age."""
    g = _make_graph_with(
        thought_confs=[0.1],
        thought_ages=[CONTENT_AGE_DAYS + 10],
        types=["user_message"],
    )
    result = consolidate_content_graph(g)
    assert result["removed"] == 0


def test_prune_dry_run_lists_candidates_without_removing():
    """dry_run=True → candidates returned, scope unchanged."""
    g = _make_graph_with(
        thought_confs=[0.2],
        thought_ages=[CONTENT_AGE_DAYS + 5],
    )
    result = consolidate_content_graph(g, dry_run=True)
    assert result["candidates"] == [0]
    assert result["removed"] == 0
    assert g.nodes[0].scope == "graph"


def test_prune_skips_already_deleted_nodes():
    """Already deleted node не входит в candidates."""
    g = _make_graph_with(
        thought_confs=[0.2],
        thought_ages=[CONTENT_AGE_DAYS + 5],
    )
    g.nodes[0].scope = "deleted"
    result = consolidate_content_graph(g)
    assert result["candidates"] == []


# ── consolidate_all (combined decay+prune) ─────────────────────────────────


def test_consolidate_all_decay_then_prune():
    """Decay first, then prune — both above threshold even after decay → kept."""
    # 0.32 stored, decayed to 0.315 — still ≥ 0.3, не pruned.
    g = _make_graph_with(
        thought_confs=[0.8, 0.32],
        thought_ages=[CONTENT_AGE_DAYS + 5, CONTENT_AGE_DAYS + 5],
    )
    result = consolidate_all(g)
    assert result["decay"]["decayed"] == 2
    assert result["prune"]["removed"] == 0


def test_consolidate_all_decay_then_prune_full_cycle():
    """Node decayed below threshold becomes prune candidate."""
    g = _make_graph_with(
        thought_confs=[0.29, 0.8],  # 0.29 already below 0.3 threshold
        thought_ages=[CONTENT_AGE_DAYS + 5, 5.0],
    )
    result = consolidate_all(g)
    # First node aged + below threshold + decayed → pruned
    assert result["prune"]["removed"] == 1
    assert g.nodes[0].scope == "deleted"
    # Second node — fresh, не tракается
    assert g.nodes[1].scope == "graph"


# ── touch() interaction ────────────────────────────────────────────────────


def test_touch_boost_offsets_decay():
    """ActionGraph.touch() boost re-elevates confidence."""
    g = _make_graph_with(thought_confs=[0.5], thought_ages=[5.0])
    decay_unused_nodes(g)  # 0.5 → 0.495
    assert g.nodes[0].confidence == 0.495
    g.touch(0, boost=0.02)
    assert g.nodes[0].confidence == 0.515  # 0.495 + 0.02
    # last_accessed updated → next decay sees fresh node
    decay_unused_nodes(g)
    assert g.nodes[0].confidence == 0.515  # not decayed (grace period reset)
