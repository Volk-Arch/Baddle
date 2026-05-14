"""Action graph primitive tests."""

import time
from pathlib import Path

from memory.graph import (
    ActionGraph,
    Node,
    bayesian_update_distinct,
    beta_mean_ci,
    beta_update,
    confidence_to_alpha_beta,
    cosine_similarity,
    d_from_relation,
)


# ── Bayesian helpers ─────────────────────────────────────────────────────


def test_confidence_to_alpha_beta_balanced():
    a, b = confidence_to_alpha_beta(0.5, total=4.0)
    assert a == b == 2.5


def test_confidence_to_alpha_beta_skewed():
    a, b = confidence_to_alpha_beta(0.9, total=4.0)
    assert a > b  # higher confidence → more weight in alpha


def test_beta_mean_ci_symmetric():
    ci = beta_mean_ci(2.0, 2.0)
    assert ci["mean"] == 0.5
    assert ci["ci_lower"] < ci["mean"] < ci["ci_upper"]


def test_beta_mean_ci_tight_with_more_evidence():
    """Tighter CI с more evidence (higher total)."""
    ci_loose = beta_mean_ci(2.0, 2.0)
    ci_tight = beta_mean_ci(20.0, 20.0)
    assert ci_tight["ci_upper"] - ci_tight["ci_lower"] < \
        ci_loose["ci_upper"] - ci_loose["ci_lower"]


def test_beta_update_supports_increases_alpha():
    a, b = beta_update(2.0, 2.0, supports=True, strength=1.5)
    assert a == 3.5
    assert b == 2.0


def test_beta_update_contradicts_increases_beta():
    a, b = beta_update(2.0, 2.0, supports=False, strength=1.5)
    assert a == 2.0
    assert b == 3.5


def test_d_from_relation():
    assert d_from_relation("supports", 0.8) == pytest_approx(0.2)
    assert d_from_relation("contradicts", 0.8) == pytest_approx(0.8)
    assert d_from_relation("other", 0.5) == 0.5


def pytest_approx(expected: float, abs_tol: float = 1e-9):
    """Lightweight approx comparator wrapper для tests без pytest dependency leak."""
    class _Approx:
        def __eq__(self, other):
            return abs(float(other) - expected) <= abs_tol
    return _Approx()


def test_bayesian_update_distinct_supports_raises_confidence():
    post = bayesian_update_distinct(prior=0.5, d=0.0, gamma=0.5)
    assert post > 0.5


def test_bayesian_update_distinct_contradicts_lowers_confidence():
    post = bayesian_update_distinct(prior=0.5, d=1.0, gamma=0.5)
    assert post < 0.5


def test_bayesian_update_zero_gamma_keeps_prior():
    """γ=0 means no update."""
    assert bayesian_update_distinct(0.5, 0.0, gamma=0.0) == 0.5


def test_cosine_similarity():
    import numpy as np
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == 1.0
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == 0.0
    assert cosine_similarity(np.array([]), np.array([1.0])) == 0.0


# ── ActionGraph CRUD ─────────────────────────────────────────────────────


def test_add_node_returns_id():
    g = ActionGraph()
    nid = g.add_node("hypothesis A", node_type="hypothesis", confidence=0.7)
    assert nid == 0
    n = g.get_node(nid)
    assert n is not None
    assert n.text == "hypothesis A"
    assert n.type == "hypothesis"
    assert n.confidence == 0.7


def test_add_node_assigns_sequential_ids():
    g = ActionGraph()
    ids = [g.add_node(f"n{i}") for i in range(5)]
    assert ids == [0, 1, 2, 3, 4]


def test_get_node_out_of_range_returns_none():
    g = ActionGraph()
    g.add_node("x")
    assert g.get_node(99) is None
    assert g.get_node(-1) is None


def test_delete_marks_scope_not_remove():
    g = ActionGraph()
    nid = g.add_node("x")
    assert g.delete_node(nid) is True
    n = g.get_node(nid)
    assert n is not None
    assert n.scope == "deleted"


def test_delete_unknown_returns_false():
    g = ActionGraph()
    assert g.delete_node(99) is False


# ── Edges ────────────────────────────────────────────────────────────────


def test_add_edge_validates_node_ids():
    g = ActionGraph()
    a = g.add_node("a")
    b = g.add_node("b")
    assert g.add_edge(a, b, "supports") is True
    assert g.add_edge(99, b) is False
    assert g.add_edge(a, 99) is False


def test_get_edges_filter_by_relation():
    g = ActionGraph()
    a, b, c = g.add_node("a"), g.add_node("b"), g.add_node("c")
    g.add_edge(a, b, "supports")
    g.add_edge(b, c, "branched_from")
    assert g.get_edges("supports") == [(a, b)]
    assert g.get_edges("branched_from") == [(b, c)]


def test_get_edges_all_returns_combined():
    g = ActionGraph()
    a, b, c = g.add_node("a"), g.add_node("b"), g.add_node("c")
    g.add_edge(a, b, "supports")
    g.add_edge(b, c, "contradicts")
    assert len(g.get_edges()) == 2


# ── Bayesian update ─────────────────────────────────────────────────────


def test_bayes_update_supports_raises_confidence_and_alpha():
    g = ActionGraph()
    nid = g.add_node("h", confidence=0.5)
    n = g.get_node(nid)
    initial_alpha = n.alpha
    g.bayes_update(nid, supports=True, strength=1.0, gamma=0.5)
    assert n.confidence > 0.5
    assert n.alpha > initial_alpha


def test_bayes_update_contradicts_lowers_confidence():
    g = ActionGraph()
    nid = g.add_node("h", confidence=0.7)
    n = g.get_node(nid)
    g.bayes_update(nid, supports=False, strength=1.0, gamma=0.5)
    assert n.confidence < 0.7
    assert n.beta > 2.5


def test_bayes_update_unknown_returns_false():
    g = ActionGraph()
    assert g.bayes_update(99, supports=True) is False


def test_confidence_ci_returns_bounds():
    g = ActionGraph()
    nid = g.add_node("h", confidence=0.8)
    ci = g.confidence_ci(nid)
    assert ci is not None
    assert 0 <= ci["ci_lower"] <= ci["mean"] <= ci["ci_upper"] <= 1


# ── Touch ────────────────────────────────────────────────────────────────


def test_touch_updates_last_accessed_and_boosts_confidence():
    g = ActionGraph()
    nid = g.add_node("h", confidence=0.5)
    n = g.get_node(nid)
    old_access = n.last_accessed
    time.sleep(0.001)
    g.touch(nid, boost=0.05)
    assert n.last_accessed != old_access
    assert n.confidence == 0.55


def test_touch_zero_boost_only_updates_timestamp():
    g = ActionGraph()
    nid = g.add_node("h", confidence=0.5)
    n = g.get_node(nid)
    g.touch(nid, boost=0.0)
    assert n.confidence == 0.5


# ── Similarity retrieval ─────────────────────────────────────────────────


def test_retrieve_similar_sorted_desc():
    g = ActionGraph()
    g.add_node("a", embedding=[1.0, 0.0])
    g.add_node("b", embedding=[0.9, 0.1])
    g.add_node("c", embedding=[0.0, 1.0])
    results = g.retrieve_similar([1.0, 0.0], top_k=5, min_similarity=0.0)
    assert results[0][0] == 0  # perfect match first
    assert results[0][1] > results[1][1] > results[2][1]


def test_retrieve_similar_min_similarity_filter():
    g = ActionGraph()
    g.add_node("a", embedding=[1.0, 0.0])
    g.add_node("b", embedding=[0.0, 1.0])
    results = g.retrieve_similar([1.0, 0.0], min_similarity=0.5)
    assert len(results) == 1
    assert results[0][0] == 0


def test_retrieve_similar_excludes_deleted():
    g = ActionGraph()
    a = g.add_node("a", embedding=[1.0])
    b = g.add_node("b", embedding=[1.0])
    g.delete_node(a)
    results = g.retrieve_similar([1.0], top_k=10, min_similarity=0.0)
    ids = [r[0] for r in results]
    assert a not in ids
    assert b in ids


def test_retrieve_similar_filters_by_type():
    g = ActionGraph()
    g.add_node("a", node_type="thought", embedding=[1.0])
    g.add_node("b", node_type="action", embedding=[1.0])
    results = g.retrieve_similar([1.0], node_types={"action"}, top_k=10, min_similarity=0.0)
    assert len(results) == 1
    assert results[0][0] == 1


def test_retrieve_similar_skips_nodes_without_embedding():
    g = ActionGraph()
    g.add_node("a", embedding=[1.0])
    g.add_node("b", embedding=None)
    results = g.retrieve_similar([1.0], min_similarity=0.0)
    assert len(results) == 1


# ── Persistence ──────────────────────────────────────────────────────────


def test_save_load_roundtrip(tmp_path: Path):
    g = ActionGraph()
    a = g.add_node("hypothesis", confidence=0.6, embedding=[0.1, 0.2, 0.3])
    b = g.add_node("evidence", node_type="evidence", confidence=0.8)
    g.add_edge(a, b, "supports")
    g.bayes_update(a, supports=True, strength=2.0)

    path = tmp_path / "graph.json"
    g.save(path)
    g2 = ActionGraph.load(path)

    assert len(g2.nodes) == 2
    assert g2.nodes[0].text == "hypothesis"
    assert g2.nodes[0].confidence == g.nodes[0].confidence
    assert g2.nodes[0].alpha == g.nodes[0].alpha
    assert g2.nodes[0].embedding == [0.1, 0.2, 0.3]
    assert g2.get_edges("supports") == [(a, b)]


def test_save_atomic_no_tmp_leftover(tmp_path: Path):
    g = ActionGraph()
    g.add_node("x")
    path = tmp_path / "graph.json"
    g.save(path)
    assert list(tmp_path.glob("*.tmp")) == []


def test_extras_roundtrip(tmp_path: Path):
    g = ActionGraph()
    g.add_node("action node", node_type="action",
               extras={"actor": "baddle", "action_kind": "sync_seeking"})
    path = tmp_path / "g.json"
    g.save(path)
    g2 = ActionGraph.load(path)
    n = g2.get_node(0)
    assert n.extras["actor"] == "baddle"
    assert n.extras["action_kind"] == "sync_seeking"
