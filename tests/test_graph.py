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


# ── Evidence edges (bump_evidence) ───────────────────────────────────────


def test_bump_evidence_supports_raises_confidence_and_adds_edges():
    g = ActionGraph()
    h = g.add_node("hypothesis", node_type="hypothesis", confidence=0.5)
    e = g.add_node("supporting evidence", node_type="evidence")
    assert g.bump_evidence(h, e, supports=True, strength=2.0) is True
    assert g.get_node(h).confidence > 0.5
    assert (h, e) in g.get_edges("supports")
    assert (e, h) in g.get_edges("evidence_for")


def test_bump_evidence_contradicts_lowers_confidence_and_adds_edges():
    g = ActionGraph()
    h = g.add_node("hypothesis", node_type="hypothesis", confidence=0.7)
    e = g.add_node("counter evidence", node_type="evidence")
    assert g.bump_evidence(h, e, supports=False, strength=2.0) is True
    assert g.get_node(h).confidence < 0.7
    assert (h, e) in g.get_edges("contradicts")
    assert (e, h) in g.get_edges("evidence_for")


def test_bump_evidence_updates_beta_backing():
    g = ActionGraph()
    h = g.add_node("hypothesis", confidence=0.5)
    e = g.add_node("evidence")
    initial_alpha = g.get_node(h).alpha
    g.bump_evidence(h, e, supports=True, strength=1.0)
    assert g.get_node(h).alpha > initial_alpha


def test_bump_evidence_invalid_ids_returns_false():
    g = ActionGraph()
    h = g.add_node("hypothesis")
    assert g.bump_evidence(h, 99, supports=True) is False
    assert g.bump_evidence(99, h, supports=True) is False


# ── Action lifecycle (close_action / consolidate_actions) ────────────────


def test_close_action_creates_outcome_node_and_caused_by_edge():
    g = ActionGraph()
    a = g.add_node("counter_wave fired", node_type="action")
    oid = g.close_action(a, "coherence rose", delta_sync_error=-0.3, now=1000.0)
    assert oid is not None
    outcome = g.get_node(oid)
    assert outcome.type == "outcome"
    assert outcome.text == "coherence rose"
    assert g.get_edges("caused_by") == [(a, oid)]


def test_close_action_marks_action_closed():
    g = ActionGraph()
    a = g.add_node("action", node_type="action")
    oid = g.close_action(a, "outcome", delta_sync_error=-0.1, now=1000.0)
    n = g.get_node(a)
    assert n.extras["closed"] is True
    assert n.extras["closed_ts"] == 1000.0
    assert n.extras["outcome_id"] == oid
    assert n.extras["delta_sync_error"] == -0.1


def test_close_action_records_outcome_metadata():
    g = ActionGraph()
    a = g.add_node("action", node_type="action")
    oid = g.close_action(a, "user replied", delta_sync_error=-0.25,
                         user_reaction="reply", now=500.0)
    outcome = g.get_node(oid)
    assert outcome.extras["delta_sync_error"] == -0.25
    assert outcome.extras["user_reaction"] == "reply"
    assert outcome.extras["action_id"] == a
    assert outcome.extras["closed_ts"] == 500.0


def test_close_action_invalid_id_returns_none():
    g = ActionGraph()
    assert g.close_action(99, "outcome", delta_sync_error=0.0) is None


def test_close_action_already_closed_returns_none():
    g = ActionGraph()
    a = g.add_node("action", node_type="action")
    g.close_action(a, "first", delta_sync_error=-0.1, now=1.0)
    assert g.close_action(a, "second", delta_sync_error=-0.2, now=2.0) is None


def test_close_action_deleted_action_returns_none():
    g = ActionGraph()
    a = g.add_node("action", node_type="action")
    g.delete_node(a)
    assert g.close_action(a, "outcome", delta_sync_error=0.0) is None


def test_consolidate_actions_archives_old_weak_signal_pair():
    g = ActionGraph()
    a = g.add_node("old weak action", node_type="action")
    oid = g.close_action(a, "no change", delta_sync_error=0.01, now=0.0)
    summary = g.consolidate_actions(
        age_days=30, signal_threshold=0.05, now=40 * 86400.0,
    )
    assert summary["archived"] == 1
    assert g.get_node(a).scope == "archived"
    assert g.get_node(oid).scope == "archived"


def test_consolidate_actions_keeps_high_signal():
    g = ActionGraph()
    a = g.add_node("old strong action", node_type="action")
    g.close_action(a, "big improvement", delta_sync_error=-0.5, now=0.0)
    summary = g.consolidate_actions(
        age_days=30, signal_threshold=0.05, now=40 * 86400.0,
    )
    assert summary["archived"] == 0
    assert summary["kept"] == 1
    assert g.get_node(a).scope == "graph"


def test_consolidate_actions_keeps_recent_weak_signal():
    g = ActionGraph()
    a = g.add_node("recent weak action", node_type="action")
    g.close_action(a, "no change", delta_sync_error=0.01, now=0.0)
    summary = g.consolidate_actions(age_days=30, now=5 * 86400.0)
    assert summary["archived"] == 0
    assert g.get_node(a).scope == "graph"


def test_consolidate_actions_ignores_open_actions():
    g = ActionGraph()
    g.add_node("never closed", node_type="action")
    summary = g.consolidate_actions(age_days=30, now=99 * 86400.0)
    assert summary["scanned"] == 0
    assert summary["archived"] == 0


# ── score_action_candidates — V1-port #2 RL readout ──────────────────────


def _add_closed_action(
    g: ActionGraph,
    kind: str,
    tone: str,
    delta: float,
    now: float = 0.0,
    time_of_day: str | None = None,
) -> int:
    """Helper — add an action with the right extras shape and close it."""
    extras = {"action_kind": kind, "tone": tone}
    if time_of_day:
        extras["context"] = {"time_of_day": time_of_day}
    aid = g.add_node("action", node_type="action", extras=extras)
    g.close_action(aid, "outcome", delta_sync_error=delta, now=now)
    return aid


def test_score_action_candidates_empty_graph_all_zeros():
    g = ActionGraph()
    scores = g.score_action_candidates("sync_seeking", ["caring", "ambient"])
    assert scores == {"caring": 0.0, "ambient": 0.0}


def test_score_action_candidates_below_min_history_all_zeros():
    # min_history=3 — only 2 closed actions across all variants
    g = ActionGraph()
    _add_closed_action(g, "sync_seeking", "caring", -0.1)
    _add_closed_action(g, "sync_seeking", "ambient", -0.2)
    scores = g.score_action_candidates(
        "sync_seeking", ["caring", "ambient"], min_history=3,
    )
    assert scores == {"caring": 0.0, "ambient": 0.0}


def test_score_action_candidates_mean_negated_delta():
    # delta_sync_error = after − before. Negative = sync_error fell = good.
    # Score = −delta; so negative deltas give positive scores.
    g = ActionGraph()
    _add_closed_action(g, "sync_seeking", "caring", -0.3)  # → score +0.3
    _add_closed_action(g, "sync_seeking", "caring", -0.1)  # → score +0.1
    _add_closed_action(g, "sync_seeking", "caring", -0.2)  # → score +0.2
    scores = g.score_action_candidates("sync_seeking", ["caring"])
    assert abs(scores["caring"] - 0.2) < 1e-6  # mean (0.3+0.1+0.2)/3 = 0.2


def test_score_action_candidates_ranks_variants():
    # Caring consistently helps, ambient consistently hurts.
    g = ActionGraph()
    for _ in range(3):
        _add_closed_action(g, "sync_seeking", "caring", -0.4)
    for _ in range(3):
        _add_closed_action(g, "sync_seeking", "ambient", +0.2)
    scores = g.score_action_candidates(
        "sync_seeking", ["caring", "ambient"],
    )
    assert scores["caring"] > 0
    assert scores["ambient"] < 0
    assert scores["caring"] > scores["ambient"]


def test_score_action_candidates_wrong_kind_ignored():
    g = ActionGraph()
    for _ in range(3):
        _add_closed_action(g, "novelty_probe", "caring", -0.5)  # wrong kind
    scores = g.score_action_candidates("sync_seeking", ["caring"])
    assert scores == {"caring": 0.0}  # min_history not met


def test_score_action_candidates_open_actions_ignored():
    g = ActionGraph()
    # 3 open + 0 closed — none counted
    for _ in range(3):
        g.add_node(
            "open", node_type="action",
            extras={"action_kind": "sync_seeking", "tone": "caring"},
        )
    scores = g.score_action_candidates("sync_seeking", ["caring"])
    assert scores == {"caring": 0.0}


def test_score_action_candidates_time_of_day_filter():
    g = ActionGraph()
    # 3 morning + 3 evening — same variant, opposite outcomes
    for _ in range(3):
        _add_closed_action(g, "sync_seeking", "caring", -0.3,
                            time_of_day="morning")
    for _ in range(3):
        _add_closed_action(g, "sync_seeking", "caring", +0.3,
                            time_of_day="evening")
    morning = g.score_action_candidates(
        "sync_seeking", ["caring"], time_of_day="morning",
    )
    evening = g.score_action_candidates(
        "sync_seeking", ["caring"], time_of_day="evening",
    )
    assert morning["caring"] > 0
    assert evening["caring"] < 0


def test_score_action_candidates_unknown_variant_dropped():
    # Closed actions with a tone not in candidates list — silently skipped.
    g = ActionGraph()
    for _ in range(3):
        _add_closed_action(g, "sync_seeking", "weird_tone", -0.5)
    scores = g.score_action_candidates("sync_seeking", ["caring"])
    assert scores == {"caring": 0.0}  # min_history not met


def test_score_action_candidates_archived_excluded():
    # Archived actions (post-consolidation) не counted — score reflects
    # only active learning material.
    g = ActionGraph()
    for _ in range(3):
        _add_closed_action(g, "sync_seeking", "caring", +0.5)  # bad
    # Archive them all
    for n in list(g.nodes):
        n.scope = "archived"
    scores = g.score_action_candidates("sync_seeking", ["caring"])
    assert scores == {"caring": 0.0}


# ── Chat continuation linking ────────────────────────────────────────────


def test_link_chat_continuation_links_to_prior_chat_node():
    g = ActionGraph()
    g.add_node("привет", node_type="user_message")
    r0 = g.add_node("здравствуй", node_type="baddle_response")
    u1 = g.add_node("как дела", node_type="user_message")
    prior = g.link_chat_continuation(u1)
    assert prior == r0  # most recent prior chat node
    assert (r0, u1) in g.get_edges("followed_by")


def test_link_chat_continuation_root_message_returns_none():
    g = ActionGraph()
    u0 = g.add_node("первое сообщение", node_type="user_message")
    assert g.link_chat_continuation(u0) is None
    assert g.get_edges("followed_by") == []


def test_link_chat_continuation_skips_non_chat_nodes():
    g = ActionGraph()
    u0 = g.add_node("привет", node_type="user_message")
    g.add_node("случайная мысль", node_type="thought")
    g.add_node("гипотеза", node_type="hypothesis")
    u1 = g.add_node("ещё сообщение", node_type="user_message")
    assert g.link_chat_continuation(u1) == u0  # skips thought/hypothesis


def test_link_chat_continuation_invalid_id_returns_none():
    g = ActionGraph()
    assert g.link_chat_continuation(99) is None


def test_link_chat_continuation_skips_deleted_prior():
    g = ActionGraph()
    u0 = g.add_node("удалённое", node_type="user_message")
    g.delete_node(u0)
    u1 = g.add_node("новое", node_type="user_message")
    assert g.link_chat_continuation(u1) is None


def test_link_chat_continuation_window_excludes_stale_prior():
    g = ActionGraph()
    u0 = g.add_node("старое сообщение", node_type="user_message")
    u1 = g.add_node("новое сообщение", node_type="user_message")
    g.get_node(u0).created_at = "2020-01-01T00:00:00+00:00"
    assert g.link_chat_continuation(u1, window_s=3600.0) is None
    assert g.get_edges("followed_by") == []


def test_link_chat_continuation_wave_response_is_chat_type():
    g = ActionGraph()
    w0 = g.add_node("волновой ответ", node_type="wave_response")
    u1 = g.add_node("следующее", node_type="user_message")
    assert g.link_chat_continuation(u1) == w0
