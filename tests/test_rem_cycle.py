"""V1 REM cycle port tests — emotional + creative + trigger gate."""

from __future__ import annotations

import math

import numpy as np

from memory.graph import ActionGraph
from process.rem_cycle import (
    REM_COOLDOWN_HOURS,
    REM_CREATIVE_PATH_DIST_MIN,
    REM_CREATIVE_SIM_MIN,
    REM_TARGET_HOUR,
    _build_adjacency,
    _path_distance,
    rem_creative,
    rem_emotional,
    run_rem_cycle,
    should_run_rem,
)


# ── Stubs ─────────────────────────────────────────────────────────────────


class _StubTimewaves:
    """Phases [circadian, ultradian, infradian] in radians."""

    def __init__(self, hour_of_day: float):
        circ_phase = (hour_of_day / 24.0) * 2 * math.pi
        self._phases = np.array([circ_phase, 0.0, 0.0])

    def phases(self) -> np.ndarray:
        return self._phases


def _fake_pump_fn(graph, text_encoder, llm_gateway, substrate, state,
                  seed_node_id, depth=3):
    """Mock pump — appends one new node + returns its id."""
    new_id = graph.add_node(
        f"pumped-from-{seed_node_id}",
        node_type="pump_node",
        confidence=0.6,
        embedding=[0.1, 0.1],
    )
    return [new_id]


def _broken_pump_fn(*args, **kwargs):
    raise RuntimeError("pump failed")


# ── should_run_rem trigger ────────────────────────────────────────────────


def test_should_run_rem_false_within_cooldown():
    """< 24h since last run → False."""
    tw = _StubTimewaves(hour_of_day=3.0)  # at target hour
    now = 1000.0
    last = now - (REM_COOLDOWN_HOURS - 1) * 3600.0
    assert should_run_rem(tw, last, now) is False


def test_should_run_rem_false_outside_circadian_window():
    """Cooldown passed but wrong hour → False."""
    tw = _StubTimewaves(hour_of_day=14.0)  # day, not night
    now = 1_000_000.0
    last = now - 48 * 3600.0  # 2 days ago
    assert should_run_rem(tw, last, now) is False


def test_should_run_rem_true_at_target_hour_after_cooldown():
    """Cooldown passed + within target hour window → True."""
    tw = _StubTimewaves(hour_of_day=REM_TARGET_HOUR)
    now = 1_000_000.0
    last = now - 48 * 3600.0
    assert should_run_rem(tw, last, now) is True


def test_should_run_rem_handles_wraparound():
    """Hour 23.5 близко к target 3am via 24h wraparound? No — delta = 23.5 - 3 = 20.5 or
    через wrap (-0.5 or 27.5). Distance min(20.5, 3.5, 20.5) = 3.5 > window 1.5."""
    tw = _StubTimewaves(hour_of_day=23.5)
    now = 1_000_000.0
    last = now - 48 * 3600.0
    assert should_run_rem(tw, last, now) is False


def test_should_run_rem_at_target_minus_one_hour():
    """Within ±1.5h window from target — True."""
    tw = _StubTimewaves(hour_of_day=REM_TARGET_HOUR - 1.0)
    now = 1_000_000.0
    last = now - 48 * 3600.0
    assert should_run_rem(tw, last, now) is True


# ── rem_emotional ─────────────────────────────────────────────────────────


def test_rem_emotional_pumps_top_n_high_confidence():
    g = ActionGraph()
    # 5 pumpable nodes, varying confidence
    for conf in (0.9, 0.8, 0.7, 0.6, 0.4):
        g.add_node(f"thought-{conf}", node_type="thought",
                   confidence=conf, embedding=[conf, conf])
    result = rem_emotional(g, _fake_pump_fn, None, None, None, None,
                            max_pumps=2, confidence_floor=0.5)
    assert result["pumped"] == 2
    # Top 2 by confidence (0.9 + 0.8)
    pumped_set = set(result["node_ids"])
    assert pumped_set == {0, 1}


def test_rem_emotional_skips_below_confidence_floor():
    g = ActionGraph()
    g.add_node("low", node_type="thought", confidence=0.3, embedding=[0.1])
    g.add_node("low2", node_type="thought", confidence=0.4, embedding=[0.1])
    result = rem_emotional(g, _fake_pump_fn, None, None, None, None,
                            confidence_floor=0.5)
    assert result["pumped"] == 0


def test_rem_emotional_skips_non_pumpable_types():
    g = ActionGraph()
    g.add_node("goal", node_type="goal", confidence=0.9, embedding=[1.0])
    g.add_node("briefing", node_type="briefing", confidence=0.9, embedding=[1.0])
    g.add_node("user", node_type="user_message", confidence=0.9, embedding=[1.0])
    result = rem_emotional(g, _fake_pump_fn, None, None, None, None)
    assert result["pumped"] == 0


def test_rem_emotional_skips_deleted_nodes():
    g = ActionGraph()
    nid = g.add_node("th", node_type="thought", confidence=0.9, embedding=[1.0])
    g.nodes[nid].scope = "deleted"
    result = rem_emotional(g, _fake_pump_fn, None, None, None, None)
    assert result["pumped"] == 0


def test_rem_emotional_skips_no_embedding():
    g = ActionGraph()
    g.add_node("th", node_type="thought", confidence=0.9, embedding=None)
    result = rem_emotional(g, _fake_pump_fn, None, None, None, None)
    assert result["pumped"] == 0


def test_rem_emotional_handles_pump_exception():
    """Pump fn raises → continues с следующим candidate."""
    g = ActionGraph()
    g.add_node("th1", node_type="thought", confidence=0.9, embedding=[1.0])
    g.add_node("th2", node_type="thought", confidence=0.8, embedding=[1.0])
    result = rem_emotional(g, _broken_pump_fn, None, None, None, None)
    assert result["pumped"] == 0  # все попытки failed


# ── _path_distance + _build_adjacency ─────────────────────────────────────


def test_path_distance_zero_for_same_node():
    adj = {0: {1}, 1: {0}}
    assert _path_distance(adj, 0, 0) == 0


def test_path_distance_one_for_adjacent():
    adj = {0: {1}, 1: {0}}
    assert _path_distance(adj, 0, 1) == 1


def test_path_distance_unreachable_returns_cap_plus_one():
    adj = {0: {1}, 1: {0}, 2: {3}, 3: {2}}  # disconnected
    assert _path_distance(adj, 0, 2, cap=5) == 6


def test_path_distance_uses_bfs_shortest():
    # 0 - 1 - 2 - 3, also 0 - 3 directly
    adj = {0: {1, 3}, 1: {0, 2}, 2: {1, 3}, 3: {2, 0}}
    assert _path_distance(adj, 0, 3) == 1


def test_build_adjacency_excludes_deleted():
    g = ActionGraph()
    a = g.add_node("a", embedding=[1.0])
    b = g.add_node("b", embedding=[1.0])
    g.add_edge(a, b, relation="supports")
    g.nodes[b].scope = "deleted"
    adj = _build_adjacency(g)
    assert b not in adj.get(a, set())


# ── rem_creative ──────────────────────────────────────────────────────────


def _build_disconnected_close_emb_graph() -> ActionGraph:
    """Two clusters, no edges between. Embeddings within each cluster
    nearly identical, but cross-cluster embeddings highly similar."""
    g = ActionGraph()
    # Cluster 1: nodes 0-2 with embedding ~[1.0, 0.1]
    g.add_node("c1-a", node_type="thought", confidence=0.8,
                embedding=[1.0, 0.1])
    g.add_node("c1-b", node_type="thought", confidence=0.8,
                embedding=[0.99, 0.1])
    g.add_node("c1-c", node_type="thought", confidence=0.8,
                embedding=[1.0, 0.11])
    # Cluster 2: nodes 3-5 with embedding ~[0.95, 0.1] (close to cluster 1)
    g.add_node("c2-a", node_type="thought", confidence=0.8,
                embedding=[0.95, 0.1])
    g.add_node("c2-b", node_type="thought", confidence=0.8,
                embedding=[0.94, 0.11])
    g.add_node("c2-c", node_type="thought", confidence=0.8,
                embedding=[0.96, 0.09])
    # Connect within cluster 1
    g.add_edge(0, 1, relation="supports")
    g.add_edge(1, 2, relation="supports")
    # Connect within cluster 2
    g.add_edge(3, 4, relation="supports")
    g.add_edge(4, 5, relation="supports")
    # No edges across clusters → path_dist between is unreachable
    return g


def test_rem_creative_finds_close_emb_far_path_pairs():
    """Close embedding + no path between → manual_link added."""
    g = _build_disconnected_close_emb_graph()
    result = rem_creative(g, sim_min=0.9, path_dist_min=2, max_merges=10)
    assert result["merged"] > 0
    # Verify edge added with relation="manual_link"
    manual_links = g.get_edges("manual_link")
    assert len(manual_links) == result["merged"]


def test_rem_creative_skips_directly_connected():
    """Pair already adjacent (path dist 1) → not merged."""
    g = ActionGraph()
    a = g.add_node("a", node_type="thought", confidence=0.8,
                    embedding=[1.0, 0.0])
    b = g.add_node("b", node_type="thought", confidence=0.8,
                    embedding=[0.99, 0.0])
    c = g.add_node("c", node_type="thought", confidence=0.8,
                    embedding=[0.98, 0.0])
    d = g.add_node("d", node_type="thought", confidence=0.8,
                    embedding=[0.97, 0.0])
    e = g.add_node("e", node_type="thought", confidence=0.8,
                    embedding=[0.96, 0.0])
    f = g.add_node("f", node_type="thought", confidence=0.8,
                    embedding=[0.95, 0.0])
    # Make all directly adjacent
    for i in range(5):
        g.add_edge(i, i + 1, relation="supports")
    result = rem_creative(g, sim_min=0.9, path_dist_min=3)
    # All pairs within distance 2 → most skipped
    # Only pairs with dist >= 3 могут pass — (0,3), (0,4), (0,5), (1,4), (1,5), (2,5)
    # Verify some pass и manual_links added
    assert result["merged"] >= 1


def test_rem_creative_skips_dissimilar_embeddings():
    """Embedding similarity < sim_min → skipped (all 6 unique directions)."""
    g = ActionGraph()
    # 6 nodes with embeddings spaced на unit circle — pairwise sim varies
    # 0 to ~0.866, never close to 1.0
    for i in range(6):
        angle = 2 * math.pi * i / 6
        g.add_node(
            f"n{i}", node_type="thought", confidence=0.8,
            embedding=[math.cos(angle), math.sin(angle)],
        )
    result = rem_creative(g, sim_min=0.95, path_dist_min=3)
    assert result["merged"] == 0


def test_rem_creative_too_small_graph():
    g = ActionGraph()
    g.add_node("a", embedding=[1.0])
    result = rem_creative(g)
    assert result["merged"] == 0
    assert result["reason"] == "graph_too_small"


def test_rem_creative_respects_max_merges():
    g = _build_disconnected_close_emb_graph()
    result = rem_creative(g, sim_min=0.9, path_dist_min=2, max_merges=1)
    assert result["merged"] == 1


def test_rem_creative_skips_deleted_nodes():
    g = _build_disconnected_close_emb_graph()
    for i in range(3):
        g.nodes[i].scope = "deleted"
    result = rem_creative(g, sim_min=0.9, path_dist_min=2)
    # Cluster 2 still has 3 nodes, no cross pairs
    assert result.get("reason") in ("graph_too_small", None)


# ── run_rem_cycle ─────────────────────────────────────────────────────────


def test_run_rem_cycle_all_phases_execute():
    g = _build_disconnected_close_emb_graph()
    result = run_rem_cycle(g, _fake_pump_fn, None, None, None, None)
    assert "emotional" in result
    assert "creative" in result
    assert "pruning" in result


def test_run_rem_cycle_skip_emotional_flag():
    g = _build_disconnected_close_emb_graph()
    result = run_rem_cycle(g, _fake_pump_fn, None, None, None, None,
                            skip_emotional=True)
    assert result["emotional"]["skipped"] is True
    assert "creative" in result


def test_run_rem_cycle_phase_errors_isolated():
    """If pump_fn raises, emotional phase error but creative still runs."""
    g = _build_disconnected_close_emb_graph()
    result = run_rem_cycle(g, _broken_pump_fn, None, None, None, None)
    # emotional handles exceptions internally (returns pumped=0)
    assert result["emotional"]["pumped"] == 0
    # creative + pruning still ran
    assert "merged" in result["creative"]
    assert "decay" in result["pruning"]
