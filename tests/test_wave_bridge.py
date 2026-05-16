"""WaveBridge (phase signature universal address space) tests.

Cross-subsystem coherence query primitive — phase_memory snapshots + graph
nodes (с phases_at_creation tag) surface together under one query.
"""

from __future__ import annotations

import numpy as np

from core.phase_memory import PhaseMemory
from core.wave_bridge import WaveBridge, query_action_graph, query_phase_memory
from memory.graph import ActionGraph


# ── Base WaveBridge primitive ─────────────────────────────────────────────


def test_init_empty_no_sources():
    bridge = WaveBridge()
    assert bridge.sources() == []
    assert bridge.find_resonant(np.zeros(8)) == []


def test_register_unregister_source():
    bridge = WaveBridge()

    def stub_source(probe, min_sim, top_k):
        return [{"similarity": 0.9, "kind": "stub", "text": "hello"}]

    bridge.register("stub", stub_source)
    assert bridge.sources() == ["stub"]
    bridge.unregister("stub")
    assert bridge.sources() == []


def test_find_resonant_aggregates_across_sources():
    bridge = WaveBridge()

    def src_a(probe, min_sim, top_k):
        return [
            {"similarity": 0.9, "kind": "k1", "text": "from A high"},
            {"similarity": 0.5, "kind": "k1", "text": "from A low"},
        ]

    def src_b(probe, min_sim, top_k):
        return [{"similarity": 0.8, "kind": "k2", "text": "from B"}]

    bridge.register("a", src_a)
    bridge.register("b", src_b)
    items = bridge.find_resonant(np.zeros(8), min_similarity=0.0)
    assert len(items) == 3
    # Sorted desc by similarity
    assert items[0]["similarity"] == 0.9
    assert items[1]["similarity"] == 0.8
    assert items[2]["similarity"] == 0.5
    # Source name injected
    assert items[0]["source"] == "a"
    assert items[1]["source"] == "b"


def test_find_resonant_respects_top_k():
    bridge = WaveBridge()

    def src(probe, min_sim, top_k):
        return [
            {"similarity": s, "kind": "k", "text": f"item-{s}"}
            for s in [0.9, 0.85, 0.8, 0.7, 0.6]
        ]

    bridge.register("src", src)
    items = bridge.find_resonant(np.zeros(8), top_k=2, min_similarity=0.0)
    assert len(items) == 2
    assert items[0]["similarity"] == 0.9
    assert items[1]["similarity"] == 0.85


def test_find_resonant_filter_by_source():
    bridge = WaveBridge()

    def src_a(p, m, t):
        return [{"similarity": 0.9, "kind": "k", "text": "A"}]

    def src_b(p, m, t):
        return [{"similarity": 0.95, "kind": "k", "text": "B"}]

    bridge.register("a", src_a)
    bridge.register("b", src_b)
    items = bridge.find_resonant(np.zeros(8), sources=["a"], min_similarity=0.0)
    assert len(items) == 1
    assert items[0]["text"] == "A"


def test_find_resonant_source_exception_isolated():
    """Faulty source doesn't break overall query."""
    bridge = WaveBridge()

    def bad_source(p, m, t):
        raise RuntimeError("boom")

    def good_source(p, m, t):
        return [{"similarity": 0.8, "kind": "k", "text": "ok"}]

    bridge.register("bad", bad_source)
    bridge.register("good", good_source)
    items = bridge.find_resonant(np.zeros(8), min_similarity=0.0)
    assert len(items) == 1
    assert items[0]["source"] == "good"


def test_find_resonant_empty_probe_returns_empty():
    bridge = WaveBridge()

    def src(p, m, t):
        return [{"similarity": 0.9, "kind": "k", "text": "x"}]

    bridge.register("src", src)
    assert bridge.find_resonant(np.array([])) == []


# ── query_phase_memory adapter ────────────────────────────────────────────


def test_query_phase_memory_finds_resonant_snapshot():
    memory = PhaseMemory(max_size=10)
    phases_a = np.array([0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 0.0])
    phases_b = np.array([3.0, 2.5, 2.0, 1.5, 1.0, 0.5, 0.0, 0.5])
    memory.add(phases_a, ts=1.0, context={"text": "calm wave"})
    memory.add(phases_b, ts=2.0, context={"text": "loud wave"})

    src = query_phase_memory(memory)
    # Probe matches phases_a
    results = src(phases_a, min_similarity=0.9, top_k=5)
    assert len(results) >= 1
    assert results[0]["kind"] == "memory_snapshot"
    assert results[0]["similarity"] >= 0.9
    assert results[0]["text"] == "calm wave"


def test_query_phase_memory_filters_by_min_similarity():
    memory = PhaseMemory(max_size=10)
    memory.add(np.array([0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 0.0]), ts=1.0)
    src = query_phase_memory(memory)
    # Heterogeneous offsets break circular_similarity coherence (V1 math:
    # |⟨e^i·(a-b)⟩| < 1 only when phase differences vary, не uniform shift).
    probe = np.array([2.0, 0.5, 2.5, 1.0, 0.0, 3.0, 0.5, 2.0])
    results = src(probe, min_similarity=0.95, top_k=5)
    assert len(results) == 0


# ── query_action_graph adapter ────────────────────────────────────────────


def test_query_action_graph_skips_untagged_nodes():
    graph = ActionGraph()
    graph.add_node("no tag", node_type="thought")
    src = query_action_graph(graph)
    results = src(np.zeros(8), min_similarity=0.0, top_k=5)
    assert results == []


def test_query_action_graph_finds_tagged_node():
    graph = ActionGraph()
    tag = [0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 0.0]
    graph.add_node(
        "tagged response",
        node_type="baddle_response",
        phases=tag,
    )
    src = query_action_graph(graph)
    results = src(np.asarray(tag, dtype=float), min_similarity=0.9, top_k=5)
    assert len(results) == 1
    assert results[0]["kind"] == "graph_node"
    assert results[0]["text"] == "tagged response"
    assert results[0]["payload"]["node_type"] == "baddle_response"


def test_query_action_graph_excludes_deleted():
    graph = ActionGraph()
    tag = np.linspace(0, np.pi, 8)
    nid = graph.add_node("alive", phases=tag)
    graph.delete_node(nid)
    src = query_action_graph(graph)
    results = src(tag, min_similarity=0.0, top_k=5)
    assert results == []


def test_query_action_graph_shape_mismatch_skipped():
    """Mismatched probe length vs tag length — node silently skipped."""
    graph = ActionGraph()
    graph.add_node("8d tag", phases=np.zeros(8))
    src = query_action_graph(graph)
    results = src(np.zeros(3), min_similarity=0.0, top_k=5)
    assert results == []


# ── graph.add_node phases kwarg ───────────────────────────────────────────


def test_add_node_with_phases_stores_in_extras():
    graph = ActionGraph()
    phases = [0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 0.0]
    nid = graph.add_node("text", phases=phases, phases_ts=42.0)
    node = graph.get_node(nid)
    assert node.extras["phases_at_creation"] == phases
    assert node.extras["phases_ts"] == 42.0


def test_add_node_without_phases_no_tag():
    graph = ActionGraph()
    nid = graph.add_node("text")
    node = graph.get_node(nid)
    assert "phases_at_creation" not in node.extras


# ── Runtime integration ───────────────────────────────────────────────────


def test_runtime_wires_bridge_sources():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    assert "phase_memory" in rt.wave_bridge.sources()
    assert "graph" in rt.wave_bridge.sources()


def test_runtime_find_resonant_returns_list():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    # No tagged content yet — empty result, no exceptions
    results = rt.find_resonant(query_text="привет", min_similarity=0.0, top_k=5)
    assert isinstance(results, list)


def test_auto_stamp_writes_phase_extras():
    """`graph.add_node` auto-stamps substrate context via phase_stamper
    (wired by Runtime). Per § Unifying principle move 2 — by construction,
    не per-call-site tagging."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    # Push something into cortical_text slot so signature non-degenerate
    rt._cortical_channels[0:8] = np.linspace(0.1, 3.0, 8)
    nid = rt.graph.add_node("manual node", node_type="thought")
    node = rt.graph.get_node(nid)
    assert "phases_at_creation" in node.extras
    assert len(node.extras["phases_at_creation"]) == 8
    assert "phases_ts" in node.extras


def test_find_resonant_surfaces_auto_stamped_graph_node():
    """Node auto-stamped at creation → find_resonant surfaces it
    when current phases match."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    # Set substrate's current signature к something distinct
    sig = np.linspace(0.1, 3.0, 8)
    rt._cortical_channels[0:8] = sig

    nid = rt.graph.add_node("important thought", node_type="thought")

    results = rt.find_resonant(top_k=10, min_similarity=0.9)
    graph_hits = [r for r in results if r.get("source") == "graph"]
    assert len(graph_hits) >= 1
    assert any(r["payload"]["node_id"] == nid for r in graph_hits)


def test_runtime_find_resonant_explicit_probe_phases():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    nid = rt.graph.add_node(
        "phase-tagged node",
        phases=np.linspace(0, np.pi, 8),
    )
    # Probe matches tag exactly → similarity = 1.0
    results = rt.find_resonant(
        probe_phases=np.linspace(0, np.pi, 8),
        min_similarity=0.99,
    )
    assert any(r.get("payload", {}).get("node_id") == nid for r in results)


def test_runtime_reset_rewires_bridge_sources():
    """After reset, phase_memory ref swaps — bridge sources still functional."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt.reset()
    # Bridge sources re-registered
    assert "phase_memory" in rt.wave_bridge.sources()
    assert "graph" in rt.wave_bridge.sources()
    # Functional: query через bridge after reset doesn't crash
    results = rt.find_resonant(probe_phases=np.zeros(8), min_similarity=0.0)
    assert isinstance(results, list)
