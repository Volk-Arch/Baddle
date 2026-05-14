"""Collapse / consolidate tests with mocked gateway."""

import numpy as np

from adapters.text import TextEncoder
from core.soul import Substrate
from core.state_vector import StateVector
from memory.graph import ActionGraph
from process.consolidate import collapse, find_clusters


class _FakeGateway:
    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.call_count = 0

    def chat(self, user_message, substrate, state, **kwargs):
        self.call_count += 1
        if not self._responses:
            return ""
        return self._responses.pop(0)


def _make_graph_with_clusters() -> tuple[ActionGraph, TextEncoder]:
    """Helper: 3 close nodes (cats) + 3 close (cars) + 1 distinct."""
    graph = ActionGraph()
    encoder = TextEncoder()
    encoder.to_graph_node(graph, "коты милые")
    encoder.to_graph_node(graph, "кошки прекрасные создания")
    encoder.to_graph_node(graph, "коты домашние животные")
    encoder.to_graph_node(graph, "машины быстрые механизмы")
    encoder.to_graph_node(graph, "автомобили скоростные")
    encoder.to_graph_node(graph, "квантовая механика")  # singleton
    return graph, encoder


def test_find_clusters_empty_graph():
    graph = ActionGraph()
    assert find_clusters(graph) == []


def test_find_clusters_no_embeddings():
    graph = ActionGraph()
    graph.add_node("text without embedding")
    assert find_clusters(graph) == []


def test_find_clusters_detects_groups():
    graph, encoder = _make_graph_with_clusters()
    clusters = find_clusters(graph, threshold=0.4, min_cluster_size=2)
    # Expect at least 1 cluster (cats or cars)
    assert len(clusters) >= 1
    # Each cluster has >= 2 members
    for c in clusters:
        assert len(c) >= 2


def test_find_clusters_high_threshold_no_match():
    graph, encoder = _make_graph_with_clusters()
    # Very high threshold — no pairs reach it (unless identical)
    clusters = find_clusters(graph, threshold=0.999, min_cluster_size=2)
    assert clusters == []


def test_collapse_creates_synthetic_and_archives_cluster():
    graph, encoder = _make_graph_with_clusters()
    initial_count = len(graph.nodes)
    gw = _FakeGateway([
        "обобщение о котах",
        "обобщение о машинах",
    ])
    new_ids = collapse(
        graph, encoder, gw, Substrate.fresh(), StateVector(),
        threshold=0.4, min_cluster_size=2,
    )
    assert len(new_ids) >= 1
    # Synthetic nodes added
    assert len(graph.nodes) > initial_count
    # Synthetic node has correct type
    for nid in new_ids:
        n = graph.get_node(nid)
        assert n.type == "consolidated"
        assert n.topic == "consolidation"
        assert "cluster_ids" in n.extras
        assert n.extras["cluster_size"] >= 2
    # Archived cluster members
    archived_count = sum(1 for n in graph.nodes if n.scope == "archived")
    assert archived_count >= 2


def test_collapse_empty_on_no_clusters():
    graph = ActionGraph()
    encoder = TextEncoder()
    encoder.to_graph_node(graph, "только одна мысль здесь")
    gw = _FakeGateway(["irrelevant"])
    result = collapse(graph, encoder, gw, Substrate.fresh(), StateVector(),
                       threshold=0.85)
    assert result == []
    assert gw.call_count == 0  # no LLM call without clusters


def test_collapse_skips_on_empty_llm_response():
    graph, encoder = _make_graph_with_clusters()
    gw = _FakeGateway([""])  # empty response
    result = collapse(graph, encoder, gw, Substrate.fresh(), StateVector(),
                       threshold=0.4)
    # No synthetic node created if LLM returns empty
    assert all(graph.get_node(nid).text != "" for nid in result)
