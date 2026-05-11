"""Scout tests (mocked LLM)."""

import numpy as np

from adapters.text import TextEncoder
from core.soul import Substrate
from core.state_vector import StateVector
from memory.graph import ActionGraph
from process.scout import scout


class _FakeGateway:
    """Mock LLMGateway. Returns canned responses."""

    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.call_count = 0

    def chat(self, user_message, substrate, state, **kwargs):
        self.call_count += 1
        if not self._responses:
            return ""
        return self._responses.pop(0)


def test_scout_empty_graph_returns_none():
    graph = ActionGraph()
    encoder = TextEncoder()  # лazy load — model only if encode called
    gw = _FakeGateway(["irrelevant"])
    result = scout(graph, encoder, gw, Substrate.fresh(), StateVector())
    assert result is None
    assert gw.call_count == 0  # bailed out before LLM


def test_scout_adds_node_when_novel():
    """С low novelty threshold, мock response добавляется к graph."""
    graph = ActionGraph()
    encoder = TextEncoder()
    encoder.to_graph_node(graph, "коты милые")  # seed (real embedding)

    gw = _FakeGateway(["квантовая физика загадочна"])  # far semantically
    result = scout(
        graph, encoder, gw, Substrate.fresh(), StateVector(),
        novelty_threshold=0.3,
    )
    assert result is not None
    n = graph.get_node(result)
    assert n.type == "scout_seed"
    assert n.topic == "scout"
    assert "novelty" in n.extras
    assert n.extras["novelty"] >= 0.3


def test_scout_skips_when_not_novel_enough():
    """Identical text — novelty 0 < threshold → no node added."""
    graph = ActionGraph()
    encoder = TextEncoder()
    encoder.to_graph_node(graph, "коты милые")
    initial_count = len(graph.nodes)

    gw = _FakeGateway(["коты милые"] * 3)  # identical → novelty 0
    result = scout(
        graph, encoder, gw, Substrate.fresh(), StateVector(),
        novelty_threshold=0.5,
        n_attempts=3,
    )
    assert result is None
    assert gw.call_count == 3
    assert len(graph.nodes) == initial_count


def test_scout_skips_empty_response():
    graph = ActionGraph()
    encoder = TextEncoder()
    encoder.to_graph_node(graph, "что-то")
    gw = _FakeGateway(["", "", ""])
    result = scout(graph, encoder, gw, Substrate.fresh(), StateVector(), n_attempts=3)
    assert result is None


def test_scout_skips_on_llm_error():
    graph = ActionGraph()
    encoder = TextEncoder()
    encoder.to_graph_node(graph, "something")

    class FailingGW:
        def chat(self, *a, **kw):
            raise RuntimeError("LLM down")

    result = scout(graph, encoder, FailingGW(), Substrate.fresh(), StateVector(),
                   n_attempts=2)
    assert result is None
