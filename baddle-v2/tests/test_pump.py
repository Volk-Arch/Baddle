"""Pump (iterative LLM elaboration) tests with mocked gateway."""

from adapters.text import TextEncoder
from core.soul import Substrate
from core.state_vector import StateVector
from memory.graph import ActionGraph
from process.pump import pump_node


class _FakeGateway:
    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.call_count = 0

    def chat(self, user_message, substrate, state, **kwargs):
        self.call_count += 1
        if not self._responses:
            return ""
        return self._responses.pop(0)


def test_pump_empty_graph_returns_empty():
    graph = ActionGraph()
    encoder = TextEncoder()
    gw = _FakeGateway(["irrelevant"])
    result = pump_node(graph, encoder, gw, Substrate.fresh(), StateVector(),
                       seed_node_id=0, depth=3)
    assert result == []
    assert gw.call_count == 0  # bailed out early


def test_pump_invalid_seed_returns_empty():
    graph = ActionGraph()
    encoder = TextEncoder()
    encoder.to_graph_node(graph, "real node")  # id 0
    gw = _FakeGateway(["whatever"])
    result = pump_node(graph, encoder, gw, Substrate.fresh(), StateVector(),
                       seed_node_id=99, depth=3)
    assert result == []


def test_pump_adds_chain_of_nodes():
    graph = ActionGraph()
    encoder = TextEncoder()
    seed_id = encoder.to_graph_node(graph, "семя мысли")
    responses = [
        "развитие первое в полном объеме мысли",
        "развитие второе совершенно иначе расширенное",
        "третий шаг новый смысл и направление совсем другое",
    ]
    gw = _FakeGateway(responses)
    result = pump_node(graph, encoder, gw, Substrate.fresh(), StateVector(),
                       seed_node_id=seed_id, depth=3, redundancy_threshold=0.99)
    assert len(result) == 3
    # Check chain edges
    edges = graph.get_edges("branched_from")
    assert len(edges) == 3
    assert edges[0] == (seed_id, result[0])
    assert edges[1] == (result[0], result[1])


def test_pump_stops_on_empty_response():
    graph = ActionGraph()
    encoder = TextEncoder()
    seed_id = encoder.to_graph_node(graph, "семя")
    gw = _FakeGateway(["первое расширенное развитие", "", "третье"])
    result = pump_node(graph, encoder, gw, Substrate.fresh(), StateVector(),
                       seed_node_id=seed_id, depth=3, redundancy_threshold=0.99)
    assert len(result) == 1  # stopped после empty


def test_pump_stops_on_redundancy():
    """If response too similar к existing, stop."""
    graph = ActionGraph()
    encoder = TextEncoder()
    seed_id = encoder.to_graph_node(graph, "уникальная мысль")
    # First response identical к seed → redundancy gate triggers
    gw = _FakeGateway(["уникальная мысль"])
    result = pump_node(graph, encoder, gw, Substrate.fresh(), StateVector(),
                       seed_node_id=seed_id, depth=3,
                       redundancy_threshold=0.95)
    assert result == []


def test_pump_node_extras_track_chain():
    graph = ActionGraph()
    encoder = TextEncoder()
    seed_id = encoder.to_graph_node(graph, "корневая мысль")
    gw = _FakeGateway(["a deep elaboration", "completely другое follow-up"])
    result = pump_node(graph, encoder, gw, Substrate.fresh(), StateVector(),
                       seed_node_id=seed_id, depth=2, redundancy_threshold=0.99)
    assert len(result) == 2
    n0 = graph.get_node(result[0])
    n1 = graph.get_node(result[1])
    assert n0.extras["seed_node_id"] == seed_id
    assert n0.extras["pump_step"] == 0
    assert n0.extras["parent_id"] == seed_id
    assert n1.extras["pump_step"] == 1
    assert n1.extras["parent_id"] == result[0]
