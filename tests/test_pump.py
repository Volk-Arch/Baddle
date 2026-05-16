"""Pump (iterative LLM elaboration) tests with mocked gateway."""

from adapters.text import TextEncoder
from core.soul import Substrate
from core.state_vector import StateVector
from memory.graph import ActionGraph
from process.pump import pump_bridge, pump_node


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


# ── pump_bridge (multi-node hidden-axis discovery) ───────────────────────


def test_pump_bridge_invalid_node_returns_error():
    graph = ActionGraph()
    encoder = TextEncoder()
    a = encoder.to_graph_node(graph, "идея A")
    gw = _FakeGateway(["x"])
    assert "error" in pump_bridge(
        graph, encoder, gw, Substrate.fresh(), StateVector(), a, 99,
    )
    assert "error" in pump_bridge(
        graph, encoder, gw, Substrate.fresh(), StateVector(), 99, a,
    )


def test_pump_bridge_creates_bridge_nodes_and_edges():
    graph = ActionGraph()
    encoder = TextEncoder()
    a = encoder.to_graph_node(graph, "иммунная система")
    b = encoder.to_graph_node(graph, "корпоративное банкротство")
    gw = _FakeGateway([
        "защита от угроз\nадаптация\nраспознавание чужого",        # cloud A
        "финансовый крах\nреструктуризация\nпотеря ресурсов",      # cloud B
        "адаптивность под угрозой\nжёсткость структуры\nскорость реакции",
    ])
    result = pump_bridge(
        graph, encoder, gw, Substrate.fresh(), StateVector(), a, b,
        n_bridges=3, verify=False, max_iterations=1,
    )
    assert "error" not in result
    assert len(result["bridge_ids"]) == 3
    assert len(result["bridges"]) == 3
    assert result["iterations"] == 1
    for bid in result["bridge_ids"]:
        n = graph.get_node(bid)
        assert n.type == "bridge"
        assert n.extras["node_a_id"] == a
        assert n.extras["node_b_id"] == b
        assert (bid, a) in graph.get_edges("bridge_for")
        assert (bid, b) in graph.get_edges("bridge_for")
    for br in result["bridges"]:
        assert br["verified"] is False
        assert br["quality"] == br["relevance"]


def test_pump_bridge_sorted_by_quality():
    graph = ActionGraph()
    encoder = TextEncoder()
    a = encoder.to_graph_node(graph, "идея A")
    b = encoder.to_graph_node(graph, "идея B")
    gw = _FakeGateway([
        "ассоциация одна\nассоциация два",
        "ассоциация три\nассоциация четыре",
        "первый мост идея\nвторой мост идея\nтретий мост идея",
    ])
    result = pump_bridge(
        graph, encoder, gw, Substrate.fresh(), StateVector(), a, b,
        verify=False,
    )
    quals = [br["quality"] for br in result["bridges"]]
    assert quals == sorted(quals, reverse=True)


def test_pump_bridge_verify_runs_smartdc():
    """verify=True → each bridge gets a smartdc pass + a quality metric
    (relevance × balance × depth); the dialectic poles land in the graph."""
    graph = ActionGraph()
    encoder = TextEncoder()
    a = encoder.to_graph_node(graph, "иммунная система организма")
    b = encoder.to_graph_node(graph, "корпоративное банкротство фирмы")
    gw = _FakeGateway([
        "защита от угроз\nраспознавание чужого",          # cloud A
        "финансовый крах\nпотеря ресурсов",               # cloud B
        "адаптивность под угрозой\nжёсткость структуры",  # 2 bridges
        # smartdc for bridge 1 — thesis / antithesis / synthesis
        "это верная и глубокая ось связи",
        "это поверхностная натянутая связь",
        "ось работает частично, в меру",
        # smartdc for bridge 2
        "структурная жёсткость вполне реальна",
        "жёсткость это иллюзия наблюдателя со стороны",
        "жёсткость есть, но сильно зависит от контекста",
    ])
    result = pump_bridge(
        graph, encoder, gw, Substrate.fresh(), StateVector(), a, b,
        n_bridges=2, verify=True, max_iterations=1,
    )
    assert "error" not in result
    assert len(result["bridges"]) == 2
    for br in result["bridges"]:
        assert br["verified"] is True
        assert {"quality", "balance", "depth", "lean", "tension"} <= set(br)
        dc = br["smartdc"]
        assert dc is not None
        # smartdc materialised thesis / antithesis / synthesis nodes
        assert graph.get_node(dc["thesis_id"]).type == "thesis"
        assert graph.get_node(dc["antithesis_id"]).type == "antithesis"
        assert graph.get_node(dc["synthesis_id"]).type == "synthesis"


def test_pump_bridge_multi_iteration_accumulates():
    """max_iterations=2 with an unreachable min_good_bridges → both
    iterations run and distinct bridges accumulate across them."""
    graph = ActionGraph()
    encoder = TextEncoder()
    a = encoder.to_graph_node(graph, "идея A")
    b = encoder.to_graph_node(graph, "идея B")
    gw = _FakeGateway([
        "ассоциация альфа\nассоциация бета",          # iter 1 cloud A
        "ассоциация гамма\nассоциация дельта",        # iter 1 cloud B
        "ось первая длинная\nось вторая длинная",     # iter 1 bridges
        "ассоциация эпсилон\nассоциация дзета",       # iter 2 cloud A
        "ассоциация эта\nассоциация тета",            # iter 2 cloud B
        "ось третья длинная\nось четвёртая длинная",  # iter 2 bridges
    ])
    result = pump_bridge(
        graph, encoder, gw, Substrate.fresh(), StateVector(), a, b,
        n_bridges=2, verify=False, max_iterations=2, min_good_bridges=99,
    )
    assert result["iterations"] == 2
    assert len(result["bridges"]) == 4  # 2 + 2 accumulated, all distinct


def test_pump_bridge_no_bridges_returns_error():
    graph = ActionGraph()
    encoder = TextEncoder()
    a = encoder.to_graph_node(graph, "идея A")
    b = encoder.to_graph_node(graph, "идея B")
    gw = _FakeGateway(["assoc one\nassoc two", "assoc three", ""])
    result = pump_bridge(
        graph, encoder, gw, Substrate.fresh(), StateVector(), a, b,
        max_iterations=1,
    )
    assert result["error"] == "no bridges found"


def test_pump_bridge_llm_failure_degrades():
    graph = ActionGraph()
    encoder = TextEncoder()
    a = encoder.to_graph_node(graph, "идея A развёрнутая")
    b = encoder.to_graph_node(graph, "идея B развёрнутая")

    class _FailGW:
        def chat(self, *args, **kwargs):
            raise RuntimeError("down")

    result = pump_bridge(
        graph, encoder, _FailGW(), Substrate.fresh(), StateVector(), a, b,
    )
    assert result["error"] == "no bridges found"
