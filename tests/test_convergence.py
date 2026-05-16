"""V1 «до сходимости» semantics для scout / pump / collapse."""

import pytest

from adapters.text import TextEncoder
from core.soul import Substrate
from core.state_vector import StateVector
from memory.graph import ActionGraph
from process.consolidate import collapse_until_no_more_clusters
from process.scout import scout_until_no_novelty


class _FakeGateway:
    def __init__(self, responses):
        self._responses = list(responses)
        self.call_count = 0

    def chat(self, user_message, substrate, state, **kwargs):
        self.call_count += 1
        if not self._responses:
            return ""
        return self._responses.pop(0)


# ── scout_until_no_novelty ───────────────────────────────────────────


def test_scout_converge_collects_multiple_novel():
    """Several iterations с distinct novel responses → list of new ids."""
    graph = ActionGraph()
    encoder = TextEncoder()
    encoder.to_graph_node(graph, "коты милые")  # seed

    gw = _FakeGateway([
        "квантовая физика загадочна",
        "мост в утреннем тумане",
        "звуки океана успокаивают",
        "странствие как метафора",
    ])
    new_ids = scout_until_no_novelty(
        graph, encoder, gw, Substrate.fresh(), StateVector(),
        novelty_threshold=0.3, max_iterations=10, max_consecutive_fail=3,
    )
    assert len(new_ids) >= 2
    for nid in new_ids:
        n = graph.get_node(nid)
        assert n.type == "scout_seed"


def test_scout_converge_stops_after_consecutive_fail():
    """3 consecutive non-novel responses (identical к seed) → loop exits."""
    graph = ActionGraph()
    encoder = TextEncoder()
    encoder.to_graph_node(graph, "коты милые")

    # Always returns same text → never novel
    gw = _FakeGateway(["коты милые"] * 20)
    new_ids = scout_until_no_novelty(
        graph, encoder, gw, Substrate.fresh(), StateVector(),
        novelty_threshold=0.5, max_iterations=20, max_consecutive_fail=3,
    )
    assert new_ids == []
    # Should have stopped early — well before 20 attempts
    assert gw.call_count <= 5  # 3 fail + small buffer


def test_scout_converge_caps_at_max_iterations():
    graph = ActionGraph()
    encoder = TextEncoder()
    encoder.to_graph_node(graph, "seed")

    # Always novel responses — capped by max_iterations
    gw = _FakeGateway([f"novel thought {i}" for i in range(100)])
    new_ids = scout_until_no_novelty(
        graph, encoder, gw, Substrate.fresh(), StateVector(),
        novelty_threshold=0.3, max_iterations=5, max_consecutive_fail=10,
    )
    assert len(new_ids) <= 5


# ── collapse_until_no_more_clusters ──────────────────────────────────


def test_collapse_converge_iterates_until_no_clusters():
    """Multiple passes when synthetic nodes themselves cluster."""
    graph = ActionGraph()
    encoder = TextEncoder()

    # Create 2 clusters of similar nodes
    for i in range(3):
        encoder.to_graph_node(graph, f"коты милые маленькие {i}")
    for i in range(3):
        encoder.to_graph_node(graph, f"горы высокие туман {i}")

    gw = _FakeGateway([
        "Котики — мило", "Горы — величественно",  # pass 1
        "обобщение всего",                          # potential pass 2
    ])
    new_ids = collapse_until_no_more_clusters(
        graph, encoder, gw, Substrate.fresh(), StateVector(),
        threshold=0.75, min_cluster_size=2, max_iterations=5,
    )
    # At least 2 synth nodes из two distinct clusters
    assert len(new_ids) >= 2


def test_collapse_converge_empty_graph_returns_empty():
    graph = ActionGraph()
    encoder = TextEncoder()
    gw = _FakeGateway([])
    new_ids = collapse_until_no_more_clusters(
        graph, encoder, gw, Substrate.fresh(), StateVector(),
    )
    assert new_ids == []


def test_collapse_converge_respects_max_iterations():
    graph = ActionGraph()
    encoder = TextEncoder()
    for i in range(4):
        encoder.to_graph_node(graph, f"text {i}")

    gw = _FakeGateway(["synth"] * 20)
    new_ids = collapse_until_no_more_clusters(
        graph, encoder, gw, Substrate.fresh(), StateVector(),
        threshold=0.0,  # everything matches → never empty
        min_cluster_size=2, max_iterations=3,
    )
    # gw was called at most 3 * (potential clusters per pass)
    # При threshold=0.0 single cluster collapses к 1 node, then no more
    # clusters (need ≥2). So <= 3 passes.
    assert gw.call_count <= 10  # generous bound


# ── Runtime + API convergence semantics ───────────────────────────────


def test_runtime_scout_returns_list_now():
    """Runtime.scout() returns list (was Optional[int])."""
    from api.runtime import Runtime
    rt = Runtime()
    rt.llm_gateway = _FakeGateway(["new thought 1", "new thought 2"])
    encoder = rt.text_encoder
    encoder.to_graph_node(rt.graph, "seed pattern")  # required для scout
    result = rt.scout()
    assert isinstance(result, list)


def test_runtime_pump_default_depth_raised():
    """pump() default depth is now 15 (was 3)."""
    import inspect
    from api.runtime import Runtime
    sig = inspect.signature(Runtime.pump)
    depth_param = sig.parameters.get("depth")
    assert depth_param is not None
    assert depth_param.default == 15


def test_runtime_collapse_returns_list():
    """Runtime.collapse() uses convergence loop."""
    from api.runtime import Runtime
    rt = Runtime()
    rt.llm_gateway = _FakeGateway([])  # empty — no clusters anyway
    result = rt.collapse()
    assert isinstance(result, list)


# ── API endpoint shape ────────────────────────────────────────────────


@pytest.fixture
def client():
    from api.app import app
    import api.app as api_app
    api_app._runtime = None
    with app.test_client() as c:
        yield c
    api_app._runtime = None


def test_api_scout_returns_thoughts_list_shape(client):
    """POST /api/scout now returns {ok, new_ids, thoughts, reason} — list shape."""
    r = client.post("/api/scout")
    d = r.get_json()
    assert "ok" in d
    assert "new_ids" in d  # list, may be empty
    assert "thoughts" in d
    assert isinstance(d["new_ids"], list)
    assert isinstance(d["thoughts"], list)
