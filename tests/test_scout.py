"""Scout tests (mocked LLM)."""

import numpy as np

from adapters.text import TextEncoder
from core.soul import Substrate
from core.state_vector import StateVector
from memory.graph import ActionGraph, cosine_similarity
from process.scout import sample_in_embedding_space, scout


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


# ── sample_in_embedding_space (no-LLM cheap brainstorm) ──────────────────


def test_sample_in_embedding_space_returns_up_to_n():
    seed = np.array([1.0, 0.3, 0.5, 0.2, 0.1, 0.4, 0.7, 0.0])
    samples = sample_in_embedding_space(
        seed, n=3, sigma=2.0, novelty_threshold=0.05,
        max_distance_from_seed=0.95, rng=np.random.default_rng(11),
    )
    assert 0 < len(samples) <= 3


def test_sample_in_embedding_space_unit_normalized():
    seed = np.array([0.6, 0.8, 0.1, 0.2, 0.3, 0.0])
    samples = sample_in_embedding_space(
        seed, n=4, sigma=2.0, novelty_threshold=0.05,
        max_distance_from_seed=0.95, rng=np.random.default_rng(5),
    )
    assert len(samples) >= 1
    for s in samples:
        assert abs(float(np.linalg.norm(np.array(s))) - 1.0) < 1e-9


def test_sample_in_embedding_space_stays_near_seed():
    seed = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    samples = sample_in_embedding_space(
        seed, n=5, sigma=2.0, novelty_threshold=0.05,
        max_distance_from_seed=0.5, rng=np.random.default_rng(3),
    )
    assert len(samples) >= 1
    seed_u = seed / np.linalg.norm(seed)
    for s in samples:
        assert 1.0 - cosine_similarity(np.array(s), seed_u) < 0.5


def test_sample_in_embedding_space_accepted_are_mutually_novel():
    seed = np.array([1.0, 0.5, 0.2, 0.1, 0.0, 0.3, 0.0, 0.4])
    samples = sample_in_embedding_space(
        seed, n=4, sigma=3.0, novelty_threshold=0.1,
        max_distance_from_seed=0.95, rng=np.random.default_rng(7),
    )
    for i in range(len(samples)):
        for j in range(i + 1, len(samples)):
            dist = 1.0 - cosine_similarity(
                np.array(samples[i]), np.array(samples[j]),
            )
            assert dist > 0.1


def test_sample_in_embedding_space_rejects_near_existing():
    """max_distance_from_seed < novelty_threshold against the seed itself →
    every in-region candidate fails the novelty gate → empty."""
    seed = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    samples = sample_in_embedding_space(
        seed, n=5, sigma=0.5, novelty_threshold=0.3,
        max_distance_from_seed=0.2, existing_embeddings=[seed],
        rng=np.random.default_rng(1),
    )
    assert samples == []


def test_sample_in_embedding_space_empty_seed_returns_empty():
    assert sample_in_embedding_space(np.array([])) == []


def test_sample_in_embedding_space_zero_seed_returns_empty():
    assert sample_in_embedding_space(np.array([0.0, 0.0, 0.0])) == []


def test_sample_in_embedding_space_deterministic_with_rng():
    seed = np.array([1.0, 0.5, 0.2, 0.0, 0.1])
    a = sample_in_embedding_space(seed, n=3, rng=np.random.default_rng(42))
    b = sample_in_embedding_space(seed, n=3, rng=np.random.default_rng(42))
    assert a == b
