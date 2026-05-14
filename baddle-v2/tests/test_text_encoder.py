"""Text encoder adapter tests."""

import numpy as np
import pytest

from adapters.text import DEFAULT_MODEL, TextEncoder
from memory.graph import ActionGraph


@pytest.fixture(scope="module")
def encoder() -> TextEncoder:
    return TextEncoder()


def test_default_model_name():
    enc = TextEncoder()
    assert enc.model_name == DEFAULT_MODEL


def test_model_cache_shared_across_instances():
    """Class-level cache: all TextEncoder с same model_name share one model."""
    enc1 = TextEncoder()
    enc2 = TextEncoder()
    assert enc1._model is enc2._model  # same object reference


def test_encode_returns_fixed_shape(encoder: TextEncoder):
    emb = encoder.encode("hello world")
    assert emb.ndim == 1
    assert emb.shape[0] > 0  # MiniLM-L6-v2 = 384


def test_encode_deterministic(encoder: TextEncoder):
    emb1 = encoder.encode("hello world")
    emb2 = encoder.encode("hello world")
    np.testing.assert_allclose(emb1, emb2)


def test_encode_different_texts_different_embeddings(encoder: TextEncoder):
    emb1 = encoder.encode("hello world")
    emb2 = encoder.encode("completely different topic")
    cos = float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2)))
    assert cos < 0.99


def test_encode_similar_texts_higher_similarity(encoder: TextEncoder):
    emb_a = encoder.encode("dogs are great pets")
    emb_b = encoder.encode("puppies make wonderful companions")
    emb_c = encoder.encode("quantum mechanics is hard")

    cos_ab = float(np.dot(emb_a, emb_b) / (np.linalg.norm(emb_a) * np.linalg.norm(emb_b)))
    cos_ac = float(np.dot(emb_a, emb_c) / (np.linalg.norm(emb_a) * np.linalg.norm(emb_c)))

    assert cos_ab > cos_ac, f"pet pair {cos_ab:.3f} not > pet/quantum {cos_ac:.3f}"


def test_encode_batch_shape(encoder: TextEncoder):
    embs = encoder.encode_batch(["one", "two", "three"])
    assert embs.shape[0] == 3
    assert embs.shape[1] > 0


def test_to_graph_node_populates_graph(encoder: TextEncoder):
    graph = ActionGraph()
    nid = encoder.to_graph_node(graph, "test message")
    n = graph.get_node(nid)
    assert n is not None
    assert n.text == "test message"
    assert n.type == "user_message"
    assert n.topic == "chat"
    assert n.embedding is not None
    assert len(n.embedding) > 0


def test_graph_retrieve_after_encoding(encoder: TextEncoder):
    """E2E: encode multiple texts, retrieve query → semantic neighbors first."""
    graph = ActionGraph()
    encoder.to_graph_node(graph, "dogs are great pets")
    encoder.to_graph_node(graph, "puppies make wonderful companions")
    encoder.to_graph_node(graph, "quantum mechanics is hard")

    query_emb = encoder.encode("I love my puppy")
    results = graph.retrieve_similar(query_emb, top_k=3, min_similarity=0.0)

    # Pet entries (0, 1) выше quantum (2)
    assert results[0][0] in (0, 1)
    assert results[1][0] in (0, 1)
    assert results[2][0] == 2


def test_to_graph_node_with_extras(encoder: TextEncoder):
    graph = ActionGraph()
    nid = encoder.to_graph_node(
        graph, "test", node_type="action",
        extras={"actor": "user", "channel": "chat"},
    )
    n = graph.get_node(nid)
    assert n.extras["actor"] == "user"
    assert n.extras["channel"] == "chat"
