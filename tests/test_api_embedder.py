"""APIEmbedder — OpenAI-compatible /v1/embeddings backend (mocked, no network)."""
import json
from unittest.mock import patch

import numpy as np

from adapters.text import APIEmbedder
from memory.graph import ActionGraph


class _FakeResp:
    def __init__(self, payload):
        self._b = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _urlopen_returning(payload):
    def _f(req, timeout=None):
        return _FakeResp(payload)
    return _f


def test_encode_parses_and_caches_dim():
    emb = APIEmbedder(model="m")
    payload = {"data": [{"embedding": [0.1, 0.2, 0.3, 0.4]}]}
    with patch("urllib.request.urlopen", _urlopen_returning(payload)):
        v = emb.encode("hi")
    assert v.shape == (4,)
    assert emb._dim == 4  # corrected from the first successful response
    assert np.allclose(v, [0.1, 0.2, 0.3, 0.4])


def test_encode_batch_shape():
    emb = APIEmbedder(model="m")
    payload = {"data": [{"embedding": [1.0, 0.0]}, {"embedding": [0.0, 1.0]}]}
    with patch("urllib.request.urlopen", _urlopen_returning(payload)):
        b = emb.encode_batch(["a", "b"])
    assert b.shape == (2, 2)


def test_graceful_failure_returns_zeros():
    emb = APIEmbedder(model="m", dim=8)

    def _boom(req, timeout=None):
        raise OSError("connection refused")

    with patch("urllib.request.urlopen", _boom):
        v = emb.encode("hi")
    assert v.shape == (8,)
    assert float(np.linalg.norm(v)) == 0.0  # zero vector → no-match, no crash


def test_to_graph_node_stores_embedding():
    emb = APIEmbedder(model="m")
    g = ActionGraph()
    payload = {"data": [{"embedding": [0.5, 0.5]}]}
    with patch("urllib.request.urlopen", _urlopen_returning(payload)):
        nid = emb.to_graph_node(g, "text here", node_type="user_message")
    node = g.get_node(nid)
    assert node is not None
    assert node.text == "text here"
    assert list(node.embedding) == [0.5, 0.5]


def test_encode_caches_repeated_text():
    emb = APIEmbedder(model="m")
    payload = {"data": [{"embedding": [0.1, 0.2, 0.3]}]}
    calls = {"n": 0}

    def _count(req, timeout=None):
        calls["n"] += 1
        return _FakeResp(payload)

    with patch("urllib.request.urlopen", _count):
        a = emb.encode("same text")
        b = emb.encode("same text")          # served from cache → no 2nd request
        emb.encode("other text")             # distinct → 2nd request
    assert calls["n"] == 2
    assert np.allclose(a, b)


def test_failed_encode_not_cached():
    emb = APIEmbedder(model="m", dim=4)

    def _boom(req, timeout=None):
        raise OSError("down")

    with patch("urllib.request.urlopen", _boom):
        v = emb.encode("q")
    assert float(np.linalg.norm(v)) == 0.0
    # a later success for the same text must NOT be shadowed by a cached zero
    payload = {"data": [{"embedding": [1.0, 0.0, 0.0, 0.0]}]}
    with patch("urllib.request.urlopen", lambda req, timeout=None: _FakeResp(payload)):
        v2 = emb.encode("q")
    assert float(np.linalg.norm(v2)) == 1.0
