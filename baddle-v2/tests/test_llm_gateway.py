"""LLM gateway tests — pure builders + mocked API."""

import json
import urllib.request

import numpy as np
import pytest

from adapters.text import TextEncoder
from core.soul import Substrate
from core.state_vector import StateVector
from memory.graph import ActionGraph
from process.llm_gateway import LLMConfig, LLMGateway, build_state_prefix


# ── State prefix builder (pure) ───────────────────────────────────────────


def test_build_state_prefix_includes_named_state():
    substrate = Substrate.fresh()
    state = StateVector()
    prefix = build_state_prefix(state, substrate)
    assert "current state" in prefix


def test_build_state_prefix_includes_balance():
    substrate = Substrate.fresh()
    state = StateVector()
    prefix = build_state_prefix(state, substrate)
    assert "balance" in prefix


def test_build_state_prefix_includes_dominant_axes():
    substrate = Substrate.fresh()
    # Skew gain так чтобы deviation от 0.5 был significant
    substrate.posteriors["gain"].mean = 0.9
    state = StateVector()
    prefix = build_state_prefix(state, substrate)
    assert "gain=0.90" in prefix


def test_build_state_prefix_includes_time_of_day():
    substrate = Substrate.fresh()
    prefix = build_state_prefix(StateVector(), substrate)
    assert "time-of-day" in prefix


def test_build_state_prefix_includes_blend_when_state_skewed():
    """State с deviated axes → mode blender flavor appears in prefix."""
    substrate = Substrate.fresh()
    state = StateVector(
        chem=np.array([0.9, 0.5, 0.5, 0.5, 0.1]),
        aux=np.array([0.5, 0.5, 0.5]),
    )
    prefix = build_state_prefix(state, substrate)
    assert "flavor:" in prefix


# ── LLMConfig ────────────────────────────────────────────────────────────


def test_config_defaults():
    cfg = LLMConfig()
    assert cfg.api_url == "http://localhost:1234"
    assert cfg.api_key == ""
    assert cfg.temperature == 0.7


# ── Mocked API call ──────────────────────────────────────────────────────


class _MockResponse:
    """Mock urlopen response с context manager support."""

    def __init__(self, payload: dict):
        self._data = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self._data


def _install_mock_urlopen(monkeypatch, response_payload: dict, captured: list):
    def fake(req, timeout=None):
        captured.append({
            "url": req.full_url,
            "body": json.loads(req.data.decode("utf-8")),
            "headers": dict(req.headers),
        })
        return _MockResponse(response_payload)

    monkeypatch.setattr(urllib.request, "urlopen", fake)


def test_chat_returns_response_text(monkeypatch):
    captured: list = []
    _install_mock_urlopen(monkeypatch, {
        "choices": [{"message": {"content": "mock reply"}}],
    }, captured)

    gateway = LLMGateway()
    response = gateway.chat("hello", Substrate.fresh(), StateVector())
    assert response == "mock reply"


def test_chat_payload_contains_state_prefix(monkeypatch):
    captured: list = []
    _install_mock_urlopen(monkeypatch, {
        "choices": [{"message": {"content": "ok"}}],
    }, captured)

    gateway = LLMGateway()
    gateway.chat("hi", Substrate.fresh(), StateVector())
    assert len(captured) == 1
    sys_msg = captured[0]["body"]["messages"][0]["content"]
    assert "Substrate:" in sys_msg
    assert "current state" in sys_msg


def test_chat_user_message_in_payload(monkeypatch):
    captured: list = []
    _install_mock_urlopen(monkeypatch, {
        "choices": [{"message": {"content": "ok"}}],
    }, captured)

    gateway = LLMGateway()
    gateway.chat("what is X?", Substrate.fresh(), StateVector())
    user_msg = captured[0]["body"]["messages"][1]
    assert user_msg["role"] == "user"
    assert user_msg["content"] == "what is X?"


def test_chat_with_api_key_sets_auth_header(monkeypatch):
    captured: list = []
    _install_mock_urlopen(monkeypatch, {
        "choices": [{"message": {"content": "ok"}}],
    }, captured)

    gateway = LLMGateway(LLMConfig(api_key="sk-test-123"))
    gateway.chat("hi", Substrate.fresh(), StateVector())
    headers = captured[0]["headers"]
    # urllib uses Title-case header names
    auth_key = next(k for k in headers if k.lower() == "authorization")
    assert headers[auth_key] == "Bearer sk-test-123"


def test_chat_includes_rag_when_graph_provided(monkeypatch):
    captured: list = []
    _install_mock_urlopen(monkeypatch, {
        "choices": [{"message": {"content": "ok"}}],
    }, captured)

    # Pre-populate graph + mock encoder
    graph = ActionGraph()

    class _FakeEncoder:
        def encode(self, text):
            # Match "puppy" closely (dim 1=1.0), other texts further
            if "puppy" in text.lower():
                return np.array([0.0, 1.0])
            return np.array([1.0, 0.0])

    fake_encoder = _FakeEncoder()
    graph.add_node("dogs are great", embedding=[0.1, 0.95])  # close to puppy
    graph.add_node("quantum mechanics", embedding=[0.95, 0.1])

    gateway = LLMGateway()
    gateway.chat(
        "I love my puppy",
        Substrate.fresh(),
        StateVector(),
        graph=graph,
        text_encoder=fake_encoder,  # type: ignore[arg-type]
        rag_top_k=2,
        rag_min_similarity=0.5,
    )
    sys_msg = captured[0]["body"]["messages"][0]["content"]
    assert "Related memory" in sys_msg
    assert "dogs are great" in sys_msg


def test_chat_no_rag_when_graph_missing(monkeypatch):
    captured: list = []
    _install_mock_urlopen(monkeypatch, {
        "choices": [{"message": {"content": "ok"}}],
    }, captured)

    gateway = LLMGateway()
    gateway.chat("hi", Substrate.fresh(), StateVector())
    sys_msg = captured[0]["body"]["messages"][0]["content"]
    assert "Related memory" not in sys_msg


def test_chat_and_record_creates_user_and_response_nodes(monkeypatch):
    captured: list = []
    _install_mock_urlopen(monkeypatch, {
        "choices": [{"message": {"content": "I hear you"}}],
    }, captured)

    encoder = TextEncoder()
    graph = ActionGraph()
    gateway = LLMGateway()

    user_nid, response_nid, response = gateway.chat_and_record(
        "hello there",
        Substrate.fresh(),
        StateVector(),
        graph=graph,
        text_encoder=encoder,
    )
    assert response == "I hear you"
    assert len(graph.nodes) == 2
    assert graph.get_node(user_nid).type == "user_message"
    assert graph.get_node(response_nid).type == "baddle_response"
    assert graph.get_edges("followed_by") == [(user_nid, response_nid)]


def test_api_failure_raises_runtime_error(monkeypatch):
    def fake_urlopen(req, timeout=None):
        import urllib.error
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    gateway = LLMGateway()
    with pytest.raises(RuntimeError, match="LLM API call failed"):
        gateway.chat("hi", Substrate.fresh(), StateVector())
