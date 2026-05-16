"""Chat session threading (Phase 3d chunk 2).

Runtime._active_sessions + history helpers + chat() session params +
LLMGateway history wiring + /api/chat session round-trip.
"""

import json
import urllib.request

import pytest

import api.app as api_app
from api.app import app
from api.runtime import Runtime
from core.soul import Substrate
from core.state_vector import StateVector
from process.llm_gateway import LLMGateway


# ── build_chat_history (moved к process.chat_session 2026-05-15 audit B) ─


def test_active_sessions_initialized_empty():
    assert Runtime()._active_sessions == {}


def test_build_chat_history_maps_roles():
    from process.chat_session import build_chat_history
    rt = Runtime()
    u = rt.graph.add_node("привет", node_type="user_message")
    r = rt.graph.add_node("отвечаю", node_type="baddle_response")
    history = build_chat_history(rt, [u, r])
    assert history == [
        {"role": "user", "content": "привет"},
        {"role": "assistant", "content": "отвечаю"},
    ]


def test_build_chat_history_maps_wave_response_to_assistant():
    from process.chat_session import build_chat_history
    rt = Runtime()
    w = rt.graph.add_node("волновой отклик", node_type="wave_response")
    assert build_chat_history(rt, [w]) == [
        {"role": "assistant", "content": "волновой отклик"},
    ]


def test_build_chat_history_skips_deleted():
    from process.chat_session import build_chat_history
    rt = Runtime()
    u = rt.graph.add_node("kept", node_type="user_message")
    d = rt.graph.add_node("gone", node_type="user_message")
    rt.graph.delete_node(d)
    assert build_chat_history(rt, [u, d]) == [
        {"role": "user", "content": "kept"},
    ]


def test_build_chat_history_skips_unknown_types_and_missing():
    from process.chat_session import build_chat_history
    rt = Runtime()
    u = rt.graph.add_node("real turn", node_type="user_message")
    t = rt.graph.add_node("a thought", node_type="thought")
    history = build_chat_history(rt, [u, t, 9999])
    assert history == [{"role": "user", "content": "real turn"}]


def test_build_chat_history_window_caps_at_max_nodes():
    from process.chat_session import build_chat_history
    rt = Runtime()
    ids = [
        rt.graph.add_node(f"msg {i}", node_type="user_message")
        for i in range(30)
    ]
    history = build_chat_history(rt, ids, max_nodes=20)
    assert len(history) == 20
    assert history[0]["content"] == "msg 10"  # oldest 10 dropped
    assert history[-1]["content"] == "msg 29"


# ── session_history ──────────────────────────────────────────────────────


def test_session_history_empty_without_session_id():
    from process.chat_session import session_history
    assert session_history(Runtime(), None, [1, 2, 3]) == []


def test_session_history_seeds_from_prev_indices():
    from process.chat_session import session_history
    rt = Runtime()
    u = rt.graph.add_node("прошлый вопрос", node_type="user_message")
    r = rt.graph.add_node("прошлый ответ", node_type="baddle_response")
    history = session_history(rt, "sess-1", [u, r])
    assert history == [
        {"role": "user", "content": "прошлый вопрос"},
        {"role": "assistant", "content": "прошлый ответ"},
    ]
    # Seeded into the live session index
    assert rt._active_sessions["sess-1"] == [u, r]


def test_session_history_does_not_reseed_existing_session():
    from process.chat_session import session_history
    rt = Runtime()
    rt._active_sessions["sess-1"] = [42]
    rt.graph.add_node("ignored", node_type="user_message")  # id 0
    session_history(rt, "sess-1", [0])  # prev_indices ignored
    assert rt._active_sessions["sess-1"] == [42]


def test_session_history_tolerates_bad_prev_indices():
    from process.chat_session import session_history
    rt = Runtime()
    # Non-int-able values must not crash the seeding
    assert session_history(rt, "sess-1", ["bad", None]) == []


# ── session_indices + record_session_turn ────────────────────────────────


def test_session_indices_returns_copy():
    rt = Runtime()
    rt._active_sessions["s"] = [1, 2]
    out = rt.session_indices("s")
    assert out == [1, 2]
    out.append(99)
    assert rt._active_sessions["s"] == [1, 2]  # caller mutation isolated


def test_session_indices_unknown_session_empty():
    assert Runtime().session_indices("nope") == []


def test_record_session_turn_appends_ids():
    from process.chat_session import record_session_turn
    rt = Runtime()
    record_session_turn(rt, "s", 3, 4)
    record_session_turn(rt, "s", 5, 6)
    assert rt._active_sessions["s"] == [3, 4, 5, 6]


def test_record_session_turn_noop_without_session_id():
    from process.chat_session import record_session_turn
    rt = Runtime()
    record_session_turn(rt, None, 1, 2)
    assert rt._active_sessions == {}


def test_record_session_turn_skips_negative_response_id():
    from process.chat_session import record_session_turn
    rt = Runtime()
    record_session_turn(rt, "s", 7, -1)  # wave-walk: no response node
    assert rt._active_sessions["s"] == [7]


# ── chat() session tracking (wave-only — no LLM) ──────────────────────────


def test_chat_wave_only_records_session_turn():
    rt = Runtime()
    rt.chat("первое сообщение", wave_only=True, session_id="s1")
    indices = rt._active_sessions["s1"]
    # Symmetric с LLM-mode (chunk A — chat-thread bubble layout): wave-only
    # path now persists wave_response node alongside the user_message so chat-
    # thread surface'ит обе стороны диалога одинаково.
    assert len(indices) == 2
    assert rt.graph.get_node(indices[0]).type == "user_message"
    assert rt.graph.get_node(indices[1]).type == "wave_response"


def test_chat_wave_only_accumulates_across_turns():
    rt = Runtime()
    rt.chat("turn one", wave_only=True, session_id="s1")
    rt.chat("turn two", wave_only=True, session_id="s1")
    indices = rt._active_sessions["s1"]
    # 2 turns × 2 nodes (user + response) = 4 — symmetric persistence.
    assert len(indices) == 4
    types = [rt.graph.get_node(i).type for i in indices]
    assert types == [
        "user_message", "wave_response", "user_message", "wave_response",
    ]
    user_texts = [
        rt.graph.get_node(i).text
        for i in indices
        if rt.graph.get_node(i).type == "user_message"
    ]
    assert user_texts == ["turn one", "turn two"]


def test_chat_without_session_id_no_tracking():
    rt = Runtime()
    rt.chat("untracked", wave_only=True)
    assert rt._active_sessions == {}


def test_chat_separate_sessions_isolated():
    rt = Runtime()
    rt.chat("alice msg", wave_only=True, session_id="alice")
    rt.chat("bob msg", wave_only=True, session_id="bob")
    # Each session: user + wave_response = 2.
    assert len(rt._active_sessions["alice"]) == 2
    assert len(rt._active_sessions["bob"]) == 2


def test_reset_clears_active_sessions():
    rt = Runtime()
    rt.chat("msg", wave_only=True, session_id="s1")
    assert rt._active_sessions
    rt.reset()
    assert rt._active_sessions == {}


# ── LLMGateway history wiring (mocked API) ────────────────────────────────


class _MockResponse:
    def __init__(self, payload: dict):
        self._data = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self._data


def _install_mock_urlopen(monkeypatch, captured: list):
    def fake(req, timeout=None):
        captured.append({"body": json.loads(req.data.decode("utf-8"))})
        return _MockResponse({"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(urllib.request, "urlopen", fake)


def test_chat_history_inserted_between_system_and_user(monkeypatch):
    captured: list = []
    _install_mock_urlopen(monkeypatch, captured)
    history = [
        {"role": "user", "content": "prior question"},
        {"role": "assistant", "content": "prior answer"},
    ]
    LLMGateway().chat(
        "current question", Substrate.fresh(), StateVector(), history=history,
    )
    messages = captured[0]["body"]["messages"]
    assert messages[0]["role"] == "system"
    assert messages[1] == {"role": "user", "content": "prior question"}
    assert messages[2] == {"role": "assistant", "content": "prior answer"}
    assert messages[3] == {"role": "user", "content": "current question"}


def test_chat_no_history_keeps_two_message_shape(monkeypatch):
    captured: list = []
    _install_mock_urlopen(monkeypatch, captured)
    LLMGateway().chat("hi", Substrate.fresh(), StateVector())
    messages = captured[0]["body"]["messages"]
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1] == {"role": "user", "content": "hi"}


def test_chat_and_record_passes_history_through(monkeypatch):
    captured: list = []
    _install_mock_urlopen(monkeypatch, captured)
    from adapters.text import TextEncoder
    from memory.graph import ActionGraph

    history = [{"role": "user", "content": "earlier"}]
    LLMGateway().chat_and_record(
        "now", Substrate.fresh(), StateVector(),
        graph=ActionGraph(), text_encoder=TextEncoder(), history=history,
    )
    messages = captured[0]["body"]["messages"]
    assert {"role": "user", "content": "earlier"} in messages


# ── /api/chat session round-trip (wave-only — no LLM) ─────────────────────


@pytest.fixture
def client():
    api_app._runtime = None
    with app.test_client() as c:
        yield c
    api_app._runtime = None


def test_api_chat_session_id_returns_indices(client):
    r = client.post("/api/chat", json={
        "text": "сообщение в сессии", "wave_only": True, "session_id": "s1",
    })
    assert r.status_code == 200
    d = r.get_json()
    assert d["session_id"] == "s1"
    assert isinstance(d["session_indices"], list)
    # Symmetric chat persistence (chunk A): user_message + wave_response.
    assert len(d["session_indices"]) == 2


def test_api_chat_no_session_id_omits_session_keys(client):
    r = client.post("/api/chat", json={"text": "no session", "wave_only": True})
    d = r.get_json()
    assert "session_id" not in d
    assert "session_indices" not in d


def test_api_chat_accumulates_indices_across_calls(client):
    client.post("/api/chat", json={
        "text": "turn 1", "wave_only": True, "session_id": "s1",
    })
    r = client.post("/api/chat", json={
        "text": "turn 2", "wave_only": True, "session_id": "s1",
    })
    # 2 turns × 2 nodes each = 4.
    assert len(r.get_json()["session_indices"]) == 4


def test_api_chat_resume_with_prev_session_indices(client):
    # Session 1 — capture the indices
    first = client.post("/api/chat", json={
        "text": "до перезапуска", "wave_only": True, "session_id": "s1",
    }).get_json()
    prev = first["session_indices"]
    # Simulate a fresh server: drop the runtime, resume via prev indices
    api_app._runtime = None
    r = client.post("/api/chat", json={
        "text": "после перезапуска", "wave_only": True,
        "session_id": "s1", "prev_session_indices": prev,
    })
    indices = r.get_json()["session_indices"]
    # Seeded from prev (2) + the new turn (2 — user + wave_response).
    assert indices[: len(prev)] == prev
    assert len(indices) == len(prev) + 2


def test_api_chat_ignores_non_list_prev_indices(client):
    r = client.post("/api/chat", json={
        "text": "bad prev", "wave_only": True,
        "session_id": "s1", "prev_session_indices": "garbage",
    })
    assert r.status_code == 200
    # user + wave_response.
    assert len(r.get_json()["session_indices"]) == 2
