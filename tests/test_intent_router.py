"""Chat intent router — rules-first classification + routing (Phase 3f chunk 3)."""

import pytest

import api.app as api_app
from api.app import app
from api.runtime import Runtime
from memory.workspace import WORKSPACE_SCOPE
from process.intent_router import classify_intent


# ── classify_intent ───────────────────────────────────────────────────────


def test_classify_command_slash_prefix():
    assert classify_intent("/think прямо сейчас") == "command"


def test_classify_command_tool_keyword():
    assert classify_intent("найди в памяти про море") == "command"
    assert classify_intent("напомни мне завтра про встречу") == "command"
    assert classify_intent("разбей эту цель на шаги") == "command"


def test_classify_task():
    assert classify_intent("нужно дописать главу к вечеру") == "task"
    assert classify_intent("хочу сделать отчёт") == "task"
    assert classify_intent("цель: выучить испанский") == "task"


def test_classify_observation():
    assert classify_intent("сегодня я очень устал") == "observation"
    assert classify_intent("чувствую тревогу") == "observation"
    assert classify_intent("нет сил совсем") == "observation"


def test_classify_chat_default():
    assert classify_intent("как у тебя дела?") == "chat"
    assert classify_intent("расскажи историю про кота") == "chat"


def test_classify_empty_is_chat():
    assert classify_intent("") == "chat"
    assert classify_intent("   ") == "chat"
    assert classify_intent(None) == "chat"


def test_classify_command_beats_task():
    # starts with «/» → command, even though it contains a task marker
    assert classify_intent("/нужно сделать это") == "command"


def test_classify_task_beats_observation():
    # «надо » (task) checked before «устал» (observation)
    assert classify_intent("надо отдохнуть, я устал") == "task"


# ── Runtime.route_chat_intent ─────────────────────────────────────────────


def test_route_task_stages_goal_draft():
    rt = Runtime()
    result = rt.route_chat_intent("нужно дописать отчёт")
    assert result["intent"] == "task"
    draft = rt.graph.get_node(result["staged_draft_id"])
    assert draft.scope == WORKSPACE_SCOPE
    assert draft.type == "goal_draft"
    assert draft.extras["draft_reason"] == "intent_router:task"


def test_route_observation_stages_observation_draft():
    rt = Runtime()
    result = rt.route_chat_intent("я совсем вымотан сегодня")
    assert result["intent"] == "observation"
    draft = rt.graph.get_node(result["staged_draft_id"])
    assert draft.scope == WORKSPACE_SCOPE
    assert draft.type == "observation_suggestion"


def test_route_command_picks_tool():
    rt = Runtime()
    result = rt.route_chat_intent("напомни про созвон завтра")
    assert result["intent"] == "command"
    assert result["picked_tool"]["name"] == "schedule_reminder"
    assert "staged_draft_id" not in result


def test_route_chat_no_side_effect():
    from memory.workspace import pending
    rt = Runtime()
    result = rt.route_chat_intent("как дела?")
    assert result == {"intent": "chat"}
    assert pending(rt.graph) == []


# ── /api/chat intent prefilter ────────────────────────────────────────────


@pytest.fixture
def client():
    api_app._runtime = None
    with app.test_client() as c:
        yield c
    api_app._runtime = None


def test_api_chat_includes_intent(client):
    r = client.post("/api/chat", json={"text": "как дела?", "wave_only": True})
    assert r.status_code == 200
    assert r.get_json()["intent"] == "chat"


def test_api_chat_task_stages_draft(client):
    r = client.post("/api/chat", json={
        "text": "нужно подготовить презентацию", "wave_only": True,
    })
    d = r.get_json()
    assert d["intent"] == "task"
    assert isinstance(d["staged_draft_id"], int)
    # the draft surfaces in the workspace pending list (Phase 3d panel)
    pending = client.get("/api/workspace/pending").get_json()["drafts"]
    assert any(p["id"] == d["staged_draft_id"] for p in pending)


def test_api_chat_command_includes_picked_tool(client):
    r = client.post("/api/chat", json={
        "text": "найди в памяти про отпуск", "wave_only": True,
    })
    d = r.get_json()
    assert d["intent"] == "command"
    assert d["picked_tool"]["name"] == "search_memory"
