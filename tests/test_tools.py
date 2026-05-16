"""Tool catalog — declarative descriptors + rules-first picker (Phase 3f chunk 2)."""

import pytest

import api.app as api_app
from api.app import app
from process.tools import CATALOG, get_tool, list_tools, pick_tool


# ── catalog ───────────────────────────────────────────────────────────────


def test_list_tools_covers_catalog():
    tools = list_tools()
    assert len(tools) == len(CATALOG)
    assert {t["name"] for t in tools} == {t.name for t in CATALOG}


def test_tool_to_dict_shape():
    d = get_tool("search_memory").to_dict()
    assert set(d.keys()) == {
        "name", "label", "description", "keywords", "handler", "cost",
    }
    assert set(d["cost"].keys()) == {"v", "u"}


def test_get_tool_by_name():
    assert get_tool("think").name == "think"


def test_get_tool_unknown_returns_none():
    assert get_tool("nonexistent") is None


# ── pick_tool ─────────────────────────────────────────────────────────────


def test_pick_tool_matches_keyword():
    assert pick_tool("найди в памяти про море").name == "search_memory"
    assert pick_tool("разбей эту цель на шаги").name == "decompose_goal"
    assert pick_tool("напомни мне завтра").name == "schedule_reminder"
    assert pick_tool("подумай над этим глубже").name == "think"


def test_pick_tool_no_match_returns_none():
    assert pick_tool("просто болтаю ни о чём") is None


def test_pick_tool_empty_text_returns_none():
    assert pick_tool("") is None
    assert pick_tool(None) is None


def test_pick_tool_highest_score_wins():
    # Two "think" keywords vs one "search" keyword → think wins
    picked = pick_tool("подумай и обдумай, а потом найди ответ")
    assert picked.name == "think"


def test_pick_tool_case_insensitive():
    assert pick_tool("НАЙДИ В ПАМЯТИ").name == "search_memory"


# ── API ───────────────────────────────────────────────────────────────────


@pytest.fixture
def client():
    api_app._runtime = None
    with app.test_client() as c:
        yield c
    api_app._runtime = None


def test_api_tools_list(client):
    d = client.get("/api/tools").get_json()
    assert len(d["tools"]) == len(CATALOG)
    assert all("keywords" in t for t in d["tools"])


def test_api_tools_pick_matches(client):
    r = client.post("/api/tools/pick", json={"text": "напомни про встречу"})
    assert r.status_code == 200
    assert r.get_json()["picked"]["name"] == "schedule_reminder"


def test_api_tools_pick_no_match_returns_null(client):
    r = client.post("/api/tools/pick", json={"text": "ничего особенного"})
    assert r.get_json()["picked"] is None


def test_api_tools_pick_requires_text(client):
    assert client.post("/api/tools/pick", json={}).status_code == 400
