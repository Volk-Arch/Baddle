"""W16.5 — Outbound LLM refinement tests.

Покрывает:
  - pull_resonance_examples (filter accepted, newest-first, limit)
  - refine_via_llm (mock LLM, prompt построение, fallback на None)
  - log_refinement (jsonl entry)
  - POST /feedback/refine route
"""
from __future__ import annotations

import json

import pytest


@pytest.fixture(autouse=True)
def _setup_paths(monkeypatch, tmp_path):
    """Каждый тест — изолированный analogies_log + refinements_log."""
    log_file = tmp_path / "analogies_log.jsonl"
    refine_file = tmp_path / "feedback_refinements.jsonl"
    monkeypatch.setattr("src.transfer.analogies.ANALOGIES_LOG_FILE", log_file)
    monkeypatch.setattr("src.transfer.refine.REFINEMENTS_LOG_FILE", refine_file)
    # JsonlStore primitive держит свою копию path — патчим оба stores.
    from src.transfer import analogies as _analogies
    from src.transfer import refine as _refine
    monkeypatch.setattr(_analogies._store, "path", log_file)
    monkeypatch.setattr(_refine._refinements_store, "path", refine_file)
    yield {"analogies": log_file, "refinements": refine_file}


def _seed_analogies(path, entries):
    """Записать список entries в analogies_log.jsonl."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


# ── pull_resonance_examples ─────────────────────────────────────────────────

def test_pull_examples_empty_when_no_log(_setup_paths):
    from src.transfer.refine import pull_resonance_examples
    assert pull_resonance_examples() == []


def test_pull_examples_filters_accepted_only(_setup_paths):
    from src.transfer.refine import pull_resonance_examples

    _seed_analogies(_setup_paths["analogies"], [
        {"event": "answer", "ts": 1000, "text": "rejected entry must skip",
         "accepted": False, "target_state_key": "flow"},
        {"event": "answer", "ts": 1100, "text": "accepted answer короткий",
         "accepted": True, "target_state_key": "flow", "resonance": 0.5},
        {"event": "emit", "ts": 1200, "deficit_kind": "empty"},  # not answer
    ])
    out = pull_resonance_examples()
    assert len(out) == 1
    assert out[0]["text"] == "accepted answer короткий"


def test_pull_examples_newest_first(_setup_paths):
    from src.transfer.refine import pull_resonance_examples

    _seed_analogies(_setup_paths["analogies"], [
        {"event": "answer", "ts": 1000, "text": "old accepted answer here",
         "accepted": True},
        {"event": "answer", "ts": 2000, "text": "newer accepted answer text",
         "accepted": True},
        {"event": "answer", "ts": 3000, "text": "newest accepted answer one",
         "accepted": True},
    ])
    out = pull_resonance_examples(limit=2)
    assert len(out) == 2
    # Newest first
    assert "newest" in out[0]["text"]
    assert "newer" in out[1]["text"]


def test_pull_examples_skips_too_short(_setup_paths):
    from src.transfer.refine import pull_resonance_examples

    _seed_analogies(_setup_paths["analogies"], [
        {"event": "answer", "ts": 1000, "text": "ok", "accepted": True},
        {"event": "answer", "ts": 1100, "text": "длинный нормальный ответ",
         "accepted": True},
    ])
    out = pull_resonance_examples()
    assert len(out) == 1
    assert "длинный" in out[0]["text"]


def test_pull_examples_respects_limit(_setup_paths):
    from src.transfer.refine import pull_resonance_examples

    entries = [{"event": "answer", "ts": 1000 + i,
                 "text": f"accepted answer number {i:02d}", "accepted": True}
                for i in range(10)]
    _seed_analogies(_setup_paths["analogies"], entries)
    out = pull_resonance_examples(limit=3)
    assert len(out) == 3


# ── pull_resonance_examples — graph user nodes (TD #2 broader source) ──────


@pytest.fixture
def _clean_graph():
    """Empty graph для isolation graph-based tests."""
    from src.memory.graph_logic import _graph
    saved = list(_graph["nodes"])
    _graph["nodes"] = []
    yield _graph
    _graph["nodes"] = saved


def _seed_user_node(graph, action_kind: str, text: str, ts: float = 1000.0):
    """Append minimal user-action node в _graph["nodes"]."""
    graph["nodes"].append({
        "id": len(graph["nodes"]),
        "type": "action",
        "actor": "user",
        "action_kind": action_kind,
        "text": text,
        "ts": ts,
        "scope": "graph",
    })


def test_pull_examples_includes_user_chat(_setup_paths, _clean_graph):
    """Без analogies — user_chat nodes становятся source."""
    from src.transfer.refine import pull_resonance_examples
    _seed_user_node(_clean_graph, "user_chat",
                     "это что я написал в чате — мой стиль", ts=1000)
    out = pull_resonance_examples()
    assert len(out) == 1
    assert out[0]["source"] == "user_chat"
    assert "стиль" in out[0]["text"]


def test_pull_examples_analogies_have_priority(_setup_paths, _clean_graph):
    """Accepted analogy answer first, graph nodes — после."""
    from src.transfer.refine import pull_resonance_examples
    _seed_analogies(_setup_paths["analogies"], [
        {"event": "answer", "ts": 1500, "text": "analogy resonant answer text",
         "accepted": True, "target_state_key": "flow"},
    ])
    _seed_user_node(_clean_graph, "user_chat",
                     "более новое chat сообщение от юзера", ts=2000)
    out = pull_resonance_examples()
    assert len(out) == 2
    assert out[0]["source"] == "analogy_answer"
    assert out[1]["source"] == "user_chat"


def test_pull_examples_dedup_across_sources(_setup_paths, _clean_graph):
    """Same text в analogies + graph → один entry."""
    from src.transfer.refine import pull_resonance_examples
    same_text = "общий текст что был и в analogy и в чате"
    _seed_analogies(_setup_paths["analogies"], [
        {"event": "answer", "ts": 1500, "text": same_text, "accepted": True},
    ])
    _seed_user_node(_clean_graph, "user_chat", same_text, ts=2000)
    out = pull_resonance_examples()
    assert len(out) == 1
    assert out[0]["source"] == "analogy_answer"  # source 1 wins


def test_pull_examples_skips_baddle_actor(_setup_paths, _clean_graph):
    """actor='baddle' nodes не попадают в pool (style sample = user only)."""
    from src.transfer.refine import pull_resonance_examples
    _clean_graph["nodes"].append({
        "id": 0, "type": "action", "actor": "baddle",
        "action_kind": "user_chat",  # umбрelла kind; actor filter still applies
        "text": "это говорит baddle, не юзер", "ts": 1000, "scope": "graph",
    })
    out = pull_resonance_examples()
    assert out == []


def test_pull_examples_skips_non_text_kinds(_setup_paths, _clean_graph):
    """user_activity_start / user_goal_create_* — не в _USER_TEXT_KINDS."""
    from src.transfer.refine import pull_resonance_examples
    _seed_user_node(_clean_graph, "user_activity_start", "длинное name активности")
    _seed_user_node(_clean_graph, "user_goal_create_keep",
                     "создал goal с длинным описанием")
    out = pull_resonance_examples()
    assert out == []


def test_pull_examples_graph_skips_too_short(_setup_paths, _clean_graph):
    from src.transfer.refine import pull_resonance_examples
    _seed_user_node(_clean_graph, "user_chat", "ok")  # < MIN
    _seed_user_node(_clean_graph, "user_chat", "достаточно длинное сообщение")
    out = pull_resonance_examples()
    assert len(out) == 1
    assert "длинное" in out[0]["text"]


# ── refine_via_llm (mock) ────────────────────────────────────────────────

def test_refine_calls_llm_and_returns(monkeypatch, _setup_paths):
    from src.transfer.refine import refine_via_llm

    captured = {}
    def fake_generate(messages, **kwargs):
        captured["messages"] = messages
        return ("Перефразированный текст в стиле юзера.", {})

    monkeypatch.setattr("src.memory.graph_logic._graph_generate", fake_generate)
    examples = [{"text": "пример стиля юзера"}]
    out = refine_via_llm("Оригинальный длинный ответ", examples=examples)
    assert out == "Перефразированный текст в стиле юзера."
    # System + user messages built
    assert len(captured["messages"]) == 2
    assert captured["messages"][0]["role"] == "system"
    assert "юзера" in captured["messages"][0]["content"]


def test_refine_returns_none_on_empty_original(_setup_paths):
    from src.transfer.refine import refine_via_llm
    assert refine_via_llm("") is None
    assert refine_via_llm("   ") is None


def test_refine_returns_none_on_llm_failure(monkeypatch, _setup_paths):
    from src.transfer.refine import refine_via_llm

    def fake_generate(messages, **kwargs):
        raise RuntimeError("LLM offline")

    monkeypatch.setattr("src.memory.graph_logic._graph_generate", fake_generate)
    out = refine_via_llm("Some original text", examples=[])
    assert out is None


def test_refine_returns_none_on_empty_llm_output(monkeypatch, _setup_paths):
    from src.transfer.refine import refine_via_llm

    monkeypatch.setattr("src.memory.graph_logic._graph_generate",
                        lambda m, **kw: ("", {}))
    out = refine_via_llm("Some text", examples=[])
    assert out is None


def test_refine_works_with_no_examples(monkeypatch, _setup_paths):
    """Generic fallback когда examples=[] — просто заполняем prompt без few-shot."""
    from src.transfer.refine import refine_via_llm

    def fake_generate(messages, **kwargs):
        return ("Generic rewrite.", {})

    monkeypatch.setattr("src.memory.graph_logic._graph_generate", fake_generate)
    out = refine_via_llm("Original text", examples=[])
    assert out == "Generic rewrite."


# ── log_refinement ─────────────────────────────────────────────────────────

def test_log_refinement_appends_jsonl(_setup_paths):
    from src.transfer.refine import log_refinement

    log_refinement("orig text", "refined text", examples=[{"text": "ex"}],
                    lang="ru")
    log_refinement("another orig", None, examples=[], lang="en")

    log_file = _setup_paths["refinements"]
    assert log_file.exists()
    lines = log_file.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 2

    e1 = json.loads(lines[0])
    assert e1["original"] == "orig text"
    assert e1["refined"] == "refined text"
    assert e1["ok"] is True
    assert e1["examples_used"] == 1

    e2 = json.loads(lines[1])
    assert e2["ok"] is False
    assert e2["lang"] == "en"


# ── Route /feedback/refine ─────────────────────────────────────────────────

@pytest.fixture
def client(_setup_paths):
    from ui import app
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_route_validates_missing_original(client, _setup_paths):
    r = client.post("/feedback/refine", json={"lang": "ru"})
    assert r.status_code == 400
    assert r.get_json()["ok"] is False


def test_route_returns_503_on_llm_failure(client, monkeypatch, _setup_paths):
    monkeypatch.setattr("src.transfer.refine.refine_via_llm",
                        lambda original, examples=None, lang="ru": None)
    r = client.post("/feedback/refine",
                     json={"original": "some assistant text", "lang": "ru"})
    assert r.status_code == 503
    body = r.get_json()
    assert body["ok"] is False
    assert "examples_used" in body


def test_route_returns_refined_on_success(client, monkeypatch, _setup_paths):
    monkeypatch.setattr("src.transfer.refine.refine_via_llm",
                        lambda original, examples=None, lang="ru": "REFINED OUTPUT")
    r = client.post("/feedback/refine",
                     json={"original": "original text", "lang": "ru"})
    assert r.status_code == 200
    body = r.get_json()
    assert body["ok"] is True
    assert body["refined"] == "REFINED OUTPUT"


def test_route_logs_refinement(client, monkeypatch, _setup_paths):
    monkeypatch.setattr("src.transfer.refine.refine_via_llm",
                        lambda original, examples=None, lang="ru": "OUT")
    client.post("/feedback/refine",
                json={"original": "test orig", "lang": "ru"})
    log_file = _setup_paths["refinements"]
    assert log_file.exists()
    lines = log_file.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) >= 1
