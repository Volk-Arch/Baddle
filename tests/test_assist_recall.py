"""W14.9 wiring A — /assist/recall endpoint tests.

Explicit user recall (synchronous LTM hit) — единственный case immediate
LTM lookup в day path. Остальные queries идут через add_note_query → ночной
W14.8 processing.
"""
import pytest
from flask import Flask

from src.io.routes import assistant_bp
from src.memory import workspace
from src.memory.graph_logic import _graph


@pytest.fixture
def clean_graph():
    saved_nodes = list(_graph.get("nodes", []))
    saved_edges = dict(_graph.get("edges", {}))
    _graph["nodes"] = []
    _graph["edges"] = {"directed": [], "manual_links": [], "manual_unlinks": []}
    yield
    _graph["nodes"] = saved_nodes
    _graph["edges"] = saved_edges


@pytest.fixture
def client():
    app = Flask(__name__)
    app.register_blueprint(assistant_bp)
    return app.test_client()


def _add_ltm_node(text: str, embedding: list[float]) -> int:
    nodes = _graph["nodes"]
    idx = len(nodes)
    nodes.append({
        "id": idx,
        "text": text,
        "type": "thought",
        "depth": 0,
        "scope": "graph",
        "expires_at": None,
        "confidence": 0.7,
        "embedding": embedding,
        "topic": "test",
    })
    return idx


def _stub_embed(monkeypatch, mapping):
    """Monkeypatch api_get_embedding по словарю substring → embedding."""
    def fake(text: str):
        for key, emb in mapping.items():
            if key in text:
                return emb
        return [0.0, 0.0, 1.0]   # дефолт «не похоже ни на что»
    monkeypatch.setattr("src.llm.api_backend.api_get_embedding", fake)


def test_recall_empty_query_400(client, clean_graph):
    resp = client.post("/assist/recall", json={"q": "  "})
    assert resp.status_code == 400
    assert resp.get_json()["error"] == "q required"


def test_recall_returns_top_k_sorted_by_similarity(client, clean_graph, monkeypatch):
    apple = _add_ltm_node("apple is red fruit", [1.0, 0.0, 0.0])
    banana = _add_ltm_node("banana is yellow", [0.7, 0.7, 0.0])
    _add_ltm_node("car drives on road", [0.0, 0.0, 1.0])
    _stub_embed(monkeypatch, {"fruit": [0.99, 0.05, 0.0]})

    resp = client.post("/assist/recall", json={"q": "fruit lookup", "limit": 2})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    assert data["query"] == "fruit lookup"
    assert len(data["results"]) == 2
    # Order: apple first (highest sim), banana second
    assert data["results"][0]["idx"] == apple
    assert data["results"][1]["idx"] == banana
    # Similarities desc
    assert data["results"][0]["similarity"] >= data["results"][1]["similarity"]


def test_recall_limit_clamped_to_20(client, clean_graph, monkeypatch):
    # 25 LTM нод
    for i in range(25):
        _add_ltm_node(f"node {i}", [1.0 - i * 0.001, 0.0, 0.0])
    _stub_embed(monkeypatch, {"any": [1.0, 0.0, 0.0]})

    resp = client.post("/assist/recall", json={"q": "anything", "limit": 100})
    assert resp.status_code == 200
    assert len(resp.get_json()["results"]) == 20


def test_recall_returns_503_on_embedding_failure(client, clean_graph, monkeypatch):
    _add_ltm_node("ltm", [1.0, 0.0])
    monkeypatch.setattr("src.llm.api_backend.api_get_embedding",
                         lambda t: (_ for _ in ()).throw(RuntimeError("LLM down")))
    resp = client.post("/assist/recall", json={"q": "anything"})
    assert resp.status_code == 503
    assert "embedding" in resp.get_json()["error"]


def test_recall_returns_503_on_empty_embedding(client, clean_graph, monkeypatch):
    _add_ltm_node("ltm", [1.0, 0.0])
    monkeypatch.setattr("src.llm.api_backend.api_get_embedding", lambda t: None)
    resp = client.post("/assist/recall", json={"q": "anything"})
    assert resp.status_code == 503


def test_recall_empty_ltm_returns_empty_results(client, clean_graph, monkeypatch):
    _stub_embed(monkeypatch, {"any": [1.0, 0.0, 0.0]})
    resp = client.post("/assist/recall", json={"q": "anything"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    assert data["results"] == []


def test_recall_attaches_note_query_when_node_id_given(
        client, clean_graph, monkeypatch):
    _add_ltm_node("ltm", [1.0, 0.0])
    target = workspace.record_committed(
        actor="baddle", action_kind="assist_reply", text="some reply")
    _stub_embed(monkeypatch, {"context": [0.5, 0.5]})

    resp = client.post("/assist/recall",
                       json={"q": "context about plan", "node_id": target})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["note_attached"] is True

    # Query прицеплена к target node через add_note_query
    queries = _graph["nodes"][target]["notes"]["queries"]
    assert len(queries) == 1
    assert queries[0]["text"] == "context about plan"
    assert queries[0]["source"] == "explicit_recall"
    assert queries[0]["answered"] is False


def test_recall_skips_note_attach_for_invalid_node_id(
        client, clean_graph, monkeypatch):
    _add_ltm_node("ltm", [1.0, 0.0])
    _stub_embed(monkeypatch, {"any": [1.0, 0.0]})

    resp = client.post("/assist/recall",
                       json={"q": "anything", "node_id": 999})
    assert resp.status_code == 200
    assert resp.get_json()["note_attached"] is False


def test_recall_enriches_results_with_action_kind_and_created_at(
        client, clean_graph, monkeypatch):
    _stub_embed(monkeypatch, {"any": [1.0, 0.0]})
    # Создаём action-ноду через workspace
    workspace.record_committed(
        actor="baddle", action_kind="overnight_insight",
        text="some insight",
    )
    # Вешаем embedding на эту ноду (record_committed не делает auto-emb)
    _graph["nodes"][-1]["embedding"] = [0.99, 0.05]
    _graph["nodes"][-1]["created_at"] = "2026-04-30T12:00:00Z"

    resp = client.post("/assist/recall", json={"q": "anything"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert len(data["results"]) == 1
    res = data["results"][0]
    assert res["action_kind"] == "overnight_insight"
    assert res["created_at"] == "2026-04-30T12:00:00Z"
