"""Book ingest — feeding long-form text → substrate semantic memory."""

import pytest

from adapters.text import TextEncoder
from api.app import app
import api.app as api_app
from memory.graph import ActionGraph
from process.book_ingest import ingest_iterable, ingest_text, split_sentences


# ── Sentence splitter ─────────────────────────────────────────────────


def test_split_handles_terminal_punctuation():
    text = "Привет! Как дела? Хорошо. Здорово."
    out = split_sentences(text, min_chars=3)
    assert len(out) == 4
    assert "Привет" in out[0]


def test_split_handles_paragraphs():
    text = "Глава первая.\n\nЭто новый абзац.\n\nИ ещё один."
    out = split_sentences(text, min_chars=5)
    assert len(out) == 3


def test_split_filters_short_fragments():
    text = "Привет! ОК. Длинное предложение здесь."
    out = split_sentences(text, min_chars=15)
    # «Привет!» 7 chars, «ОК» 2 chars — filtered
    assert "Длинное предложение здесь" in out[0]


def test_split_respects_max_sentences():
    text = " ".join([f"Sentence {i} long enough here." for i in range(50)])
    out = split_sentences(text, max_sentences=5)
    assert len(out) == 5


def test_split_collapses_whitespace():
    text = "Hello    world.\nFoo\t\tbar baz."
    out = split_sentences(text, min_chars=5)
    assert "Hello world" in out[0]


# ── ingest_text ───────────────────────────────────────────────────────


def test_ingest_creates_book_text_nodes():
    graph = ActionGraph()
    encoder = TextEncoder()
    text = (
        "Кот сидит на крыше. Он смотрит на луну. "
        "Время идёт медленно. Тишина окружает дом."
    )
    new_ids = ingest_text(graph, encoder, text, source="poem-test")
    assert len(new_ids) == 4
    for i, nid in enumerate(new_ids):
        n = graph.get_node(nid)
        assert n.type == "book_text"
        assert n.topic == "book"
        assert n.extras["source"] == "poem-test"
        assert n.extras["sentence_idx"] == i
        assert n.embedding is not None  # encoded


def test_ingest_respects_max_sentences():
    graph = ActionGraph()
    encoder = TextEncoder()
    text = " ".join([f"Sentence {i} content here." for i in range(30)])
    new_ids = ingest_text(graph, encoder, text, max_sentences=5)
    assert len(new_ids) == 5


def test_ingest_empty_text_returns_empty():
    graph = ActionGraph()
    encoder = TextEncoder()
    assert ingest_text(graph, encoder, "") == []
    assert ingest_text(graph, encoder, "   \n\n   ") == []


def test_ingest_iterable_paragraphs():
    graph = ActionGraph()
    encoder = TextEncoder()
    chunks = ["First paragraph.", "  ", "Second paragraph here."]
    new_ids = ingest_iterable(graph, encoder, chunks)
    # Empty chunk skipped
    assert len(new_ids) == 2


# ── Runtime + API ─────────────────────────────────────────────────────


def test_runtime_ingest_book_marks_origin():
    from api.runtime import Runtime
    rt = Runtime()
    nids = rt.ingest_book("Тест предложение. Второе предложение.", source="test")
    assert len(nids) == 2
    assert rt.state_snapshot()["origin"] == "autonomous"


@pytest.fixture
def client():
    api_app._runtime = None
    with app.test_client() as c:
        yield c
    api_app._runtime = None


def test_api_book_feed_requires_text(client):
    r = client.post("/api/book/feed", json={})
    assert r.status_code == 400


def test_api_book_feed_returns_count(client):
    r = client.post("/api/book/feed", json={
        "text": "Кот сидит на крыше. Он смотрит на луну. Тишина.",
        "source": "test-poem",
    })
    d = r.get_json()
    assert d["ok"] is True
    assert d["count"] >= 2
    assert d["source"] == "test-poem"


def test_api_book_feed_max_sentences_clamp(client):
    """Server clamps к max_sentences param even when text has more."""
    big_text = " ".join([f"Sentence {i} text content." for i in range(50)])
    r = client.post("/api/book/feed", json={
        "text": big_text, "max_sentences": 10,
    })
    d = r.get_json()
    assert d["count"] <= 10
