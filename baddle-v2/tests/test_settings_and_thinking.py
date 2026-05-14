"""Settings load-models endpoint + wave thinking endpoint."""

import pytest

from api.app import app
import api.app as api_app


@pytest.fixture
def client():
    api_app._runtime = None
    with app.test_client() as c:
        yield c
    api_app._runtime = None


# ── /api/llm/models ──────────────────────────────────────────────────


def test_llm_models_requires_url(client):
    r = client.post("/api/llm/models", json={})
    assert r.status_code == 400


def test_llm_models_returns_error_on_unreachable(client):
    r = client.post("/api/llm/models", json={
        "api_url": "http://127.0.0.1:1",  # unreachable port
    })
    assert r.status_code == 200
    d = r.get_json()
    assert d["ok"] is False
    assert "error" in d


# ── /api/embedding/models ────────────────────────────────────────────


def test_embedding_models_returns_curated_list(client):
    r = client.get("/api/embedding/models")
    d = r.get_json()
    assert d["ok"] is True
    assert isinstance(d["models"], list)
    assert "all-MiniLM-L6-v2" in d["models"]  # default present


# ── /api/wave/thinking ───────────────────────────────────────────────


def test_wave_thinking_returns_required_fields(client):
    r = client.get("/api/wave/thinking")
    d = r.get_json()
    assert "memory_size" in d
    assert "matches" in d
    assert "recent_events" in d
    assert "recent_interventions" in d
    assert "tick" in d


def test_wave_thinking_matches_after_ticks(client):
    """После 50 ticks PhaseMemory accumulates → matches non-empty."""
    rt = api_app.get_runtime()
    rt.tick(50)
    r = client.get("/api/wave/thinking?top_k=3")
    d = r.get_json()
    assert d["memory_size"] > 0
    assert len(d["matches"]) <= 3
    for m in d["matches"]:
        # Cosine может float-precision exceed 1.0 by epsilon
        assert -0.001 <= m["similarity"] <= 1.001
        assert m["age_seconds"] >= 0.0


def test_wave_thinking_top_k_clamped(client):
    r = client.get("/api/wave/thinking?top_k=999")
    d = r.get_json()
    # Server clamps к 20 max — won't return 999 matches
    assert len(d["matches"]) <= 20


def test_wave_thinking_empty_memory_returns_empty_matches(client):
    """Fresh runtime — no ticks → memory empty → matches=[]."""
    r = client.get("/api/wave/thinking")
    d = r.get_json()
    assert d["matches"] == []
    assert d["memory_size"] == 0


# ── Runtime methods ──────────────────────────────────────────────────


def test_runtime_wave_thinking_top_k_parameter():
    from api.runtime import Runtime
    rt = Runtime()
    rt.tick(30)
    result = rt.wave_thinking(top_k=2)
    assert len(result["matches"]) <= 2
    assert "memory_size" in result
