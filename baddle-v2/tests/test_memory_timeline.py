"""/api/memory/timeline endpoint — V1 dashboard memory list parity."""

import numpy as np
import pytest

from api.app import app
import api.app as api_app


@pytest.fixture
def client():
    api_app._runtime = None
    with app.test_client() as c:
        yield c
    api_app._runtime = None


def _seed_memory(rt):
    """Inject test snapshots covering multiple kinds + sources."""
    base = np.array([1.0, 2.0, 0.5, 0.1, 0.2, 0.3])
    rt.substrate.phase_memory.add(
        base, ts=10.0,
        context={"text": "first user message", "source": "user_input",
                 "kind": "sentence"},
    )
    rt.substrate.phase_memory.add(
        base, ts=20.0,
        context={"text": "слово_из_книги", "source": "book", "kind": "word"},
    )
    rt.substrate.phase_memory.add(
        base, ts=30.0,
        context={"text": "stream_word", "source": "stream", "kind": "word"},
    )
    rt.substrate.phase_memory.add(
        base, ts=40.0,
        context={"kind": "auto"},   # no text — should be filtered out
    )
    rt.loop.ts = 50.0


def test_timeline_returns_text_bound_entries(client):
    from api.app import get_runtime
    rt = get_runtime()
    _seed_memory(rt)
    r = client.get("/api/memory/timeline")
    assert r.status_code == 200
    d = r.get_json()
    assert d["total"] == 3   # auto entry без text filtered
    texts = [e["text"] for e in d["entries"]]
    assert "first user message" in texts
    assert "слово_из_книги" in texts
    assert "stream_word" in texts


def test_timeline_newest_first(client):
    from api.app import get_runtime
    rt = get_runtime()
    _seed_memory(rt)
    r = client.get("/api/memory/timeline")
    entries = r.get_json()["entries"]
    # Sorted newest first by ts
    ts_list = [e["ts"] for e in entries]
    assert ts_list == sorted(ts_list, reverse=True)
    assert entries[0]["text"] == "stream_word"  # ts=30 newest text-bound


def test_timeline_filter_by_kind(client):
    from api.app import get_runtime
    rt = get_runtime()
    _seed_memory(rt)
    r = client.get("/api/memory/timeline?kind=word")
    entries = r.get_json()["entries"]
    assert len(entries) == 2
    assert all(e["kind"] == "word" for e in entries)


def test_timeline_filter_by_source(client):
    from api.app import get_runtime
    rt = get_runtime()
    _seed_memory(rt)
    r = client.get("/api/memory/timeline?source=book")
    entries = r.get_json()["entries"]
    assert len(entries) == 1
    assert entries[0]["source"] == "book"


def test_timeline_limit_clamped(client):
    r = client.get("/api/memory/timeline?limit=1000000")
    # Server clamps к 500 max
    assert r.status_code == 200


def test_timeline_age_seconds_present(client):
    from api.app import get_runtime
    rt = get_runtime()
    _seed_memory(rt)
    r = client.get("/api/memory/timeline")
    entries = r.get_json()["entries"]
    for e in entries:
        assert "age_seconds" in e
        assert e["age_seconds"] >= 0


def test_metrics_surfaces_last_collapse_after_run(client):
    from api.app import get_runtime
    rt = get_runtime()
    # Before any collapse — last_collapse is None
    r1 = client.get("/api/metrics")
    assert r1.get_json()["last_collapse"] is None
    # Set state directly (collapse via LLM requires LM Studio); test surface
    rt._last_collapse_ts = float(rt.loop.ts)
    rt._last_collapse_summary = {
        "new_synth_count": 3, "threshold": 0.85, "min_cluster_size": 2,
    }
    r2 = client.get("/api/metrics")
    lc = r2.get_json()["last_collapse"]
    assert lc is not None
    assert lc["summary"]["new_synth_count"] == 3
    assert lc["age_seconds"] >= 0


def test_metrics_phase_memory_size(client):
    from api.app import get_runtime
    rt = get_runtime()
    initial = len(rt.substrate.phase_memory)
    _seed_memory(rt)
    r = client.get("/api/metrics")
    assert r.get_json()["phase_memory_size"] == initial + 4
