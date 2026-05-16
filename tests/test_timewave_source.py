"""Timewave-source — time-keyed retrieval for WaveBridge (post-merger).

`circular_similarity` is shift-invariant — wrong for time-keyed retrieval
(tools/time_reverse_experiment.py). The timewave-source derives each
node's circadian/ultradian/infradian signature от its `created_at` and
ranks by weighted `phase_proximity`. Semantic 8-d sources keep
`circular_similarity` — this only adds time-keyed retrieval alongside.
"""

import datetime as _dt

import numpy as np
import pytest

import api.app as api_app
from api.app import app
from api.runtime import Runtime
from core.phase_memory import phase_proximity
from core.timewaves import TimeWaves, week_seconds_from_iso
from core.wave_bridge import DEFAULT_TIMEWAVE_WEIGHTS, query_timewaves
from memory.graph import ActionGraph


# ── phase_proximity weighted variant ──────────────────────────────────────


def test_phase_proximity_identical_is_one():
    a = np.array([0.5, 1.0, 2.0])
    assert phase_proximity(a, a) == pytest.approx(1.0)
    assert phase_proximity(a, a, weights=[0.5, 0.1, 0.4]) == pytest.approx(1.0)


def test_phase_proximity_weights_shift_the_score():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([0.0, np.pi, 0.0])  # only channel 1 is opposite
    equal = phase_proximity(a, b)                     # (1 + −1 + 1)/3 ≈ 0.333
    ch1_heavy = phase_proximity(a, b, weights=[0.1, 0.8, 0.1])
    ch1_light = phase_proximity(a, b, weights=[0.45, 0.1, 0.45])
    assert ch1_heavy < equal < ch1_light  # weighting the opposed channel drops it


def test_phase_proximity_malformed_weights_fall_back_to_mean():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([0.0, np.pi, 0.0])
    mean = phase_proximity(a, b)
    assert phase_proximity(a, b, weights=[1.0, 1.0]) == mean       # wrong shape
    assert phase_proximity(a, b, weights=[0.0, 0.0, 0.0]) == mean  # zero-sum


# ── TimeWaves.phases_at / week_seconds_from_iso ───────────────────────────


def test_phases_at_matches_instance_phases():
    tw = TimeWaves(sync_to_now=False)
    tw.t_seconds = 123456.0
    np.testing.assert_allclose(TimeWaves.phases_at(123456.0), tw.phases())


def test_phases_at_three_channels_in_range():
    phs = TimeWaves.phases_at(99999.0)
    assert phs.shape == (3,)
    assert np.all((phs >= 0) & (phs < 2 * np.pi))


def test_week_seconds_from_iso_roundtrip():
    dt = _dt.datetime(2026, 5, 11, 7, 30, 45)
    expected = dt.weekday() * 86400 + 7 * 3600 + 30 * 60 + 45
    assert week_seconds_from_iso(dt.isoformat()) == expected


def test_week_seconds_from_iso_garbage_is_none():
    assert week_seconds_from_iso("not a date") is None
    assert week_seconds_from_iso(None) is None


# ── query_timewaves source ────────────────────────────────────────────────


def _node_at(graph, text, dt):
    """Add a node, then override created_at to a controlled moment."""
    nid = graph.add_node(text, node_type="thought")
    graph.get_node(nid).created_at = dt.isoformat()
    return nid


def test_query_timewaves_morning_probe_ranks_morning_first():
    g = ActionGraph()
    # same day → infradian identical for all → circadian drives the ranking
    morning = _node_at(g, "утренний кофе", _dt.datetime(2026, 5, 11, 7, 30))
    evening = _node_at(g, "вечерняя книга", _dt.datetime(2026, 5, 11, 22, 0))
    fn = query_timewaves(g)
    probe = TimeWaves.phases_at(
        week_seconds_from_iso(_dt.datetime(2026, 5, 11, 7, 0).isoformat())
    )
    results = fn(probe, min_similarity=-1.0, top_k=10)
    by_id = {r["payload"]["node_id"]: r["similarity"] for r in results}
    assert by_id[morning] > by_id[evening]
    assert results[0]["payload"]["node_id"] == morning
    assert results[0]["kind"] == "timewave_node"


def test_query_timewaves_rejects_non_3d_probe():
    g = ActionGraph()
    _node_at(g, "x", _dt.datetime(2026, 5, 11, 7, 0))
    fn = query_timewaves(g)
    assert fn(np.zeros(8), min_similarity=-1.0, top_k=10) == []  # 8-d semantic probe


def test_query_timewaves_skips_deleted_and_unparseable():
    g = ActionGraph()
    good = _node_at(g, "good", _dt.datetime(2026, 5, 11, 7, 0))
    dead = _node_at(g, "dead", _dt.datetime(2026, 5, 11, 7, 0))
    g.delete_node(dead)
    bad = g.add_node("bad ts", node_type="thought")
    g.get_node(bad).created_at = "garbage"
    fn = query_timewaves(g)
    probe = TimeWaves.phases_at(
        week_seconds_from_iso(_dt.datetime(2026, 5, 11, 7, 0).isoformat())
    )
    ids = {r["payload"]["node_id"] for r in fn(probe, -1.0, 10)}
    assert ids == {good}


def test_default_timewave_weights_circadian_dominant():
    # circadian (channel 0) must outweigh ultradian (channel 1)
    assert DEFAULT_TIMEWAVE_WEIGHTS[0] > DEFAULT_TIMEWAVE_WEIGHTS[1]
    assert DEFAULT_TIMEWAVE_WEIGHTS[2] > DEFAULT_TIMEWAVE_WEIGHTS[1]


# ── Runtime.resonant_at_time + API ────────────────────────────────────────


def test_resonant_at_time_finds_just_created_node():
    rt = Runtime()
    nid = rt.graph.add_node("свежая мысль", node_type="thought")
    # default (None) → current moment; the node was created ~now
    results = rt.resonant_at_time()
    assert any(r["payload"]["node_id"] == nid for r in results)


def test_resonant_at_time_registered_as_source():
    rt = Runtime()
    assert "timewaves" in rt.wave_bridge.sources()


@pytest.fixture
def client():
    api_app._runtime = None
    with app.test_client() as c:
        yield c
    api_app._runtime = None


def test_api_resonant_time_returns_items(client):
    rt = api_app.get_runtime()
    rt.graph.add_node("нечто сейчас", node_type="thought")
    r = client.get("/api/resonant/time")
    assert r.status_code == 200
    assert "items" in r.get_json()


def test_api_resonant_time_accepts_day_hour(client):
    r = client.get("/api/resonant/time?day=0&hour=7.5")
    assert r.status_code == 200
    assert isinstance(r.get_json()["items"], list)
