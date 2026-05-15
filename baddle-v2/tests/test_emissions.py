"""§ Emission feed — unified view over substrate's proactive outputs.

Composes existing buffers + graph queries — no new store. Sources:
biological_antenna observations · spontaneous recall events ·
scout/pump/REM/idea graph nodes · pending workspace drafts.
"""
from __future__ import annotations

import datetime as _dt


def _iso(epoch: float) -> str:
    """Helper — epoch seconds → ISO-8601 string for created_at."""
    return _dt.datetime.fromtimestamp(epoch, tz=_dt.timezone.utc).isoformat()


def test_emissions_empty_runtime_returns_empty():
    from api.runtime import Runtime
    rt = Runtime()
    assert rt.emissions() == []


def test_emissions_includes_scout_thought_nodes():
    from api.runtime import Runtime
    rt = Runtime()
    rt.text_encoder.to_graph_node(
        rt.graph, "разведанная мысль",
        node_type="scout_thought", topic="scout",
    )
    items = rt.emissions(limit=5)
    assert len(items) == 1
    assert items[0]["kind"] == "scout"
    assert "разведанная" in items[0]["text"]


def test_emissions_includes_multiple_graph_types():
    from api.runtime import Runtime
    rt = Runtime()
    rt.text_encoder.to_graph_node(
        rt.graph, "scout one", node_type="scout_thought",
    )
    rt.text_encoder.to_graph_node(
        rt.graph, "pump one", node_type="pump_thought",
    )
    rt.text_encoder.to_graph_node(
        rt.graph, "rem one", node_type="rem_emotional",
    )
    rt.text_encoder.to_graph_node(
        rt.graph, "idea one", node_type="raw_idea",
    )
    rt.text_encoder.to_graph_node(
        rt.graph, "consolidated one", node_type="consolidated",
    )
    items = rt.emissions(limit=10)
    kinds = {it["kind"] for it in items}
    assert {"scout", "pump", "rem", "idea", "collapse"} <= kinds


def test_emissions_excludes_user_message_and_baddle_response():
    """Reactive turns are not emissions — only proactive substrate output."""
    from api.runtime import Runtime
    rt = Runtime()
    rt.text_encoder.to_graph_node(
        rt.graph, "user said something", node_type="user_message",
    )
    rt.text_encoder.to_graph_node(
        rt.graph, "baddle replied", node_type="baddle_response",
    )
    rt.text_encoder.to_graph_node(
        rt.graph, "wave replied", node_type="wave_response",
    )
    assert rt.emissions() == []


def test_emissions_excludes_deleted_nodes():
    from api.runtime import Runtime
    rt = Runtime()
    sid = rt.text_encoder.to_graph_node(
        rt.graph, "soft-deleted scout", node_type="scout_thought",
    )
    rt.graph.delete_node(sid)
    assert rt.emissions() == []


def test_emissions_includes_pending_drafts():
    from api.runtime import Runtime
    rt = Runtime()
    rt.stage_draft(
        content="наблюдение substrate",
        kind="observation_suggestion",
        reason="biological_antenna:balance_drift",
    )
    items = rt.emissions()
    drafts = [it for it in items if it["kind"] == "draft"]
    assert len(drafts) == 1
    assert "наблюдение substrate" in drafts[0]["text"]


def test_emissions_sorted_desc_by_ts():
    from api.runtime import Runtime
    rt = Runtime()
    # Add nodes; force created_at ordering
    a = rt.text_encoder.to_graph_node(
        rt.graph, "older scout", node_type="scout_thought",
    )
    rt.graph.get_node(a).created_at = _iso(1000.0)
    b = rt.text_encoder.to_graph_node(
        rt.graph, "newer scout", node_type="scout_thought",
    )
    rt.graph.get_node(b).created_at = _iso(2000.0)
    items = rt.emissions(limit=5)
    assert items[0]["text"] == "newer scout"
    assert items[1]["text"] == "older scout"


def test_emissions_since_ts_filters_old_items():
    from api.runtime import Runtime
    rt = Runtime()
    a = rt.text_encoder.to_graph_node(
        rt.graph, "old", node_type="scout_thought",
    )
    rt.graph.get_node(a).created_at = _iso(1000.0)
    b = rt.text_encoder.to_graph_node(
        rt.graph, "new", node_type="scout_thought",
    )
    rt.graph.get_node(b).created_at = _iso(2000.0)
    # since=1500 — only «new» qualifies
    items = rt.emissions(since_ts=1500.0)
    assert len(items) == 1
    assert items[0]["text"] == "new"


def test_emissions_limit_caps_result():
    from api.runtime import Runtime
    rt = Runtime()
    for i in range(10):
        rt.text_encoder.to_graph_node(
            rt.graph, f"thought {i}", node_type="scout_thought",
        )
    items = rt.emissions(limit=3)
    assert len(items) == 3


def test_emissions_includes_spontaneous_from_recent_events():
    from api.runtime import Runtime
    rt = Runtime()
    rt._recent_events.append({
        "kind": "spontaneous",
        "ts": 1500.0,
        "text": "вспомнилось внезапно",
        "source": "phase_memory",
    })
    items = rt.emissions()
    spontaneous = [it for it in items if it["kind"] == "spontaneous"]
    assert len(spontaneous) == 1
    assert spontaneous[0]["text"] == "вспомнилось внезапно"


# ── /api/emissions endpoint ─────────────────────────────────────────────


def test_api_emissions_endpoint_returns_dict_shape():
    from api.app import app, get_runtime
    rt = get_runtime()
    # Seed at least one emission so we get a non-trivial response
    rt.text_encoder.to_graph_node(
        rt.graph, "endpoint test scout", node_type="scout_thought",
    )
    client = app.test_client()
    r = client.get("/api/emissions?limit=5")
    assert r.status_code == 200
    data = r.get_json()
    assert "emissions" in data
    assert "now_ts" in data
    assert isinstance(data["emissions"], list)


def test_api_emissions_endpoint_honours_since():
    from api.app import app, get_runtime
    rt = get_runtime()
    a = rt.text_encoder.to_graph_node(
        rt.graph, "since-filter old", node_type="scout_thought",
    )
    rt.graph.get_node(a).created_at = _iso(100.0)
    b = rt.text_encoder.to_graph_node(
        rt.graph, "since-filter new", node_type="scout_thought",
    )
    rt.graph.get_node(b).created_at = _iso(2_000_000_000.0)  # far future
    client = app.test_client()
    r = client.get("/api/emissions?since=1500&limit=10")
    data = r.get_json()
    texts = [e["text"] for e in data["emissions"]]
    assert "since-filter old" not in texts
    assert "since-filter new" in texts
