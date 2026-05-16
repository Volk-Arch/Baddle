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


def _now_minus(seconds: float) -> float:
    """Fresh-ish epoch — current minus `seconds`. Tests need recent ts
    after salience-gating lands (2026-05-15) — ancient ts get age-
    decayed below the floor."""
    import time
    return time.time() - float(seconds)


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


def test_emissions_includes_chat_replies_excludes_user_input():
    """Per «1 точка выхода» consolidation: chat replies ARE emissions
    (kind=chat). Only user_message stays excluded — что is input, не
    substrate's voice."""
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
    items = rt.emissions(salience_floor=0.0)
    kinds = [it["kind"] for it in items]
    texts = [it["text"] for it in items]
    # User input excluded
    assert "user said something" not in texts
    # Both chat-flavor replies included as kind=chat
    assert kinds.count("chat") == 2
    assert "baddle replied" in texts
    assert "wave replied" in texts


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


def test_emissions_sorted_desc_by_salience():
    """For same-kind items, older → lower salience (age decay). Order
    by salience (which IS sort-correlated с recency для same kind)."""
    from api.runtime import Runtime
    rt = Runtime()
    a = rt.text_encoder.to_graph_node(
        rt.graph, "older scout", node_type="scout_thought",
    )
    rt.graph.get_node(a).created_at = _iso(_now_minus(600))   # 10 min ago
    b = rt.text_encoder.to_graph_node(
        rt.graph, "newer scout", node_type="scout_thought",
    )
    rt.graph.get_node(b).created_at = _iso(_now_minus(60))    # 1 min ago
    items = rt.emissions(limit=5)
    assert items[0]["text"] == "newer scout"
    assert items[1]["text"] == "older scout"


def test_emissions_since_ts_filters_old_items():
    from api.runtime import Runtime
    rt = Runtime()
    a = rt.text_encoder.to_graph_node(
        rt.graph, "old", node_type="scout_thought",
    )
    rt.graph.get_node(a).created_at = _iso(_now_minus(600))   # before cursor
    b = rt.text_encoder.to_graph_node(
        rt.graph, "new", node_type="scout_thought",
    )
    rt.graph.get_node(b).created_at = _iso(_now_minus(60))    # after cursor
    cursor = _now_minus(300)
    items = rt.emissions(since_ts=cursor)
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
        "ts": _now_minus(60),  # 1 min ago — passes salience floor
        "text": "вспомнилось внезапно",
        "source": "phase_memory",
    })
    items = rt.emissions()
    spontaneous = [it for it in items if it["kind"] == "spontaneous"]
    assert len(spontaneous) == 1
    assert spontaneous[0]["text"] == "вспомнилось внезапно"


# ── § Salience gating (2026-05-15) ──────────────────────────────────────


def test_emissions_carry_salience_field():
    from api.runtime import Runtime
    rt = Runtime()
    rt.text_encoder.to_graph_node(
        rt.graph, "fresh scout", node_type="scout_thought",
    )
    items = rt.emissions()
    assert items
    assert "salience" in items[0]
    assert isinstance(items[0]["salience"], float)


def test_emissions_kind_weight_orders_same_age():
    """Same age, different kinds — antenna outranks scout по intrinsic
    salience (antenna weight 1.0 vs scout 0.55)."""
    from api.runtime import Runtime
    rt = Runtime()
    # Two fresh emissions of different kinds (use recent_events для
    # antenna shortcut isn't available; instead inject both as graph
    # nodes — REM ranks higher than scout по kind weight)
    a = rt.text_encoder.to_graph_node(
        rt.graph, "scout fresh", node_type="scout_thought",
    )
    rt.graph.get_node(a).created_at = _iso(_now_minus(30))
    b = rt.text_encoder.to_graph_node(
        rt.graph, "rem fresh", node_type="rem_emotional",
    )
    rt.graph.get_node(b).created_at = _iso(_now_minus(30))
    items = rt.emissions(limit=5)
    # REM (kind_weight=0.85) > scout (0.55) at the same age.
    assert items[0]["kind"] == "rem"
    assert items[1]["kind"] == "scout"


def test_emissions_age_decay_filters_ancient_items():
    """Default floor (FLOW=0.05). An emission > ~3 half-lives back
    (≈3h, decay → 0.05·base) falls below the floor."""
    from api.runtime import Runtime
    rt = Runtime()
    a = rt.text_encoder.to_graph_node(
        rt.graph, "very old scout", node_type="scout_thought",
    )
    # 6 hours back — scout weight 0.55 × exp(−6) ≈ 0.0014 << 0.05
    rt.graph.get_node(a).created_at = _iso(_now_minus(6 * 3600))
    items = rt.emissions()
    assert items == []


def test_emissions_salience_floor_override_to_zero_shows_all():
    """Passing `salience_floor=0` disables substrate gating — useful
    для debug / endpoint `?floor=0`."""
    from api.runtime import Runtime
    rt = Runtime()
    a = rt.text_encoder.to_graph_node(
        rt.graph, "ancient scout", node_type="scout_thought",
    )
    rt.graph.get_node(a).created_at = _iso(_now_minus(24 * 3600))
    items = rt.emissions(salience_floor=0.0)
    assert len(items) == 1
    assert items[0]["salience"] < 0.001  # heavily decayed but visible


def test_emissions_substrate_regime_affects_floor():
    """PROTECT's floor (0.25) drops items FLOW's floor (0.05) shows."""
    from api.runtime import Runtime
    rt = Runtime()
    a = rt.text_encoder.to_graph_node(
        rt.graph, "moderate scout", node_type="scout_thought",
    )
    # ~30 min ago — scout 0.55 × exp(−0.5) ≈ 0.33. Passes FLOW (0.05),
    # passes PROTECT (0.25), but a 1-hour-old one would not pass PROTECT.
    rt.graph.get_node(a).created_at = _iso(_now_minus(30 * 60))
    rt._last_sync_regime = "FLOW"
    in_flow = len(rt.emissions())
    rt._last_sync_regime = "PROTECT"
    in_protect = len(rt.emissions())
    # 30-min scout с salience ≈ 0.33 passes both floors
    assert in_flow == 1
    assert in_protect == 1
    # Push it older — now between floors
    rt.graph.get_node(a).created_at = _iso(_now_minus(75 * 60))
    rt._last_sync_regime = "FLOW"
    in_flow2 = len(rt.emissions())
    rt._last_sync_regime = "PROTECT"
    in_protect2 = len(rt.emissions())
    # ~75 min: 0.55 × exp(−1.25) ≈ 0.16 — passes FLOW 0.05, fails PROTECT 0.25
    assert in_flow2 == 1
    assert in_protect2 == 0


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
