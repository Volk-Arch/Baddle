"""W14.8 sequential integration + W14.9 lazy queue consumer tests."""
import sys
import time

import numpy as np
import pytest

from src.memory.graph_logic import _graph
from src.memory import workspace
from src.process import night_cycle
from src.process.cognitive_loop import CognitiveLoop


def _patch_pump(monkeypatch, fake_fn):
    """Patch pump.pump через sys.modules — `from .pump import pump` re-export
    в src/process/__init__.py shadowed имя `pump` на функцию, поэтому
    monkeypatch.setattr('src.process.pump.pump', ...) не сработает."""
    pump_module = sys.modules["src.process.pump"]
    monkeypatch.setattr(pump_module, "pump", fake_fn)


@pytest.fixture
def clean_graph():
    """Очищаем _graph между тестами (preserve edges shape)."""
    saved_nodes = list(_graph.get("nodes", []))
    saved_edges = dict(_graph.get("edges", {}))
    _graph["nodes"] = []
    _graph["edges"] = {"directed": [], "manual_links": [], "manual_unlinks": []}
    yield
    _graph["nodes"] = saved_nodes
    _graph["edges"] = saved_edges


@pytest.fixture
def force_user_mode_R(monkeypatch):
    class FakeUser:
        mode = "R"
    class FakeRGK:
        user = FakeUser()
    monkeypatch.setattr("src.substrate.rgk.get_global_rgk", lambda: FakeRGK())


def _add_ltm_node(text: str, embedding: list[float], confidence: float = 0.7):
    """Helper: append a graph-scope node with explicit embedding."""
    nodes = _graph["nodes"]
    idx = len(nodes)
    nodes.append({
        "id": idx,
        "text": text,
        "type": "thought",
        "depth": 0,
        "scope": "graph",
        "expires_at": None,
        "confidence": confidence,
        "embedding": embedding,
        "topic": "test",
    })
    return idx


def _set_ws_embedding(node_idx: int, embedding: list[float]):
    """Helper: attach embedding to a workspace node (record_action не делает auto-emb)."""
    _graph["nodes"][node_idx]["embedding"] = embedding


# ── Helpers ─────────────────────────────────────────────────────────────


def test_find_similar_ltm_orders_by_descending_sim(clean_graph):
    target = [1.0, 0.0, 0.0]
    a = _add_ltm_node("close", [0.99, 0.01, 0.0])
    b = _add_ltm_node("mid",   [0.7, 0.7, 0.0])
    c = _add_ltm_node("far",   [0.0, 0.0, 1.0])
    out = night_cycle._find_similar_ltm(target, k=10)
    idxs = [i for _, i in out]
    assert idxs[:3] == [a, b, c]


def test_find_similar_ltm_excludes_workspace_nodes(clean_graph):
    target = [1.0, 0.0, 0.0]
    ltm_idx = _add_ltm_node("ltm", [0.9, 0.1, 0.0])
    ws_idx = workspace.add(actor="baddle", action_kind="x", text="ws")
    _set_ws_embedding(ws_idx, [0.95, 0.05, 0.0])
    out = night_cycle._find_similar_ltm(target, k=10)
    idxs = {i for _, i in out}
    assert ltm_idx in idxs
    assert ws_idx not in idxs


def test_edge_exists_and_add_related_edge(clean_graph):
    a = _add_ltm_node("a", [1.0])
    b = _add_ltm_node("b", [0.5])
    assert night_cycle._edge_exists(a, b) is False
    assert night_cycle._add_related_edge(a, b) is True
    assert night_cycle._edge_exists(a, b) is True
    # Idempotent — second add returns False.
    assert night_cycle._add_related_edge(a, b) is False


# ── _integrate_workspace empty cases ────────────────────────────────────


def test_integrate_empty_workspace_returns_zero_summary(clean_graph, force_user_mode_R):
    loop = CognitiveLoop()
    s = loop._integrate_workspace()
    assert s["scanned"] == 0
    assert s["promoted"] == 0
    assert s["merged"] == 0
    assert s["promoted_idxs"] == []


def test_integrate_archives_low_quality(clean_graph, force_user_mode_R):
    """urgency < WORKSPACE_QUALITY_THRESHOLD → scope='archive' с reason='low_quality'."""
    idx = workspace.add(actor="baddle", action_kind="alert", text="low",
                        urgency=0.1, ttl_seconds=600)
    loop = CognitiveLoop()
    s = loop._integrate_workspace()
    assert s["scanned"] == 1
    assert s["archived_low_quality"] == 1
    assert s["promoted"] == 0
    # Node soft-archived — scope mutated immediately, не ждёт TTL
    node = _graph["nodes"][idx]
    assert node["scope"] == "archive"
    assert node["archive_reason"] == "low_quality"
    assert "archived_at" in node


def test_integrate_promotes_unique_node(clean_graph, force_user_mode_R):
    """Workspace нода без similar LTM → promote (scope mutation)."""
    ws_idx = workspace.add(actor="baddle", action_kind="thought",
                            text="unique idea", urgency=0.7,
                            ttl_seconds=600)
    _set_ws_embedding(ws_idx, [1.0, 0.0, 0.0])
    loop = CognitiveLoop()
    s = loop._integrate_workspace()
    assert s["promoted"] == 1
    assert ws_idx in s["promoted_idxs"]
    assert _graph["nodes"][ws_idx]["scope"] == "graph"


def test_integrate_merges_when_top_similar_above_merge_threshold(
        clean_graph, force_user_mode_R):
    """top-similar ≥ MERGE_THRESHOLD → merge (link + evidence bump on existing,
    workspace node не promote)."""
    ltm_idx = _add_ltm_node("similar idea", [1.0, 0.0, 0.0])
    ws_idx = workspace.add(actor="baddle", action_kind="thought",
                            text="duplicate", urgency=0.7, ttl_seconds=600)
    _set_ws_embedding(ws_idx, [0.99, 0.05, 0.0])  # very high sim ≥ 0.92
    loop = CognitiveLoop()
    s = loop._integrate_workspace()
    assert s["merged"] == 1
    assert s["promoted"] == 0
    # Edge added between ws and ltm
    assert night_cycle._edge_exists(ws_idx, ltm_idx)
    # workspace node остаётся scope='workspace' — expire'нет естественно
    assert _graph["nodes"][ws_idx]["scope"] == "workspace"


def test_integrate_archives_overflow_underintegrated(clean_graph, force_user_mode_R):
    """>MAX_INTEGRATION_BATCH workspace nodes — soft-archive с
    reason='underintegrated' для нижнего хвоста по urgency."""
    cap = night_cycle.MAX_INTEGRATION_BATCH
    overflow_count = 5
    total = cap + overflow_count
    for i in range(total):
        urgency = 1.0 - (i / total) * 0.5  # gradient 0.5..1.0
        idx = workspace.add(actor="baddle", action_kind="thought",
                             text=f"node-{i}", urgency=urgency,
                             ttl_seconds=600)
        _set_ws_embedding(idx, [1.0, 0.0, 0.0])

    loop = CognitiveLoop()
    s = loop._integrate_workspace()
    assert s["scanned"] == total
    assert s["underintegrated"] == overflow_count

    # Overflow nodes archived с reason
    archived = [n for n in _graph["nodes"]
                if n.get("scope") == "archive"
                and n.get("archive_reason") == "underintegrated"]
    assert len(archived) == overflow_count
    for n in archived:
        assert "archived_at" in n


def test_integrate_no_overflow_when_pending_below_cap(
        clean_graph, force_user_mode_R):
    """≤ MAX_INTEGRATION_BATCH нод → underintegrated=0, никаких archive='underintegrated'."""
    for i in range(3):
        idx = workspace.add(actor="baddle", action_kind="thought",
                             text=f"node-{i}", urgency=0.7, ttl_seconds=600)
        _set_ws_embedding(idx, [1.0, 0.0])
    loop = CognitiveLoop()
    s = loop._integrate_workspace()
    assert s["underintegrated"] == 0
    assert all(n.get("archive_reason") != "underintegrated" for n in _graph["nodes"])


def test_integrate_time_budget_exceeded_archives_remaining(
        clean_graph, force_user_mode_R, monkeypatch):
    """Когда integration loop превышает MAX_INTEGRATION_TIME_S — remaining
    nodes (включая current) archive с reason='time_budget_exceeded'."""
    # 5 workspace нод
    idxs = []
    for i in range(5):
        idx = workspace.add(actor="baddle", action_kind="thought",
                             text=f"n-{i}", urgency=0.7, ttl_seconds=600)
        _set_ws_embedding(idx, [1.0, 0.0])
        idxs.append(idx)

    # Mock time.time(): первый call (integration_start) = 0.
    # Каждый следующий +400 сек. Итог: после первой ноды time check скажет
    # 400 > 300 → break, remaining 4 archive.
    fake_t = [0.0]
    real_time = time.time
    call_count = [0]

    def fake_time():
        call_count[0] += 1
        # Первый call — integration_start = 0
        # Второй call — time check для node #0 = 0 (within budget)
        # Третий call — archive timestamp на node #0 после processing
        # Четвёртый call — time check для node #1 = 400 (exceeded!)
        # И дальше для archive timestamps
        if call_count[0] == 1:
            return 0.0  # integration_start
        if call_count[0] <= 3:
            return 0.0  # within node #0 processing
        return 400.0  # exceeded

    monkeypatch.setattr("src.process.night_cycle.time.time", fake_time)

    loop = CognitiveLoop()
    s = loop._integrate_workspace()
    assert s["time_budget_exceeded"] >= 1
    # Хотя бы первая нода успела обработаться (promoted/merged) и хотя бы
    # последние стали time_budget_exceeded
    archived_tb = [n for n in _graph["nodes"]
                   if n.get("archive_reason") == "time_budget_exceeded"]
    assert len(archived_tb) >= 1


def test_integrate_time_budget_unused_when_fast(
        clean_graph, force_user_mode_R):
    """Reasonable batch (<5 мин wall) → time_budget_exceeded=0."""
    for i in range(3):
        idx = workspace.add(actor="baddle", action_kind="thought",
                             text=f"n-{i}", urgency=0.7, ttl_seconds=600)
        _set_ws_embedding(idx, [1.0, 0.0])
    loop = CognitiveLoop()
    s = loop._integrate_workspace()
    assert s["time_budget_exceeded"] == 0


def test_integrate_emits_overnight_insight_on_mid_distance_resonance(
        clean_graph, force_user_mode_R):
    """≥ INSIGHT_RESONANCE_TH (=2) mid-distance neighbors → overnight_insight emit."""
    a = _add_ltm_node("mid_a", [0.8, 0.6, 0.0])  # sim ≈ 0.8 (mid)
    b = _add_ltm_node("mid_b", [0.75, 0.65, 0.0])  # sim ≈ 0.77 (mid)
    ws_idx = workspace.add(actor="baddle", action_kind="thought",
                            text="bridge candidate", urgency=0.7,
                            ttl_seconds=600)
    _set_ws_embedding(ws_idx, [1.0, 0.0, 0.0])
    loop = CognitiveLoop()
    s = loop._integrate_workspace()
    assert s["promoted"] == 1
    assert s["insights"] >= 1
    # Insight node should be in graph as overnight_insight action
    insight_nodes = [n for n in _graph["nodes"]
                     if n.get("action_kind") == "overnight_insight"]
    assert len(insight_nodes) >= 1


def test_integrate_processes_lazy_queries_with_answers(
        clean_graph, force_user_mode_R, monkeypatch):
    """W14.9 → W14.8 consumer: query → nodes_near search → answer в workspace."""
    # Stub api_get_embedding для query text → known embedding
    def fake_emb(text):
        if "weather" in text:
            return [1.0, 0.0, 0.0]
        return [0.0, 1.0, 0.0]
    monkeypatch.setattr("src.api_backend.api_get_embedding", fake_emb)

    # LTM нода с матч'ащим embedding
    ltm_idx = _add_ltm_node("Об облаках", [0.95, 0.1, 0.0])

    ws_idx = workspace.add(actor="baddle", action_kind="thought",
                            text="some thought", urgency=0.7,
                            ttl_seconds=600)
    _set_ws_embedding(ws_idx, [0.0, 1.0, 0.0])  # different from query
    workspace.add_note_query(ws_idx, "weather context")

    loop = CognitiveLoop()
    s = loop._integrate_workspace()
    assert s["queries_processed"] == 1

    # Query помечена answered
    queries = _graph["nodes"][ws_idx]["notes"]["queries"]
    assert queries[0]["answered"] is True

    # ltm_recall_overnight нода создана
    recall_nodes = [n for n in _graph["nodes"]
                    if n.get("action_kind") == "ltm_recall_overnight"]
    assert len(recall_nodes) == 1
    assert recall_nodes[0]["query"] == "weather context"
    assert any(a["idx"] == ltm_idx for a in recall_nodes[0]["answers"])


# ── W14.10 cross-batch REM scout ────────────────────────────────────────


def test_cross_batch_empty_today_returns_zero(clean_graph, force_user_mode_R):
    loop = CognitiveLoop()
    s = loop._cross_batch_scout([])
    assert s["internal_pairs_tried"] == 0
    assert s["remote_pairs_tried"] == 0


def test_cross_batch_internal_creates_insight_when_quality_passes(
        clean_graph, force_user_mode_R, monkeypatch):
    """Pump внутри today_batch с quality >= 0.5 → cross_batch_insight."""
    a = _add_ltm_node("idea-a", [1.0, 0.0])
    b = _add_ltm_node("idea-b", [0.0, 1.0])
    # Stub pump возвращает high-quality bridge
    def fake_pump(i, j, max_iterations=1, **_kw):
        return {"all_bridges": [{"text": f"bridge {i}-{j}", "quality": 0.7}]}
    _patch_pump(monkeypatch, fake_pump)

    loop = CognitiveLoop()
    s = loop._cross_batch_scout([a, b])
    assert s["internal_pairs_tried"] == 1
    assert s["internal_bridges_found"] == 1

    insights = [n for n in _graph["nodes"]
                if n.get("action_kind") == "cross_batch_insight"]
    assert len(insights) == 1
    assert sorted(insights[0]["references"]) == sorted([a, b])


def test_cross_batch_internal_skips_low_quality(
        clean_graph, force_user_mode_R, monkeypatch):
    a = _add_ltm_node("a", [1.0, 0.0])
    b = _add_ltm_node("b", [0.0, 1.0])
    def fake_pump(i, j, max_iterations=1, **_kw):
        return {"all_bridges": [{"text": "weak", "quality": 0.2}]}
    _patch_pump(monkeypatch, fake_pump)

    loop = CognitiveLoop()
    s = loop._cross_batch_scout([a, b])
    assert s["internal_pairs_tried"] == 1
    assert s["internal_bridges_found"] == 0
    insights = [n for n in _graph["nodes"]
                if n.get("action_kind") == "cross_batch_insight"]
    assert insights == []


def test_cross_batch_remote_uses_old_ltm(clean_graph, force_user_mode_R, monkeypatch):
    """today_batch × random old LTM → remote_association когда quality > 0.6."""
    new_idx = _add_ltm_node("today", [1.0, 0.0])
    old_idx = _add_ltm_node("old", [0.0, 1.0])

    def fake_pump(i, j, max_iterations=1, **_kw):
        return {"all_bridges": [{"text": f"remote {i}-{j}", "quality": 0.75}]}
    _patch_pump(monkeypatch, fake_pump)

    loop = CognitiveLoop()
    s = loop._cross_batch_scout([new_idx])
    # No internal pair (only 1 new)
    assert s["internal_pairs_tried"] == 0
    # remote: 1 today × 1 old
    assert s["remote_pairs_tried"] == 1
    assert s["remote_bridges_found"] == 1
    remote = [n for n in _graph["nodes"]
              if n.get("action_kind") == "remote_association"]
    assert len(remote) == 1


# ── W14.11 synaptic homeostasis ─────────────────────────────────────────


def test_homeostasis_decays_untouched_nodes(clean_graph, force_user_mode_R):
    """Untouched ноды (last_accessed старее TOUCH_RECENT_S) → decay applied."""
    nodes = _graph["nodes"]
    nodes.append({
        "id": 0, "scope": "graph", "expires_at": None,
        "type": "thought", "text": "old",
        "confidence": 0.5,
        "last_accessed": time.time() - 7 * 86400,  # 7 дней назад
    })
    loop = CognitiveLoop()
    s = loop._synaptic_homeostasis()
    assert s["scanned"] == 1
    assert s["decayed"] == 1
    assert s["restored"] == 0
    assert nodes[0]["confidence"] == round(0.5 * night_cycle.DECAY_FACTOR, 4)


def test_homeostasis_restores_recently_touched(clean_graph, force_user_mode_R):
    """touched_today → net stable (decay × restore ≈ 1.0)."""
    nodes = _graph["nodes"]
    initial_conf = 0.5
    nodes.append({
        "id": 0, "scope": "graph", "expires_at": None,
        "type": "thought", "text": "recent",
        "confidence": initial_conf,
        "last_accessed": time.time() - 60,  # минуту назад
    })
    loop = CognitiveLoop()
    s = loop._synaptic_homeostasis()
    assert s["scanned"] == 1
    assert s["restored"] == 1
    assert s["decayed"] == 0
    # net stable — confidence preserved (с округлением)
    assert abs(nodes[0]["confidence"] - initial_conf) < 1e-3


def test_homeostasis_archives_below_threshold(clean_graph, force_user_mode_R):
    """confidence × DECAY_FACTOR < ARCHIVE_THRESHOLD → scope='archive'."""
    nodes = _graph["nodes"]
    # Стартуем с confidence чуть выше porozha — после декея упадёт ниже.
    starting = night_cycle.ARCHIVE_THRESHOLD / night_cycle.DECAY_FACTOR * 0.9
    nodes.append({
        "id": 0, "scope": "graph", "expires_at": None,
        "type": "thought", "text": "weak",
        "confidence": starting,
        "last_accessed": time.time() - 7 * 86400,
    })
    loop = CognitiveLoop()
    s = loop._synaptic_homeostasis()
    assert s["archived"] == 1
    assert nodes[0]["scope"] == "archive"
    assert "archived_at" in nodes[0]


def test_homeostasis_skips_workspace_and_archive_scope(clean_graph, force_user_mode_R):
    """Только scope='graph' processed — workspace/archive проигнорированы."""
    nodes = _graph["nodes"]
    nodes.append({"id": 0, "scope": "workspace", "type": "x",
                   "confidence": 0.5, "last_accessed": time.time()})
    nodes.append({"id": 1, "scope": "archive", "type": "x",
                   "confidence": 0.5, "last_accessed": time.time()})
    loop = CognitiveLoop()
    s = loop._synaptic_homeostasis()
    assert s["scanned"] == 0
