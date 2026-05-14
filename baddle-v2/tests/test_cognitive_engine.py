"""Cognitive Engine tests — convergence orchestrator.

Component functions (decide_action / _pick_weakest / _avg_confidence /
is_converged / substrate_observe) are pure — tested directly with bare
ActionGraphs + stub dicts. hybrid_think is exercised e2e with a real
Runtime + a mocked LLM gateway (low max_iter — convergence dynamics are
covered by the is_converged unit tests).
"""

import pytest

import api.app as api_app
from api.app import app
from memory.graph import ActionGraph
from process.cognitive_engine import (
    Thought,
    _avg_confidence,
    _pick_weakest,
    decide_action,
    execute,
    hybrid_think,
    is_converged,
    substrate_observe,
)


def _thought(history=None):
    t = Thought(query="q", root_node_id=0, node_ids=[0])
    if history:
        t.history = history
    return t


# ── decide_action — the router ───────────────────────────────────────────


def test_decide_action_budget_gate():
    metrics = {"system2_pressure": 0.9, "pattern_health": 1.0, "stuck": False}
    assert decide_action(metrics, _thought(), refinable_count=5) == "stop"


def test_decide_action_stuck_rephrases():
    metrics = {"system2_pressure": 0.0, "pattern_health": 1.0, "stuck": True}
    assert decide_action(metrics, _thought(), refinable_count=5) == "rephrase"


def test_decide_action_unhealthy_rephrases():
    metrics = {"system2_pressure": 0.0, "pattern_health": 0.2, "stuck": False}
    assert decide_action(metrics, _thought(), refinable_count=5) == "rephrase"


def test_decide_action_rephrase_loop_guard():
    """stuck, but the last action was already rephrase → don't loop on it."""
    metrics = {"system2_pressure": 0.0, "pattern_health": 0.2, "stuck": True}
    t = _thought(history=[{"action": "rephrase"}])
    assert decide_action(metrics, t, refinable_count=5) == "deepen"


def test_decide_action_thin_thought_thinks():
    metrics = {"system2_pressure": 0.0, "pattern_health": 1.0, "stuck": False}
    assert decide_action(metrics, _thought(), refinable_count=1) == "think"


def test_decide_action_default_deepen():
    metrics = {"system2_pressure": 0.0, "pattern_health": 1.0, "stuck": False}
    assert decide_action(metrics, _thought(), refinable_count=5) == "deepen"


# ── _pick_weakest / _avg_confidence ──────────────────────────────────────


def test_pick_weakest_closest_to_half():
    g = ActionGraph()
    a = g.add_node("conf 0.9", node_type="hypothesis", confidence=0.9)
    b = g.add_node("conf 0.5", node_type="hypothesis", confidence=0.5)
    c = g.add_node("conf 0.3", node_type="thought", confidence=0.3)
    t = Thought(query="q", root_node_id=a, node_ids=[a, b, c])
    assert _pick_weakest(t, g) == b  # 0.5 = maximum uncertainty


def test_pick_weakest_no_refinable_returns_none():
    g = ActionGraph()
    a = g.add_node("evidence", node_type="elaboration", confidence=0.5)
    t = Thought(query="q", root_node_id=a, node_ids=[a])
    assert _pick_weakest(t, g) is None


def test_pick_weakest_ignores_non_refinable_types():
    g = ActionGraph()
    h = g.add_node("hypothesis", node_type="hypothesis", confidence=0.9)
    g.add_node("synthesis", node_type="synthesis", confidence=0.5)
    t = Thought(query="q", root_node_id=h, node_ids=[h, 1])
    # synthesis sits at entropy but isn't refinable → picks the hypothesis
    assert _pick_weakest(t, g) == h


def test_pick_weakest_ignores_deleted():
    g = ActionGraph()
    a = g.add_node("a", node_type="hypothesis", confidence=0.5)
    b = g.add_node("b", node_type="hypothesis", confidence=0.9)
    g.delete_node(a)
    t = Thought(query="q", root_node_id=a, node_ids=[a, b])
    assert _pick_weakest(t, g) == b


def test_avg_confidence_over_refinable():
    g = ActionGraph()
    a = g.add_node("a", node_type="hypothesis", confidence=0.8)
    b = g.add_node("b", node_type="thought", confidence=0.6)
    g.add_node("c", node_type="elaboration", confidence=0.2)  # not refinable
    t = Thought(query="q", root_node_id=a, node_ids=[a, b, 2])
    assert abs(_avg_confidence(t, g) - 0.7) < 1e-9  # (0.8 + 0.6) / 2


def test_avg_confidence_no_refinable_defaults_half():
    g = ActionGraph()
    a = g.add_node("a", node_type="elaboration", confidence=0.2)
    t = Thought(query="q", root_node_id=a, node_ids=[a])
    assert _avg_confidence(t, g) == 0.5


# ── is_converged — V1's confidence plateau ───────────────────────────────


def test_is_converged_below_min_nodes():
    g = ActionGraph()
    a = g.add_node("a", node_type="hypothesis", confidence=0.95)
    b = g.add_node("b", node_type="hypothesis", confidence=0.95)
    t = Thought(query="q", root_node_id=a, node_ids=[a, b])
    converged, _reason = is_converged(t, g)
    assert converged is False  # only 2 < CONVERGENCE_MIN_NODES


def test_is_converged_high_confidence():
    g = ActionGraph()
    ids = [
        g.add_node(f"n{i}", node_type="hypothesis", confidence=0.9)
        for i in range(3)
    ]
    t = Thought(query="q", root_node_id=ids[0], node_ids=ids)
    converged, reason = is_converged(t, g)
    assert converged is True
    assert reason == "confidence_converged"


def test_is_converged_stall():
    g = ActionGraph()
    ids = [
        g.add_node(f"n{i}", node_type="hypothesis", confidence=0.6)
        for i in range(3)
    ]
    t = Thought(query="q", root_node_id=ids[0], node_ids=ids)
    # flat avg_confidence across STALL_LIMIT iterations
    t.history = [
        {"avg_confidence": 0.6},
        {"avg_confidence": 0.6},
        {"avg_confidence": 0.605},
    ]
    converged, reason = is_converged(t, g)
    assert converged is True
    assert reason == "stall"


def test_is_converged_not_yet():
    g = ActionGraph()
    ids = [
        g.add_node(f"n{i}", node_type="hypothesis", confidence=0.6)
        for i in range(3)
    ]
    t = Thought(query="q", root_node_id=ids[0], node_ids=ids)
    t.history = [
        {"avg_confidence": 0.5},
        {"avg_confidence": 0.55},
        {"avg_confidence": 0.6},  # moving — not stalled
    ]
    converged, _reason = is_converged(t, g)
    assert converged is False


# ── substrate_observe — the judge's read ─────────────────────────────────


class _StubRuntime:
    def __init__(self, snapshot):
        self._snap = snapshot

    def state_snapshot(self):
        return self._snap


def test_substrate_observe_plucks_metrics():
    rt = _StubRuntime({
        "sync_regime": "PROTECT",
        "pattern_health": 0.3,
        "coherence_R": 0.8,
        "stuck_observation": {"reason": "frozen"},
        "cognition": {"system2_pressure": 0.6},
    })
    m = substrate_observe(rt)
    assert m["sync_regime"] == "PROTECT"
    assert m["pattern_health"] == 0.3
    assert m["coherence"] == 0.8
    assert m["stuck"] is True
    assert m["system2_pressure"] == 0.6


def test_substrate_observe_handles_missing_keys():
    m = substrate_observe(_StubRuntime({}))
    assert m["sync_regime"] == "FLOW"
    assert m["pattern_health"] == 1.0
    assert m["stuck"] is False
    assert m["system2_pressure"] == 0.0


def test_substrate_observe_handles_snapshot_failure():
    class _BadRuntime:
        def state_snapshot(self):
            raise RuntimeError("boom")

    m = substrate_observe(_BadRuntime())
    assert m["sync_regime"] == "FLOW"  # safe defaults, no crash


# ── hybrid_think — e2e loop mechanics (real Runtime, mocked LLM) ─────────


class _FakeGateway:
    def __init__(self, responses):
        self._responses = list(responses)
        self.call_count = 0

    def chat(self, user_message, substrate, state, **kwargs):
        self.call_count += 1
        return self._responses.pop(0) if self._responses else ""


def test_hybrid_think_runs_and_returns_result():
    from api.runtime import Runtime
    rt = Runtime()
    # iter 0: think (1 call) — thin thought. iter 1: deepen (elaborate 1 +
    # smartdc 3). Spare responses are harmless (gateway returns "").
    rt.llm_gateway = _FakeGateway([
        "мысль раз длинная idea\nмысль два длинная idea\nмысль три длинная",
        "развитие одно длинное подробное\nразвитие два длинное подробное",
        "тезис за гипотезу подробный",
        "антитезис против гипотезы",
        "синтез взвешенный посередине",
    ])
    result = hybrid_think(rt, "почему небо голубое", max_iter=2)
    assert result["query"] == "почему небо голубое"
    assert result["iterations"] <= 2
    assert result["stop_reason"] in (
        "confidence_converged", "stall", "budget", "max_iter",
    )
    assert result["root_node_id"] in result["node_ids"]
    assert isinstance(result["final_text"], str) and result["final_text"]
    assert len(result["history"]) == result["iterations"]


def test_hybrid_think_creates_root_node():
    from api.runtime import Runtime
    rt = Runtime()
    rt.llm_gateway = _FakeGateway(["a\nb\nc"])
    result = hybrid_think(rt, "тестовый запрос", max_iter=1)
    root = rt.graph.get_node(result["root_node_id"])
    assert root is not None
    assert root.text == "тестовый запрос"
    assert root.type == "hypothesis"


def test_hybrid_think_max_iter_cap():
    """Gateway never lets it converge → stops at the max_iter safety cap."""
    from api.runtime import Runtime
    rt = Runtime()
    rt.llm_gateway = _FakeGateway([])  # every response empty → tools no-op
    result = hybrid_think(rt, "запрос", max_iter=3)
    assert result["stop_reason"] == "max_iter"
    assert result["iterations"] == 3


def test_hybrid_think_history_records_actions():
    from api.runtime import Runtime
    rt = Runtime()
    rt.llm_gateway = _FakeGateway(["идея одна длинная\nидея два длинная"])
    result = hybrid_think(rt, "запрос про что-то", max_iter=1)
    assert len(result["history"]) == 1
    entry = result["history"][0]
    assert "action" in entry
    assert "avg_confidence" in entry
    assert "sync_regime" in entry


# ── creative_seed — router branch + dispatcher ───────────────────────────


def test_decide_action_low_coherence_creative_seed():
    metrics = {
        "system2_pressure": 0.0, "pattern_health": 1.0, "stuck": False,
        "coherence": 0.1,
    }
    assert decide_action(
        metrics, _thought(), refinable_count=5,
    ) == "creative_seed"


def test_decide_action_creative_seed_loop_guard():
    """low coherence, but the last action was already creative_seed → deepen."""
    metrics = {
        "system2_pressure": 0.0, "pattern_health": 1.0, "stuck": False,
        "coherence": 0.1,
    }
    t = _thought(history=[{"action": "creative_seed"}])
    assert decide_action(metrics, t, refinable_count=5) == "deepen"


def test_decide_action_coherent_substrate_no_creative_seed():
    metrics = {
        "system2_pressure": 0.0, "pattern_health": 1.0, "stuck": False,
        "coherence": 0.9,
    }
    assert decide_action(metrics, _thought(), refinable_count=5) == "deepen"


def test_execute_creative_seed_adds_spontaneous_node():
    from api.runtime import Runtime
    rt = Runtime()
    rt.spontaneous = lambda: {"text": "случайная искра подсознания"}
    root = rt.text_encoder.to_graph_node(
        rt.graph, "корень мысли", node_type="hypothesis",
    )
    thought = Thought(query="q", root_node_id=root, node_ids=[root])
    info = execute("creative_seed", thought, root, rt)
    assert len(info["new_node_ids"]) == 1
    node = rt.graph.get_node(info["new_node_ids"][0])
    assert node.text == "случайная искра подсознания"
    assert node.type == "thought"
    assert node.extras["via"] == "creative_seed"
    assert info["new_node_ids"][0] in thought.node_ids


def test_execute_creative_seed_noop_when_no_recall():
    from api.runtime import Runtime
    rt = Runtime()
    rt.spontaneous = lambda: None
    root = rt.text_encoder.to_graph_node(
        rt.graph, "корень мысли", node_type="hypothesis",
    )
    thought = Thought(query="q", root_node_id=root, node_ids=[root])
    info = execute("creative_seed", thought, root, rt)
    assert info["new_node_ids"] == []


# ── on_iteration callback ────────────────────────────────────────────────


def test_hybrid_think_on_iteration_callback():
    from api.runtime import Runtime
    rt = Runtime()
    rt.llm_gateway = _FakeGateway(["идея одна длинная\nидея два длинная"])
    seen: list = []
    result = hybrid_think(rt, "запрос", max_iter=1, on_iteration=seen.append)
    assert len(seen) == result["iterations"] == 1
    assert "action" in seen[0]


def test_hybrid_think_on_iteration_failure_isolated():
    """A throwing callback must never break the loop."""
    from api.runtime import Runtime
    rt = Runtime()
    rt.llm_gateway = _FakeGateway(["идея одна длинная\nидея два длинная"])

    def _bad(_entry):
        raise RuntimeError("callback boom")

    result = hybrid_think(rt, "запрос", max_iter=1, on_iteration=_bad)
    assert result["iterations"] == 1  # loop survived the callback failure


# ── Runtime.think + /api/think endpoint ──────────────────────────────────


def test_runtime_think_returns_result_and_emits_events():
    import queue as _queue
    from api.runtime import Runtime
    rt = Runtime()
    rt.llm_gateway = _FakeGateway([
        "мысль раз длинная\nмысль два длинная\nмысль три длинная",
    ])
    q: _queue.Queue = _queue.Queue(maxsize=100)
    rt._event_subscribers.append(q)
    result = rt.think("почему небо голубое", max_iter=1)
    assert result["query"] == "почему небо голубое"
    assert "final_text" in result and "stop_reason" in result
    events = []
    while not q.empty():
        events.append(q.get_nowait())
    kinds = {e.get("kind") for e in events}
    assert "think_iteration" in kinds
    assert "think_complete" in kinds


@pytest.fixture
def client():
    api_app._runtime = None
    with app.test_client() as c:
        yield c
    api_app._runtime = None


def test_api_think_endpoint_returns_result(client):
    # warm up the runtime, then stub its gateway for a deterministic run
    client.get("/api/state")
    api_app._runtime.llm_gateway = _FakeGateway([
        "идея раз длинная\nидея два длинная\nидея три длинная",
    ])
    r = client.post("/api/think", json={"query": "почему", "max_iter": 2})
    assert r.status_code == 200
    d = r.get_json()
    for key in (
        "query", "final_text", "iterations", "stop_reason",
        "node_ids", "history",
    ):
        assert key in d
    assert d["iterations"] <= 2


def test_api_think_empty_query_returns_400(client):
    r = client.post("/api/think", json={})
    assert r.status_code == 400
    assert "error" in r.get_json()
