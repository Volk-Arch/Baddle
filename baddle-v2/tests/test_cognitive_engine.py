"""Cognitive Engine tests — convergence orchestrator.

Component functions (decide_action / _pick_weakest / _avg_confidence /
is_converged / substrate_observe) are pure — tested directly with bare
ActionGraphs + stub dicts. hybrid_think is exercised e2e with a real
Runtime + a mocked LLM gateway (low max_iter — convergence dynamics are
covered by the is_converged unit tests).
"""

from memory.graph import ActionGraph
from process.cognitive_engine import (
    Thought,
    _avg_confidence,
    _pick_weakest,
    decide_action,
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
