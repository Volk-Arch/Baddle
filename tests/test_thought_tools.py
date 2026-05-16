"""Thought-tools tests (mocked LLM, real TextEncoder).

Mirrors test_scout.py / test_pump.py conventions: _FakeGateway pops canned
responses in call order; TextEncoder is real (lazy model load, shared per
process). Each tool is exercised for its happy path + missing-node + LLM-
failure degradation.
"""

import numpy as np

from adapters.text import TextEncoder
from core.soul import Substrate
from core.state_vector import StateVector
from memory.graph import ActionGraph
from process.thought_tools import (
    add_node_classified,
    auto_evidence,
    auto_type,
    elaborate,
    parse_lines,
    rephrase,
    smartdc,
    think,
)


class _FakeGateway:
    """Mock LLMGateway — returns canned responses in order."""

    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.call_count = 0

    def chat(self, user_message, substrate, state, **kwargs):
        self.call_count += 1
        if not self._responses:
            return ""
        return self._responses.pop(0)


class _FailingGateway:
    def chat(self, *a, **kw):
        raise RuntimeError("LLM down")


def _sub_state():
    return Substrate.fresh(), StateVector()


# ── parse_lines ─────────────────────────────────────────────────────────


def testparse_lines_strips_markers_and_short_lines():
    raw = "1. первая хорошая идея\n- вторая хорошая идея\n  \nмало"
    lines = parse_lines(raw, min_len=8, max_n=5)
    assert lines == ["первая хорошая идея", "вторая хорошая идея"]


def testparse_lines_respects_max_n():
    raw = "\n".join(f"идея номер {i} длинная" for i in range(10))
    assert len(parse_lines(raw, max_n=3)) == 3


# ── rephrase ─────────────────────────────────────────────────────────────


def test_rephrase_updates_text_and_embedding():
    graph = ActionGraph()
    encoder = TextEncoder()
    nid = encoder.to_graph_node(graph, "кошки спят днём")
    old_emb = list(graph.get_node(nid).embedding)

    gw = _FakeGateway(["коты отдыхают в светлое время суток"])
    result = rephrase(graph, encoder, gw, *_sub_state(), nid)

    assert result == nid
    n = graph.get_node(nid)
    assert n.text == "коты отдыхают в светлое время суток"
    assert n.extras["rephrase_history"] == ["кошки спят днём"]
    assert list(n.embedding) != old_emb  # re-embedded


def test_rephrase_missing_node_returns_none():
    graph = ActionGraph()
    gw = _FakeGateway(["whatever"])
    assert rephrase(graph, TextEncoder(), gw, *_sub_state(), 99) is None
    assert gw.call_count == 0


def test_rephrase_empty_response_returns_none():
    graph = ActionGraph()
    encoder = TextEncoder()
    nid = encoder.to_graph_node(graph, "исходная мысль")
    gw = _FakeGateway([""])
    assert rephrase(graph, encoder, gw, *_sub_state(), nid) is None
    assert graph.get_node(nid).text == "исходная мысль"  # unchanged


def test_rephrase_llm_error_returns_none():
    graph = ActionGraph()
    encoder = TextEncoder()
    nid = encoder.to_graph_node(graph, "исходная мысль")
    assert rephrase(graph, encoder, _FailingGateway(), *_sub_state(), nid) is None
    assert graph.get_node(nid).text == "исходная мысль"


def test_rephrase_deleted_node_returns_none():
    graph = ActionGraph()
    encoder = TextEncoder()
    nid = encoder.to_graph_node(graph, "мысль")
    graph.delete_node(nid)
    assert rephrase(graph, encoder, _FakeGateway(["x"]), *_sub_state(), nid) is None


# ── elaborate ────────────────────────────────────────────────────────────


def test_elaborate_creates_child_nodes_and_edges():
    graph = ActionGraph()
    encoder = TextEncoder()
    nid = encoder.to_graph_node(graph, "семя для развития")
    gw = _FakeGateway(["первое глубокое развитие\nвторое глубокое развитие"])

    ids = elaborate(graph, encoder, gw, *_sub_state(), nid, n=2)

    assert len(ids) == 2
    for cid in ids:
        child = graph.get_node(cid)
        assert child.type == "elaboration"
        assert child.extras["seed_node_id"] == nid
        assert (nid, cid) in graph.get_edges("branched_from")


def test_elaborate_missing_node_returns_empty():
    graph = ActionGraph()
    gw = _FakeGateway(["a\nb"])
    assert elaborate(graph, TextEncoder(), gw, *_sub_state(), 99) == []
    assert gw.call_count == 0


def test_elaborate_llm_error_returns_empty():
    graph = ActionGraph()
    encoder = TextEncoder()
    nid = encoder.to_graph_node(graph, "семя")
    assert elaborate(graph, encoder, _FailingGateway(), *_sub_state(), nid) == []


# ── think ────────────────────────────────────────────────────────────────


def test_think_creates_sibling_thoughts():
    graph = ActionGraph()
    encoder = TextEncoder()
    nid = encoder.to_graph_node(graph, "исходная идея")
    gw = _FakeGateway([
        "похожая мысль раз\nпохожая мысль два\nпохожая мысль три",
    ])

    ids = think(graph, encoder, gw, *_sub_state(), nid, n=3)

    assert len(ids) == 3
    for cid in ids:
        child = graph.get_node(cid)
        assert child.type == "thought"
        assert child.extras["via"] == "think"
        assert (nid, cid) in graph.get_edges("branched_from")


def test_think_missing_node_returns_empty():
    graph = ActionGraph()
    gw = _FakeGateway(["a\nb\nc"])
    assert think(graph, TextEncoder(), gw, *_sub_state(), 99) == []
    assert gw.call_count == 0


def test_think_llm_error_returns_empty():
    graph = ActionGraph()
    encoder = TextEncoder()
    nid = encoder.to_graph_node(graph, "идея")
    assert think(graph, encoder, _FailingGateway(), *_sub_state(), nid) == []


# ── smartdc ──────────────────────────────────────────────────────────────


def test_smartdc_creates_three_poles_with_signed_edges():
    graph = ActionGraph()
    encoder = TextEncoder()
    nid = encoder.to_graph_node(graph, "кофе полезен", node_type="hypothesis")
    gw = _FakeGateway([
        "кофе бодрит и улучшает фокус",       # thesis
        "кофе вредит сну и повышает тревогу",  # antithesis
        "кофе полезен в меру, вреден в избытке",  # synthesis
    ])

    result = smartdc(graph, encoder, gw, *_sub_state(), nid)

    assert result is not None
    assert gw.call_count == 3
    t, a, s = (
        result["thesis_id"], result["antithesis_id"], result["synthesis_id"],
    )
    assert graph.get_node(t).type == "thesis"
    assert graph.get_node(a).type == "antithesis"
    assert graph.get_node(s).type == "synthesis"
    assert (nid, t) in graph.get_edges("supports")
    assert (nid, a) in graph.get_edges("contradicts")
    assert (nid, s) in graph.get_edges("branched_from")
    assert result["leaning"] in ("for", "against", "neutral")


def test_smartdc_missing_node_returns_none():
    graph = ActionGraph()
    gw = _FakeGateway(["t", "a", "s"])
    assert smartdc(graph, TextEncoder(), gw, *_sub_state(), 99) is None
    assert gw.call_count == 0


def test_smartdc_all_llm_fail_returns_none():
    graph = ActionGraph()
    encoder = TextEncoder()
    nid = encoder.to_graph_node(graph, "гипотеза")
    assert smartdc(graph, encoder, _FailingGateway(), *_sub_state(), nid) is None


def test_smartdc_synthesis_leaning_against_lowers_confidence():
    """Synthesis text == antithesis text → embeds onto the antithesis pole →
    hypothesis confidence is weakened."""
    graph = ActionGraph()
    encoder = TextEncoder()
    nid = encoder.to_graph_node(
        graph, "кофе безусловно полезен", node_type="hypothesis",
        confidence=0.6,
    )
    before = graph.get_node(nid).confidence
    gw = _FakeGateway([
        "кофе даёт энергию и бодрость",        # thesis
        "кофе разрушает сон и нервную систему",  # antithesis
        "кофе разрушает сон и нервную систему",  # synthesis == antithesis
    ])

    result = smartdc(graph, encoder, gw, *_sub_state(), nid)

    assert result["leaning"] == "against"
    assert graph.get_node(nid).confidence < before


def test_smartdc_synthesis_leaning_for_raises_confidence():
    """Synthesis text == thesis text → embeds onto the thesis pole →
    hypothesis confidence is reinforced."""
    graph = ActionGraph()
    encoder = TextEncoder()
    nid = encoder.to_graph_node(
        graph, "кофе безусловно полезен", node_type="hypothesis",
        confidence=0.5,
    )
    before = graph.get_node(nid).confidence
    gw = _FakeGateway([
        "кофе даёт энергию и ясность ума",   # thesis
        "кофе вредит желудку",                # antithesis
        "кофе даёт энергию и ясность ума",   # synthesis == thesis
    ])

    result = smartdc(graph, encoder, gw, *_sub_state(), nid)

    assert result["leaning"] == "for"
    assert graph.get_node(nid).confidence > before


def test_smartdc_returns_numeric_lean_and_tension():
    """lean (synthesis-к-pole differential) and tension (thesis↔antithesis
    proximity) are numeric — they feed pump_bridge's quality metric."""
    graph = ActionGraph()
    encoder = TextEncoder()
    nid = encoder.to_graph_node(
        graph, "гипотеза для проверки", node_type="hypothesis",
    )
    gw = _FakeGateway([
        "аргумент за гипотезу",
        "аргумент против гипотезы",
        "взвешенный синтез позиций",
    ])
    result = smartdc(graph, encoder, gw, *_sub_state(), nid)
    assert isinstance(result["lean"], float)
    assert isinstance(result["tension"], float)
    assert -2.0 <= result["lean"] <= 2.0
    assert -1.0 <= result["tension"] <= 1.0


# ── auto_type / auto_evidence / add_node_classified ──────────────────────


def test_auto_type_parses_llm_response():
    gw = _FakeGateway(["hypothesis 45"])
    t, c = auto_type(gw, *_sub_state(), "возможно кофе бодрит")
    assert t == "hypothesis"
    assert c == 0.45


def test_auto_type_fact_high_confidence():
    gw = _FakeGateway(["fact 90"])
    t, c = auto_type(gw, *_sub_state(), "вода кипит при 100 градусах")
    assert t == "fact"
    assert c == 0.9


def test_auto_type_heuristic_fallback_question():
    gw = _FakeGateway(["неразборчивый бред"])  # unparseable → heuristic
    t, c = auto_type(gw, *_sub_state(), "что такое сознание?")
    assert t == "question"
    assert c == 0.5


def test_auto_type_heuristic_fallback_thought():
    gw = _FakeGateway([""])  # empty → heuristic
    t, c = auto_type(gw, *_sub_state(), "просто какая-то мысль")
    assert t == "thought"
    assert c == 0.5


def test_auto_type_llm_error_falls_back():
    t, c = auto_type(_FailingGateway(), *_sub_state(), "мысль без вопроса")
    assert t == "thought"
    assert c == 0.5


def test_auto_type_empty_text_bails_before_llm():
    gw = _FakeGateway(["fact 90"])
    t, c = auto_type(gw, *_sub_state(), "")
    assert (t, c) == ("thought", 0.5)
    assert gw.call_count == 0


def test_auto_evidence_supports():
    gw = _FakeGateway(["поддерживает 70"])
    rel, strength = auto_evidence(
        gw, *_sub_state(), "кофе полезен", "кофе бодрит",
    )
    assert rel == "supports"
    assert strength == 0.7


def test_auto_evidence_contradicts():
    gw = _FakeGateway(["опровергает 80"])
    rel, strength = auto_evidence(
        gw, *_sub_state(), "кофе полезен", "кофе вредит сну",
    )
    assert rel == "contradicts"
    assert strength == 0.8


def test_auto_evidence_heuristic_negation_fallback():
    rel, strength = auto_evidence(
        _FailingGateway(), *_sub_state(), "кофе полезен", "нет, кофе вредит",
    )
    assert rel == "contradicts"
    assert strength == 0.6


def test_auto_evidence_heuristic_default_supports():
    rel, strength = auto_evidence(
        _FailingGateway(), *_sub_state(), "кофе полезен", "кофе даёт энергию",
    )
    assert rel == "supports"
    assert strength == 0.5


def test_add_node_classified_creates_typed_node():
    graph = ActionGraph()
    encoder = TextEncoder()
    gw = _FakeGateway(["hypothesis 55"])
    nid = add_node_classified(
        graph, encoder, gw, *_sub_state(), "кофе наверное помогает фокусу",
    )
    n = graph.get_node(nid)
    assert n.type == "hypothesis"
    assert n.confidence == 0.55
    assert n.embedding is not None
