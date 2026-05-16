"""Phase-tagging — auto-stamp при add_node (Unifying principle move 2).

Per `docs/paradigm.md` § Unifying principle: every new graph node is a
core-sample of substrate **by construction** — `ActionGraph.phase_stamper`
callback (wired by Runtime) attaches `{phases_at_creation, phases_ts,
sync_regime, pattern_health}` to extras at every `add_node` call.

The convergence functions are monkeypatched — these tests check the
auto-stamp wiring, not the LLM generators themselves.
"""

import api.runtime as runtime_mod
from api.runtime import Runtime
from memory.graph import ActionGraph


# ── ActionGraph auto-stamp wiring ────────────────────────────────────────


def test_runtime_wires_phase_stamper():
    """Runtime sets graph.phase_stamper on init — substrate context flows
    into every new node automatically."""
    rt = Runtime()
    assert rt.graph.phase_stamper is not None


def test_add_node_auto_stamps_substrate_context():
    """`graph.add_node` invokes stamper — node gets phases + regime + health
    at creation, без manual `_tag_node_phases` call."""
    rt = Runtime()
    nid = rt.graph.add_node("auto-stamped thought", node_type="thought")
    node = rt.graph.get_node(nid)
    assert "phases_at_creation" in node.extras
    assert "phases_ts" in node.extras
    assert "sync_regime" in node.extras
    assert "pattern_health" in node.extras


def test_standalone_graph_no_stamper_no_stamp():
    """ActionGraph used standalone (tests / book ingest без Runtime) —
    no phase_stamper, no auto-stamp. Node-level extras still work."""
    g = ActionGraph()
    nid = g.add_node("standalone", node_type="thought")
    node = g.get_node(nid)
    assert "phases_at_creation" not in node.extras
    assert "sync_regime" not in node.extras


def test_explicit_extras_override_stamper():
    """Caller's explicit `extras` override stamper's defaults — каллер
    может ставить свои phases / regime values."""
    rt = Runtime()
    custom = {"sync_regime": "CUSTOM", "phases_at_creation": [1.0, 2.0]}
    nid = rt.graph.add_node("override", node_type="thought", extras=custom)
    node = rt.graph.get_node(nid)
    assert node.extras["sync_regime"] == "CUSTOM"
    assert node.extras["phases_at_creation"] == [1.0, 2.0]
    # Non-overridden stamper keys still present.
    assert "pattern_health" in node.extras


# ── scout / pump / collapse wiring ────────────────────────────────────────


def test_scout_output_nodes_auto_stamped(monkeypatch):
    rt = Runtime()

    def fake_scout(graph, *args, **kwargs):
        nid = graph.add_node("scouted thought", node_type="scout_seed")
        return [nid]

    monkeypatch.setattr(runtime_mod, "scout_converge_fn", fake_scout)
    new_ids = rt.scout()
    assert len(new_ids) == 1
    assert "phases_at_creation" in rt.graph.get_node(new_ids[0]).extras


def test_pump_output_nodes_auto_stamped(monkeypatch):
    rt = Runtime()
    seed = rt.graph.add_node("seed", node_type="thought")

    def fake_pump(graph, *args, **kwargs):
        nid = graph.add_node("pumped thought", node_type="pump_thought")
        return [nid]

    monkeypatch.setattr(runtime_mod, "pump_fn", fake_pump)
    new_ids = rt.pump(seed)
    assert len(new_ids) == 1
    assert "phases_at_creation" in rt.graph.get_node(new_ids[0]).extras


def test_collapse_output_nodes_auto_stamped(monkeypatch):
    rt = Runtime()

    def fake_collapse(graph, *args, **kwargs):
        nid = graph.add_node("synthesized", node_type="consolidated")
        return [nid]

    monkeypatch.setattr(runtime_mod, "collapse_converge_fn", fake_collapse)
    new_ids = rt.collapse()
    assert len(new_ids) == 1
    assert "phases_at_creation" in rt.graph.get_node(new_ids[0]).extras
