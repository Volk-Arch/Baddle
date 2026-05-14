"""Phase-tagging of autonomous-generator outputs (Phase 3g chunk 1).

`_tag_node_phases` tagged chat nodes only; Phase 3g extends it к the
scout / pump / collapse / REM outputs so those nodes are findable via
WaveBridge too. The convergence functions are monkeypatched — this tests
the Runtime *wiring*, not the LLM generators themselves.
"""

import api.runtime as runtime_mod
from api.runtime import Runtime


# ── _tag_nodes_phases helper ──────────────────────────────────────────────


def test_tag_nodes_phases_tags_each():
    rt = Runtime()
    ids = [
        rt.graph.add_node(f"мысль {i}", node_type="thought")
        for i in range(3)
    ]
    rt._tag_nodes_phases(ids)
    for nid in ids:
        node = rt.graph.get_node(nid)
        assert "phases_at_creation" in node.extras
        assert "phases_ts" in node.extras


def test_tag_nodes_phases_handles_none_and_empty():
    rt = Runtime()
    rt._tag_nodes_phases(None)   # must not raise
    rt._tag_nodes_phases([])


def test_tag_nodes_phases_skips_invalid_ids():
    rt = Runtime()
    # -1 (sentinel) and a missing id — _tag_node_phases skips both silently
    rt._tag_nodes_phases([-1, 9999])


# ── scout / pump / collapse wiring ────────────────────────────────────────


def test_scout_tags_output_nodes(monkeypatch):
    rt = Runtime()

    def fake_scout(graph, *args, **kwargs):
        nid = graph.add_node("scouted thought", node_type="scout_seed")
        return [nid]

    monkeypatch.setattr(runtime_mod, "scout_converge_fn", fake_scout)
    new_ids = rt.scout()
    assert len(new_ids) == 1
    assert "phases_at_creation" in rt.graph.get_node(new_ids[0]).extras


def test_pump_tags_output_nodes(monkeypatch):
    rt = Runtime()
    seed = rt.graph.add_node("seed", node_type="thought")

    def fake_pump(graph, *args, **kwargs):
        nid = graph.add_node("pumped thought", node_type="pump_thought")
        return [nid]

    monkeypatch.setattr(runtime_mod, "pump_fn", fake_pump)
    new_ids = rt.pump(seed)
    assert len(new_ids) == 1
    assert "phases_at_creation" in rt.graph.get_node(new_ids[0]).extras


def test_collapse_tags_output_nodes(monkeypatch):
    rt = Runtime()

    def fake_collapse(graph, *args, **kwargs):
        nid = graph.add_node("synthesized", node_type="consolidated")
        return [nid]

    monkeypatch.setattr(runtime_mod, "collapse_converge_fn", fake_collapse)
    new_ids = rt.collapse()
    assert len(new_ids) == 1
    assert "phases_at_creation" in rt.graph.get_node(new_ids[0]).extras
