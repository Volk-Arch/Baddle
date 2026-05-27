"""Scout/pump outputs entering wave-memory.

Substrate's autonomic thoughts now encode в both organs:
- graph (semantic, already had)
- phase_memory (felt-context recall, new)

So «помню как-то думал об этом» works when state resonates с the moment of
the autonomic thought, не only when query semantically matches it.
"""

from __future__ import annotations

import numpy as np

from api.runtime import Runtime


def test_ingest_autonomic_to_wave_populates_phase_memory():
    """Manually-created scout-class nodes → _ingest_autonomic_to_wave →
    phase_memory snapshots с source='scout_seed'."""
    rt = Runtime(auto_load=False)
    rt.wave_only_global = True

    # Pre-condition: phase_memory empty
    assert len(rt.substrate.phase_memory) == 0

    # Create a couple of scout-class nodes manually (avoids running an LLM).
    nid1 = rt.text_encoder.to_graph_node(
        rt.graph, "случайная мысль про эмерджентность",
        node_type="scout_seed", topic="probe", confidence=0.5,
    )
    nid2 = rt.text_encoder.to_graph_node(
        rt.graph, "ещё одна мысль про химию substrate",
        node_type="scout_seed", topic="probe", confidence=0.5,
    )

    rt._ingest_autonomic_to_wave([nid1, nid2], source="scout_seed")

    # Each text split by sentences (1 sentence each ≥3 chars) → ≥1 snapshot each.
    snaps = [
        s for s in rt.substrate.phase_memory._snapshots
        if (s.context or {}).get("source") == "scout_seed"
    ]
    assert len(snaps) >= 2
    # Texts preserved
    texts = {(s.context or {}).get("text", "") for s in snaps}
    assert any("эмерджентность" in t for t in texts)
    assert any("substrate" in t for t in texts)


def test_ingest_empty_or_none_safely():
    """Edge cases — empty list, None, ids of deleted nodes — все no-op."""
    rt = Runtime(auto_load=False)
    rt.wave_only_global = True
    before = len(rt.substrate.phase_memory)

    rt._ingest_autonomic_to_wave([], source="scout_seed")
    rt._ingest_autonomic_to_wave(None, source="scout_seed")
    rt._ingest_autonomic_to_wave([99999], source="scout_seed")  # non-existent id

    after = len(rt.substrate.phase_memory)
    assert after == before


def test_pump_thought_source_tagged():
    """Pump path tags с source='pump_thought' separately от scout."""
    rt = Runtime(auto_load=False)
    rt.wave_only_global = True
    nid = rt.text_encoder.to_graph_node(
        rt.graph, "мысль расширения через pump",
        node_type="pump_thought", topic="probe", confidence=0.5,
    )
    rt._ingest_autonomic_to_wave([nid], source="pump_thought")

    sources = {
        (s.context or {}).get("source") for s in rt.substrate.phase_memory._snapshots
    }
    assert "pump_thought" in sources
