"""Dialog RPE extension к LLM path RAG snaps.

In todo-29 + earlier chunk #12, RPE feedback applied к wave_walk chain snaps
(wave_only path). This extension makes _wave_resonance_lines (called from
both chat.py setup AND llm_gateway.chat for prompt context) also set
runtime._last_chain_snap_refs as a side effect — so when the next user
message arrives, LTP/LTD reaches the snaps that influenced LLM response too.
"""

from __future__ import annotations

import numpy as np

from api.runtime import Runtime
from core.phase_memory import PhaseSnapshot
from process.llm_gateway import _wave_resonance_lines


def _stamp(memory, *, phases, text, ts=0.0, source="user"):
    memory._snapshots.append(PhaseSnapshot(
        phases=np.asarray(phases, dtype=float),
        ts=float(ts),
        context={"text": text, "source": source},
        weight=1.0,
    ))


def test_wave_resonance_lines_populates_chain_refs():
    """_wave_resonance_lines should expose retrieved snap refs through
    runtime._last_chain_snap_refs так dialog RPE LTP/LTD reaches them
    on the next user message."""
    rt = Runtime(auto_load=False)
    rt.wave_only_global = True
    memory = rt.substrate.phase_memory

    # Prime — need ≥3 snaps for the function к compute resonance.
    from adapters.phase_text import PhaseTextAdapter, TEXT_PHASE_DIM
    adapter = PhaseTextAdapter(n_phases=TEXT_PHASE_DIM, projection_seed=42)
    rt._resonance_text_adapter = adapter
    anchor = adapter.encode("relevant topic", rt.text_encoder)
    anchor = np.asarray(anchor, dtype=float) % (2 * np.pi)
    rng = np.random.default_rng(3)
    for i in range(4):
        # Near-anchor snaps → high similarity → will be picked.
        ph = (anchor + rng.normal(0, 0.1, TEXT_PHASE_DIM)) % (2 * np.pi)
        _stamp(memory, phases=ph, text=f"close memory {i}", ts=float(i))

    # Pre-condition: chain refs empty
    rt._last_chain_snap_refs = []
    lines = _wave_resonance_lines(
        "relevant topic", rt, rt.substrate, rt.text_encoder,
        top_k=3, min_similarity=0.0,
    )
    # Confirm lines surfaced
    assert lines, "expected non-empty resonance lines"
    # Side-effect: refs now populated с retrieved snaps
    assert len(rt._last_chain_snap_refs) > 0, (
        "chain refs не populated as side effect"
    )
    assert len(rt._last_chain_snap_refs) <= 3   # top_k cap
    # Refs are real PhaseSnapshot objects, не just dicts
    for snap in rt._last_chain_snap_refs:
        assert isinstance(snap, PhaseSnapshot)


def test_ltp_reaches_llm_path_snaps_via_chain_refs():
    """After _wave_resonance_lines populates refs, apply positive dialog RPE
    → those snaps' weights rise. This was the missing piece от LLM path."""
    rt = Runtime(auto_load=False)
    rt.wave_only_global = True
    memory = rt.substrate.phase_memory

    # Prime — 3+ snaps so wave_resonance has rest pool.
    from adapters.phase_text import PhaseTextAdapter, TEXT_PHASE_DIM
    adapter = PhaseTextAdapter(n_phases=TEXT_PHASE_DIM, projection_seed=42)
    rt._resonance_text_adapter = adapter
    anchor = adapter.encode("topic A", rt.text_encoder)
    anchor = np.asarray(anchor, dtype=float) % (2 * np.pi)
    rng = np.random.default_rng(5)
    for i in range(4):
        ph = (anchor + rng.normal(0, 0.1, TEXT_PHASE_DIM)) % (2 * np.pi)
        _stamp(memory, phases=ph, text=f"snap {i}", ts=float(i))

    # Retrieve — sets refs
    _wave_resonance_lines("topic A", rt, rt.substrate, rt.text_encoder,
                          top_k=3, min_similarity=0.0)
    refs = list(rt._last_chain_snap_refs)
    assert refs

    weights_before = [snap.weight for snap in refs]
    # Simulate prior substrate response + positive user follow-up.
    rt._last_response_phases = np.zeros(64)
    rt._apply_dialog_feedback(1.0)   # full positive RPE → centered delta=+0.5
    weights_after = [snap.weight for snap in refs]
    for w_before, w_after in zip(weights_before, weights_after):
        assert w_after > w_before
