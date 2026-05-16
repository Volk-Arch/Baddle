"""Wave observer event emission tests."""

import numpy as np

from core.wave_observer import WaveEvent, WaveObserver


def test_focus_emitted_after_sustained_high_coherence():
    obs = WaveObserver(focus_threshold=0.85, focus_persist_count=3)
    aligned = np.full(10, np.pi / 3)
    events_1 = obs.observe(aligned, ts=1.0)
    events_2 = obs.observe(aligned, ts=2.0)
    events_3 = obs.observe(aligned, ts=3.0)

    assert not any(e.kind == "focus" for e in events_1 + events_2)
    assert any(e.kind == "focus" for e in events_3)


def test_focus_resets_when_coherence_drops():
    obs = WaveObserver(focus_threshold=0.85, focus_persist_count=3)
    aligned = np.full(10, np.pi / 3)
    spread = np.linspace(0, 2 * np.pi, 10, endpoint=False)

    obs.observe(aligned, ts=1.0)
    obs.observe(aligned, ts=2.0)
    obs.observe(spread, ts=3.0)  # drops coherence, resets counter
    events = obs.observe(aligned, ts=4.0)  # only 1st aligned again
    assert not any(e.kind == "focus" for e in events)


def test_dissonance_emitted_on_coherence_drop():
    obs = WaveObserver(dissonance_drop_threshold=0.3, window_size=3)
    aligned = np.full(10, np.pi / 3)
    spread = np.linspace(0, 2 * np.pi, 10, endpoint=False)

    for ts in range(1, 5):
        obs.observe(aligned, ts=float(ts))

    events = obs.observe(spread, ts=10.0)
    assert any(e.kind == "dissonance" for e in events)


def test_no_events_for_steady_low_coherence():
    obs = WaveObserver()
    rng = np.random.default_rng(0)
    spread = rng.uniform(0, 2 * np.pi, 10)
    all_events: list[WaveEvent] = []
    for ts in range(1, 20):
        all_events.extend(obs.observe(spread, ts=float(ts)))
    assert all_events == []


def test_event_carries_context():
    obs = WaveObserver(focus_threshold=0.85, focus_persist_count=1)
    aligned = np.full(10, np.pi / 3)
    events = obs.observe(aligned, ts=5.0, ctx={"source": "test"})
    focus = next(e for e in events if e.kind == "focus")
    assert focus.context.get("source") == "test"
    assert focus.ts == 5.0
    assert focus.coherence > 0.85


# ── Recall events (PhaseMemory integration) ──────────────────────────────


def test_no_recall_without_memory():
    obs = WaveObserver()  # memory=None
    aligned = np.full(10, np.pi / 3)
    events = obs.observe(aligned, ts=1.0)
    assert not any(e.kind == "recall" for e in events)


def test_recall_emitted_for_old_matching_pattern():
    from core.phase_memory import PhaseMemory

    memory = PhaseMemory()
    obs = WaveObserver(
        memory=memory,
        recall_min_similarity=0.9,
        recall_min_age_seconds=10.0,
    )
    aligned = np.full(10, np.pi / 3)
    # First — recorded; no recall (memory was empty при check)
    events1 = obs.observe(aligned, ts=1.0)
    assert not any(e.kind == "recall" for e in events1)
    # Second — too recent (within min_age=10s)
    events2 = obs.observe(aligned, ts=5.0)
    assert not any(e.kind == "recall" for e in events2)
    # Third — past min_age window
    events3 = obs.observe(aligned, ts=20.0)
    assert any(e.kind == "recall" for e in events3)


def test_recall_event_carries_recalled_metadata():
    from core.phase_memory import PhaseMemory

    memory = PhaseMemory()
    obs = WaveObserver(
        memory=memory,
        recall_min_similarity=0.9,
        recall_min_age_seconds=10.0,
    )
    aligned = np.full(10, np.pi / 3)
    obs.observe(aligned, ts=1.0, ctx={"event": "initial"})
    events = obs.observe(aligned, ts=20.0)
    recall = next(e for e in events if e.kind == "recall")
    assert "similarity" in recall.context
    assert recall.context["recalled_ts"] == 1.0
    assert recall.context["recalled_context"]["event"] == "initial"


def test_memory_records_observed_snapshots():
    """Identical observations consolidate into single weighted entry (no bloat
    от repeated observer firing). Three identical observe() calls → 1 entry,
    weight=3."""
    from core.phase_memory import PhaseMemory

    memory = PhaseMemory()
    obs = WaveObserver(memory=memory)
    obs.observe(np.full(5, 0.5), ts=1.0)
    obs.observe(np.full(5, 0.5), ts=2.0)
    obs.observe(np.full(5, 0.5), ts=3.0)
    assert len(memory) == 1
    assert memory._snapshots[0].weight == 3.0


def test_record_to_memory_false_skips_recording():
    from core.phase_memory import PhaseMemory

    memory = PhaseMemory()
    obs = WaveObserver(memory=memory, record_to_memory=False)
    obs.observe(np.full(5, 0.5), ts=1.0)
    assert len(memory) == 0
