"""V1-style bidirectional text↔wave bridge.

Text ingested into ActionGraph + PhaseMemory с snapshot binding.
Recall events surface bound text back when phase patterns match.
"""

import numpy as np

from adapters.text import TextEncoder
from core.phase_memory import PhaseMemory
from core.wave_observer import WaveObserver
from memory.graph import ActionGraph
from process.book_ingest import ingest_text
from sensors.stream import SensorStream


def test_ingest_binds_text_к_phase_snapshot():
    """Each fragment gets bound к current phase via PhaseMemory context."""
    graph = ActionGraph()
    encoder = TextEncoder()
    memory = PhaseMemory()
    phases = np.array([1.0, 2.0, 3.0])
    ingest_text(
        graph, encoder,
        "Первая строка. Вторая строка.",
        source="test",
        phase_memory=memory, current_phases=phases, current_ts=10.0,
    )
    assert len(memory) == 2
    for snap in memory._snapshots:
        assert "text" in snap.context
        assert snap.context["source"] == "test"


def test_ingest_pushes_engagement_sensor_reading():
    graph = ActionGraph()
    encoder = TextEncoder()
    stream = SensorStream()
    ingest_text(
        graph, encoder,
        "Первое длинное предложение. Второе длинное предложение. Третье предложение тоже.",
        sensor_stream=stream, current_ts=5.0,
    )
    readings = stream.recent()
    text_readings = [r for r in readings if r.kind == "text_input"]
    assert len(text_readings) == 3
    for r in text_readings:
        assert r.metrics["engagement_signal"] == 0.7


def test_recall_event_surfaces_bound_text():
    """End-to-end: ingest → tick at same phases → recall fires с text."""
    memory = PhaseMemory()
    obs = WaveObserver(
        memory=memory, recall_min_similarity=0.95,
        recall_min_age_seconds=0.5, record_to_memory=False,
    )
    graph = ActionGraph()
    encoder = TextEncoder()
    pattern = np.array([0.5, 1.5, 2.5])
    # Ingest binds text к this phase pattern
    ingest_text(
        graph, encoder, "Я помню чудное мгновенье.",
        source="pushkin",
        phase_memory=memory, current_phases=pattern, current_ts=0.0,
    )
    # Time advances past min_age
    obs.observe(pattern, ts=5.0)  # warming history
    events = obs.observe(pattern, ts=10.0)
    recall = [e for e in events if e.kind == "recall"]
    assert len(recall) >= 1
    rc = recall[0].context["recalled_context"]
    assert "text" in rc
    assert "помню" in rc["text"]
    assert rc["source"] == "pushkin"


def test_runtime_ingest_binds_text_via_phase_memory():
    from api.runtime import Runtime
    rt = Runtime()
    initial_mem = len(rt.substrate.phase_memory)
    rt.ingest_book(
        "Первое тестовое предложение. Второе предложение тут.", source="rt-test",
    )
    # PhaseMemory grew by 2 bound entries
    assert len(rt.substrate.phase_memory) >= initial_mem + 2
    snaps = list(rt.substrate.phase_memory._snapshots)
    text_bound = [s for s in snaps if s.context.get("text")]
    assert len(text_bound) >= 2


def test_runtime_ingest_pushes_engagement_к_stream():
    from api.runtime import Runtime
    rt = Runtime()
    rt.ingest_book(
        "Первая длинная строка стиха. Вторая строка с подробностями. Третья тоже длинная.",
        source="poetry",
    )
    readings = rt.sensor_stream.recent()
    book_readings = [r for r in readings if r.source == "book_ingest"]
    assert len(book_readings) >= 3
