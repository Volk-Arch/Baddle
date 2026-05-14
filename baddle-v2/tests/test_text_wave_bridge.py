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


# ── V1-style PhaseTextAdapter + ingest_book full pipeline ──────────────


def test_adapter_text_to_phases_deterministic():
    from adapters.phase_text import PhaseTextAdapter
    from adapters.text import TextEncoder
    enc = TextEncoder()
    a = PhaseTextAdapter(n_phases=3)
    p1 = a.encode("Привет мир тестовое предложение.", enc)
    p2 = a.encode("Привет мир тестовое предложение.", enc)
    assert p1.shape == (3,)
    np.testing.assert_array_almost_equal(p1, p2)
    # In [0, 2π]
    assert (p1 >= 0).all() and (p1 <= 2 * np.pi).all()


def test_adapter_different_text_different_phases():
    from adapters.phase_text import PhaseTextAdapter
    from adapters.text import TextEncoder
    enc = TextEncoder()
    a = PhaseTextAdapter(n_phases=3)
    p1 = a.encode("Кот сидит на крыше дома.", enc)
    p2 = a.encode("Программирование на питоне в среду.", enc)
    # Semantically very different sentences → distinct phase vectors
    assert not np.allclose(p1, p2, atol=0.05)


def test_runtime_ingest_book_distinct_fragment_phases():
    """V1-style: каждое предложение даёт собственный phase pattern в memory."""
    from api.runtime import Runtime
    rt = Runtime()
    rt.ingest_book(
        "Кот сидит на крыше и смотрит вдаль. "
        "Программирование требует терпения и аккуратности. "
        "Закат окрашивает облака в розовый цвет.",
        source="distinct-test",
    )
    snaps = [
        s for s in rt.substrate.phase_memory._snapshots
        if s.context.get("source") == "distinct-test"
    ]
    assert len(snaps) >= 3
    # All snapshots should have distinct body phases (different text → different phases)
    bodies = [s.phases[:3] for s in snaps]
    for i in range(len(bodies)):
        for j in range(i + 1, len(bodies)):
            assert not np.allclose(bodies[i], bodies[j], atol=0.01), (
                f"Fragments {i} and {j} have identical phases — adapter failed"
            )


def test_runtime_ingest_book_changes_couplings_w():
    """Hebbian boost during ingestion → coupling matrix visibly evolves."""
    from api.runtime import Runtime
    rt = Runtime()
    w_before = rt.substrate.couplings.w.copy()
    rt.ingest_book(
        "Одно длинное предложение для теста. "
        "Другое длинное предложение для теста. "
        "Третье длинное предложение для теста.",
        source="hebbian-test",
    )
    w_after = rt.substrate.couplings.w
    delta = np.abs(w_after - w_before)
    # Boosted lr=0.005 × 3 fragments → noticeable changes (≥ 1e-4 на средний элемент)
    assert delta.mean() > 1e-4, (
        f"Couplings W barely changed (mean Δ={delta.mean():.2e}) — Hebbian boost failed"
    )


def test_runtime_ingest_book_distinct_timestamps():
    """Each fragment получает свой timestamp — tick между ними advances loop.ts."""
    from api.runtime import Runtime
    rt = Runtime()
    rt.ingest_book(
        "Первое предложение для timestamp теста. "
        "Второе предложение для timestamp теста. "
        "Третье предложение для timestamp теста.",
        source="ts-test",
    )
    snaps = [
        s for s in rt.substrate.phase_memory._snapshots
        if s.context.get("source") == "ts-test"
    ]
    ts_list = [s.ts for s in snaps]
    # With ticks_per_fragment=1, dt=0.05 — каждый fragment advances ts на ~0.05
    assert len(set(ts_list)) == len(ts_list), (
        f"Timestamps not unique: {ts_list}"
    )


def test_wave_thinking_min_age_excludes_self_match():
    """Top resonance не должен возвращать только-что записанный snapshot."""
    from api.runtime import Runtime
    rt = Runtime()
    # Seed ингест — generates snapshots
    rt.ingest_book(
        "Предложение для memory seeding теста. "
        "Ещё одно предложение для теста.",
        source="seed",
    )
    # Immediate wave_thinking — recent ingest snapshots should be filtered out
    out = rt.wave_thinking(top_k=5, min_age_seconds=10.0)
    for m in out["matches"]:
        assert m["age_seconds"] >= 10.0, (
            f"min_age filter failed: got age={m['age_seconds']}"
        )
    for tm in out["text_matches"]:
        assert tm["age_seconds"] >= 10.0
