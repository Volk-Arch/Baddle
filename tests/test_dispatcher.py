"""Generic Dispatcher tests."""

from core.wave_observer import WaveEvent
from memory.graph import ActionGraph
from process.dispatcher import Dispatcher, Signal, signal_from_wave_event


def make_signal(kind: str = "dissonance", ts: float = 10.0, urgency: float = 0.8):
    return Signal(kind=kind, ts=ts, urgency=urgency, source="test")


# ── Signal dataclass + converter ─────────────────────────────────────────


def test_signal_dataclass_defaults():
    s = Signal(kind="dissonance", ts=10.0)
    assert s.urgency == 0.5
    assert s.expires_at is None
    assert s.context == {}


def test_signal_from_wave_event_dissonance():
    evt = WaveEvent(kind="dissonance", ts=10.0, coherence=0.2, context={"foo": 1})
    sig = signal_from_wave_event(evt)
    assert sig.kind == "dissonance"
    assert sig.urgency == 0.8
    assert sig.context["coherence"] == 0.2
    assert sig.context["foo"] == 1
    assert sig.source == "wave_observer"


def test_signal_from_wave_event_focus_lower_urgency():
    evt = WaveEvent(kind="focus", ts=10.0, coherence=0.9)
    sig = signal_from_wave_event(evt)
    assert sig.urgency == 0.4


def test_signal_from_unknown_event_default_urgency():
    evt = WaveEvent(kind="weird_new_kind", ts=10.0, coherence=0.5)
    sig = signal_from_wave_event(evt)
    assert sig.urgency == 0.5


# ── Dispatcher commit + policy ──────────────────────────────────────────


def test_dispatcher_commits_signal():
    d = Dispatcher()
    assert d.receive(make_signal(ts=10.0)) is True
    assert len(d._recent_committed) == 1


def test_throttle_per_kind_blocks_then_allows():
    d = Dispatcher(throttle_per_kind_seconds=30.0, dedup_window_seconds=0.0)
    assert d.receive(make_signal(kind="dissonance", ts=10.0)) is True
    assert d.receive(make_signal(kind="dissonance", ts=20.0)) is False  # within 30s
    assert d.receive(make_signal(kind="dissonance", ts=45.0)) is True   # after 30s


def test_different_kinds_independent_throttle():
    d = Dispatcher(throttle_per_kind_seconds=30.0, dedup_window_seconds=0.0)
    assert d.receive(make_signal(kind="dissonance", ts=10.0)) is True
    assert d.receive(make_signal(kind="focus", ts=11.0)) is True


def test_expiry_drops_late_signal():
    d = Dispatcher()
    s = Signal(kind="dissonance", ts=20.0, expires_at=15.0)  # ts after expiry
    assert d.receive(s) is False


def test_expiry_none_means_no_expiry():
    d = Dispatcher()
    s = Signal(kind="dissonance", ts=1000.0, expires_at=None)
    assert d.receive(s) is True


def test_dedup_within_window():
    d = Dispatcher(throttle_per_kind_seconds=0.0, dedup_window_seconds=60.0)
    assert d.receive(make_signal(kind="dissonance", ts=10.0)) is True
    assert d.receive(make_signal(kind="dissonance", ts=20.0)) is False  # dedup'd


def test_dedup_outside_window_passes():
    d = Dispatcher(throttle_per_kind_seconds=0.0, dedup_window_seconds=60.0)
    assert d.receive(make_signal(kind="dissonance", ts=10.0)) is True
    assert d.receive(make_signal(kind="dissonance", ts=75.0)) is True


def test_rate_limit_global():
    d = Dispatcher(
        throttle_per_kind_seconds=0.0,
        dedup_window_seconds=0.0,
        max_signals_per_minute=3,
    )
    for i in range(3):
        assert d.receive(Signal(kind=f"k{i}", ts=10.0 + i * 0.1)) is True
    assert d.receive(Signal(kind="k99", ts=10.5)) is False


def test_rate_limit_releases_after_minute():
    d = Dispatcher(
        throttle_per_kind_seconds=0.0,
        dedup_window_seconds=0.0,
        max_signals_per_minute=2,
    )
    d.receive(Signal(kind="k1", ts=10.0))
    d.receive(Signal(kind="k2", ts=11.0))
    # 12s later — still within minute, rate limit holds
    assert d.receive(Signal(kind="k3", ts=12.0)) is False
    # 80s later — rate-limit window slid; k1+k2 outside
    assert d.receive(Signal(kind="k3", ts=80.0)) is True


# ── Graph integration ────────────────────────────────────────────────────


def test_commit_writes_signal_node_к_graph():
    graph = ActionGraph()
    d = Dispatcher(graph=graph)
    d.receive(make_signal(kind="dissonance", ts=10.0, urgency=0.7))
    assert len(graph.nodes) == 1
    node = graph.nodes[0]
    assert node.type == "signal"
    assert node.topic == "dissonance"
    assert node.confidence == 0.7
    assert node.extras["kind"] == "dissonance"
    assert node.extras["urgency"] == 0.7


def test_dropped_signal_does_not_write_to_graph():
    graph = ActionGraph()
    d = Dispatcher(graph=graph, throttle_per_kind_seconds=30.0)
    d.receive(make_signal(ts=10.0))  # 1st commits
    d.receive(make_signal(ts=20.0))  # throttled
    assert len(graph.nodes) == 1


def test_no_graph_still_commits_in_memory():
    d = Dispatcher(graph=None)
    assert d.receive(make_signal(ts=10.0)) is True
    assert len(d._recent_committed) == 1


# ── Observability ────────────────────────────────────────────────────────


def test_recent_committed_filter():
    d = Dispatcher(throttle_per_kind_seconds=0.0, dedup_window_seconds=0.0)
    d.receive(Signal(kind="k1", ts=10.0))
    d.receive(Signal(kind="k2", ts=50.0))
    d.receive(Signal(kind="k3", ts=100.0))
    recent = d.recent_committed(since_seconds=60.0, now=100.0)
    assert {s.kind for s in recent} == {"k2", "k3"}


def test_stats_by_kind():
    d = Dispatcher(throttle_per_kind_seconds=0.0, dedup_window_seconds=0.0)
    d.receive(Signal(kind="dissonance", ts=10.0))
    d.receive(Signal(kind="focus", ts=11.0))
    d.receive(Signal(kind="dissonance", ts=42.0))
    stats = d.stats()
    assert stats["committed_total"] == 3
    assert stats["by_kind"]["dissonance"] == 2
    assert stats["by_kind"]["focus"] == 1


# ── End-to-end ──────────────────────────────────────────────────────────


def test_wave_event_through_dispatcher_to_graph():
    """E2E: WaveEvent → signal_from_wave_event → Dispatcher → ActionGraph."""
    graph = ActionGraph()
    d = Dispatcher(graph=graph)
    evt = WaveEvent(kind="dissonance", ts=10.0, coherence=0.2)
    sig = signal_from_wave_event(evt)
    assert d.receive(sig) is True
    assert len(graph.nodes) == 1
    assert graph.nodes[0].extras["context"]["coherence"] == 0.2
