"""Sensor stream + posteriors pipeline tests."""

from core.posteriors import (
    BaddleAxisPosterior,
    SensorCorrelationTracker,
    make_default_posteriors,
)
from sensors.pipeline import (
    update_posteriors_from_reading,
    update_posteriors_from_stream,
)
from sensors.stream import SensorReading, SensorStream


# ── SensorReading + SensorStream ─────────────────────────────────────────


def test_sensor_reading_defaults():
    r = SensorReading(ts=10.0, source="manual", kind="checkin")
    assert r.metrics == {}
    assert r.confidence == 1.0


def test_stream_push_recent():
    s = SensorStream(max_size=100)
    r1 = SensorReading(ts=1.0, source="m", kind="hrv", metrics={"x": 1})
    r2 = SensorReading(ts=2.0, source="m", kind="text", metrics={"y": 2})
    s.push(r1)
    s.push(r2)
    assert len(s) == 2
    assert s.recent() == [r1, r2]


def test_stream_kind_filter():
    s = SensorStream()
    s.push(SensorReading(ts=1.0, source="m", kind="hrv"))
    s.push(SensorReading(ts=2.0, source="m", kind="text"))
    assert [r.kind for r in s.recent(kinds={"hrv"})] == ["hrv"]


def test_stream_source_filter():
    s = SensorStream()
    s.push(SensorReading(ts=1.0, source="polar", kind="hrv"))
    s.push(SensorReading(ts=2.0, source="manual", kind="hrv"))
    assert [r.source for r in s.recent(sources={"polar"})] == ["polar"]


def test_stream_since_filter():
    s = SensorStream()
    s.push(SensorReading(ts=1.0, source="m", kind="k"))
    s.push(SensorReading(ts=10.0, source="m", kind="k"))
    s.push(SensorReading(ts=20.0, source="m", kind="k"))
    result = s.recent(since_seconds=5.0, now=15.0)  # cutoff = 10.0
    assert [r.ts for r in result] == [10.0]


def test_stream_max_size_evicts_oldest():
    s = SensorStream(max_size=3)
    for i in range(5):
        s.push(SensorReading(ts=float(i), source="m", kind="k"))
    assert [r.ts for r in s.recent()] == [2.0, 3.0, 4.0]


def test_stream_clear():
    s = SensorStream()
    s.push(SensorReading(ts=1.0, source="m", kind="k"))
    s.clear()
    assert len(s) == 0


# ── update_posteriors pipeline ───────────────────────────────────────────


def test_update_posteriors_applies_to_relevant_axes():
    posteriors = make_default_posteriors()
    r = SensorReading(
        ts=10.0, source="manual", kind="hrv",
        metrics={"hrv_coherence": 0.8},
    )
    initial_hyst = posteriors["hyst"].mean
    results = update_posteriors_from_reading(r, posteriors)

    # hrv_coherence weighted only к hyst
    assert results["hyst"] is True
    assert posteriors["hyst"].mean != initial_hyst
    assert posteriors["hyst"].evidence_count == 1


def test_update_posteriors_skips_irrelevant_axes():
    posteriors = make_default_posteriors()
    r = SensorReading(
        ts=10.0, source="manual", kind="hrv",
        metrics={"hrv_coherence": 0.8},
    )
    update_posteriors_from_reading(r, posteriors)
    # gain has no hrv_coherence weight → no update
    assert posteriors["gain"].evidence_count == 0


def test_update_posteriors_multi_axis_sensor():
    """hrv_rmssd weighted к hyst (0.7) + damping (0.4) — both update."""
    posteriors = make_default_posteriors()
    r = SensorReading(ts=10.0, source="m", kind="hrv", metrics={"hrv_rmssd": 0.6})
    results = update_posteriors_from_reading(r, posteriors)
    assert results["hyst"] is True
    assert results["damping"] is True


def test_update_posteriors_from_stream_counts():
    posteriors = make_default_posteriors()
    readings = [
        SensorReading(
            ts=float(i), source="m", kind="k",
            metrics={"engagement_signal": 0.7},
        )
        for i in range(5)
    ]
    n = update_posteriors_from_stream(readings, posteriors)
    assert n == 5
    assert posteriors["gain"].evidence_count == 5


def test_update_posteriors_tracker_accumulates():
    """SensorCorrelationTracker updates when reading has metrics."""
    posteriors = make_default_posteriors()
    tracker = SensorCorrelationTracker()
    r = SensorReading(
        ts=10.0, source="m", kind="k",
        metrics={"hrv_coherence": 0.5, "hrv_rmssd": 0.4},
    )
    update_posteriors_from_reading(r, posteriors, tracker=tracker)
    # Pair (hrv_coherence, hrv_rmssd) tracked
    key = tracker._key("hrv_coherence", "hrv_rmssd")
    assert tracker.n.get(key, 0) == 1
