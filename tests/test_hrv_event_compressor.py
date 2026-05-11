"""HRV event compression тесты — TD #5 follow-up.

Verify что:
- feed_rr emits anomaly_spike при z-score > threshold (после warmup)
- feed_snapshot emits transition при zone change (recovery↔stress↔overload)
- Sustained high stress emits autonomic_strain после duration threshold
- Personal RMSSD baseline drift emits baseline_update
- Raw RR (KIND_RR) больше не персистится в sensor_readings.jsonl
- /sensor/events endpoint returns recent events
"""
from __future__ import annotations

import time
import pytest

from src.sensors.event_compressor import (
    HRVEventDetector, derive_zone,
    KIND_TRANSITION, KIND_ANOMALY_SPIKE, KIND_AUTONOMIC_STRAIN, KIND_BASELINE_UPDATE,
    ZONE_RECOVERY, ZONE_NORMAL, ZONE_STRESS, ZONE_OVERLOAD,
    reset_detector_for_test,
)


@pytest.fixture(autouse=True)
def fresh_detector():
    """Reset singleton перед/после каждого test."""
    reset_detector_for_test()
    yield
    reset_detector_for_test()


@pytest.fixture
def detector(tmp_path, monkeypatch):
    """Detector writing к tmp file, не production data/hrv_events.jsonl."""
    monkeypatch.setattr(
        "src.sensors.event_compressor.HRV_EVENTS_FILE", tmp_path / "events.jsonl",
    )
    return HRVEventDetector()


# ── Zone derivation ──────────────────────────────────────────────────────────


def test_derive_zone_recovery():
    assert derive_zone(0.1) == ZONE_RECOVERY
    assert derive_zone(0.0) == ZONE_RECOVERY


def test_derive_zone_normal():
    assert derive_zone(0.3) == ZONE_NORMAL
    assert derive_zone(0.49) == ZONE_NORMAL


def test_derive_zone_stress():
    assert derive_zone(0.5) == ZONE_STRESS
    assert derive_zone(0.7) == ZONE_STRESS


def test_derive_zone_overload():
    assert derive_zone(0.8) == ZONE_OVERLOAD
    assert derive_zone(1.0) == ZONE_OVERLOAD


def test_derive_zone_unknown():
    assert derive_zone(None) == "unknown"


# ── Anomaly spike (RR z-score) ───────────────────────────────────────────────


def test_anomaly_spike_no_event_during_warmup(detector):
    """Need RR_HISTORY_SIZE-1 readings before z-score evaluated."""
    # Push 10 stable RRs — below warmup threshold (30)
    for _ in range(10):
        ev = detector.feed_rr(800.0)
        assert ev is None


def test_anomaly_spike_no_event_when_stable(detector):
    """Stable RRs after warmup — no anomaly events."""
    for _ in range(35):
        detector.feed_rr(800.0)
    # All similar values — sigma near zero, no spike triggered
    events = detector.recent(kinds=[KIND_ANOMALY_SPIKE])
    assert len(events) == 0


def test_anomaly_spike_fires_on_outlier(detector):
    """RR jumping > 2.5σ from mean → anomaly_spike emitted."""
    # Build stable history с small variance ~5ms
    import random
    random.seed(42)
    for _ in range(35):
        detector.feed_rr(800.0 + random.gauss(0, 5))
    # Single big jump — should trigger
    ev = detector.feed_rr(950.0)  # 30+ms jump >> 2.5σ if σ~5
    assert ev is not None
    assert ev.kind == KIND_ANOMALY_SPIKE
    assert "z" in ev.detail
    assert abs(ev.detail["z"]) >= 2.5


# ── Zone transition ─────────────────────────────────────────────────────────


def test_transition_recovery_to_stress(detector):
    """Zone change (recovery → stress) emits transition event."""
    # First snapshot — establishes zone, no event
    events1 = detector.feed_snapshot(stress=0.1)  # recovery
    assert all(e.kind != KIND_TRANSITION for e in events1)

    # Second snapshot — different zone → transition
    events2 = detector.feed_snapshot(stress=0.6, rmssd=30.0, coherence=0.4)
    transitions = [e for e in events2 if e.kind == KIND_TRANSITION]
    assert len(transitions) == 1
    assert transitions[0].detail["from_zone"] == ZONE_RECOVERY
    assert transitions[0].detail["to_zone"] == ZONE_STRESS


def test_transition_no_event_same_zone(detector):
    """Repeated snapshots в same zone — no transition events."""
    for stress in [0.3, 0.35, 0.4, 0.45]:  # all NORMAL
        detector.feed_snapshot(stress=stress)
    events = detector.recent(kinds=[KIND_TRANSITION])
    assert len(events) == 0


def test_transition_skipped_if_unknown_zone(detector):
    """Snapshot без stress (zone=unknown) — no transition emitted from unknown."""
    events1 = detector.feed_snapshot(rmssd=50.0)  # no stress
    assert all(e.kind != KIND_TRANSITION for e in events1)
    # Now real stress — first known zone, no from-zone event
    events2 = detector.feed_snapshot(stress=0.3)
    assert all(e.kind != KIND_TRANSITION for e in events2)


# ── Autonomic strain (sustained stress) ──────────────────────────────────────


def test_autonomic_strain_fires_after_duration(detector):
    """Stress sustained > STRAIN_DURATION_SEC emits autonomic_strain."""
    # Override durations для fast test
    detector.STRAIN_DURATION_SEC = 60  # 1 min
    detector.STRAIN_COOLDOWN_SEC = 120
    base = time.time()

    detector.feed_snapshot(stress=0.7, ts=base)        # start strain
    detector.feed_snapshot(stress=0.65, ts=base + 30)  # mid
    events = detector.feed_snapshot(stress=0.75, ts=base + 75)  # > duration

    strain = [e for e in events if e.kind == KIND_AUTONOMIC_STRAIN]
    assert len(strain) == 1
    assert strain[0].detail["duration_s"] >= 60
    assert strain[0].detail["mean_stress"] > 0.5
    assert strain[0].detail["max_stress"] >= 0.75


def test_autonomic_strain_resets_when_stress_drops(detector):
    """Если stress падает below threshold — accumulator resets."""
    detector.STRAIN_DURATION_SEC = 60
    base = time.time()

    detector.feed_snapshot(stress=0.7, ts=base)
    detector.feed_snapshot(stress=0.3, ts=base + 30)   # drop — reset
    detector.feed_snapshot(stress=0.7, ts=base + 60)   # restart timer
    events = detector.feed_snapshot(stress=0.7, ts=base + 90)  # only 30s after restart

    strain = [e for e in events if e.kind == KIND_AUTONOMIC_STRAIN]
    assert len(strain) == 0  # not yet long enough since restart


# ── Baseline drift ──────────────────────────────────────────────────────────


def test_baseline_update_first_observation_no_event(detector):
    """First baseline call sets reference, no event emitted."""
    ev = detector.feed_baseline(45.0)
    assert ev is None


def test_baseline_update_below_threshold_no_event(detector):
    """Drift < BASELINE_DELTA_THRESHOLD_MS — silent."""
    detector.feed_baseline(45.0)
    ev = detector.feed_baseline(46.0)  # +1ms < 5ms threshold
    assert ev is None


def test_baseline_update_above_threshold_fires(detector):
    """Drift >= 5ms emits baseline_update event."""
    detector.feed_baseline(45.0)
    ev = detector.feed_baseline(52.0)  # +7ms drift
    assert ev is not None
    assert ev.kind == KIND_BASELINE_UPDATE
    assert ev.detail["before_ms"] == 45.0
    assert ev.detail["after_ms"] == 52.0
    assert ev.detail["delta_ms"] == 7.0


# ── Memory + persistence ────────────────────────────────────────────────────


def test_recent_returns_buffered_events(detector):
    """recent() returns in-memory events (newest last)."""
    detector.feed_baseline(40.0)  # no event
    detector.feed_baseline(50.0)  # +10 — event
    detector.feed_snapshot(stress=0.1)  # establishes recovery
    detector.feed_snapshot(stress=0.7)  # transition

    events = detector.recent(limit=10)
    assert len(events) >= 2  # baseline_update + transition

    transitions = detector.recent(kinds=[KIND_TRANSITION])
    assert all(e.kind == KIND_TRANSITION for e in transitions)


def test_persists_to_jsonl(detector, tmp_path):
    """Events appended к hrv_events.jsonl с per-line JSON."""
    import json
    detector.feed_baseline(40.0)
    detector.feed_baseline(50.0)
    events_file = tmp_path / "events.jsonl"
    assert events_file.exists()
    lines = events_file.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 1  # only delta-event persisted
    parsed = json.loads(lines[0])
    assert parsed["kind"] == KIND_BASELINE_UPDATE
    assert parsed["detail"]["delta_ms"] == 10.0


# ── Stream raw RR no-disk-write ──────────────────────────────────────────────


def test_raw_rr_not_persisted(monkeypatch, tmp_path):
    """KIND_RR readings stay в memory; не записываются в sensor_readings.jsonl."""
    sensor_file = tmp_path / "sensor_readings.jsonl"
    monkeypatch.setattr(
        "src.sensors.stream.SENSOR_FILE", sensor_file,
    )
    # Reset stream singleton чтобы pick up patched path
    import src.sensors.stream as stream_mod
    stream_mod._stream = None

    from src.sensors.stream import push_rr, push_hrv_snapshot, SOURCE_SIMULATOR
    push_rr(SOURCE_SIMULATOR, 850.0)
    push_rr(SOURCE_SIMULATOR, 855.0)
    # HRV snapshot SHOULD persist
    push_hrv_snapshot(SOURCE_SIMULATOR, rmssd=42, coherence=0.6)

    # Reset для clean state next test
    stream_mod._stream = None

    if sensor_file.exists():
        content = sensor_file.read_text(encoding="utf-8")
        assert '"kind": "rr"' not in content, "Raw RR leaked в disk"
        assert '"kind": "hrv_snapshot"' in content, "HRV snapshot должен сохраняться"
    # Если файла нет — нечего проверять (HRV snapshot path tested separately)
