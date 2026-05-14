"""Polar adapter tests (no real BLE — mock callbacks).

Real BLE integration требует hardware (Polar H10 device). These tests
verify pipeline plumbing: RR callback → buffer + stream push; snapshot
loop computes metrics + pushes к stream.
"""

import time

from adapters.polar import RR_BUFFER_SIZE, SOURCE, PolarH10Adapter
from sensors.stream import SensorStream


def test_adapter_init_clean():
    stream = SensorStream()
    adapter = PolarH10Adapter(stream)
    assert adapter.is_connected is False
    assert adapter.battery_level is None
    assert adapter.rr_buffer == []


def test_on_rr_appends_buffer_and_pushes_stream():
    stream = SensorStream()
    adapter = PolarH10Adapter(stream)
    adapter._on_rr(820.0)
    adapter._on_rr(810.0)
    assert adapter.rr_buffer == [820.0, 810.0]
    readings = stream.recent(kinds={"rr_event"})
    assert len(readings) == 2
    assert readings[0].source == SOURCE
    assert readings[0].metrics["rr"] == 820.0


def test_rr_buffer_max_size():
    stream = SensorStream()
    adapter = PolarH10Adapter(stream)
    for i in range(RR_BUFFER_SIZE + 50):
        adapter._on_rr(800.0 + i)
    assert len(adapter.rr_buffer) == RR_BUFFER_SIZE


def test_hr_callback_extracts_rr_from_tuple():
    stream = SensorStream()
    adapter = PolarH10Adapter(stream)
    # bleakheart unpack=True data shape: ('HR', tstamp_ns, (hr, rr), energy)
    adapter._hr_callback(("HR", 1234567890, (75, 820.0), None))
    assert adapter.rr_buffer == [820.0]


def test_hr_callback_handles_missing_rr():
    stream = SensorStream()
    adapter = PolarH10Adapter(stream)
    adapter._hr_callback(("HR", 1234567890, (75,), None))  # no RR
    assert adapter.rr_buffer == []


def test_push_hrv_snapshot_with_enough_rr():
    stream = SensorStream()
    adapter = PolarH10Adapter(stream)
    # Push 50 varying RR
    for i in range(50):
        adapter._on_rr(800.0 + (i % 5) * 10)
    metrics = adapter.push_hrv_snapshot()
    assert metrics is not None
    assert metrics["rmssd"] is not None
    # Check snapshot reading present in stream
    snapshots = stream.recent(kinds={"hrv_snapshot"})
    assert len(snapshots) == 1
    # Maps metrics к median_baddle.json sensor names
    assert "hrv_rmssd" in snapshots[0].metrics


def test_push_hrv_snapshot_too_few_rr():
    stream = SensorStream()
    adapter = PolarH10Adapter(stream)
    adapter._on_rr(800.0)  # only 1
    assert adapter.push_hrv_snapshot() is None
    assert len(stream.recent(kinds={"hrv_snapshot"})) == 0


def test_pmd_callback_pushes_throttled_activity():
    stream = SensorStream()
    adapter = PolarH10Adapter(stream)
    # mg samples: 1000 ≈ 1g — at rest, magnitude after -1g baseline ≈ 0
    adapter._pmd_callback(("ACC", 0, [(0, 0, 1000)]))
    # mg samples с движением
    adapter._last_acc_push = 0.0  # reset throttle
    adapter._pmd_callback(("ACC", 0, [(2000, 0, 1000)]))
    readings = stream.recent(kinds={"activity"})
    assert len(readings) >= 1
    assert "acc_magnitude" in readings[0].metrics


def test_pmd_callback_throttle_blocks_rapid_pushes():
    stream = SensorStream()
    adapter = PolarH10Adapter(stream)
    adapter._last_acc_push = time.time()  # just pushed
    adapter._pmd_callback(("ACC", 0, [(2000, 0, 1000)]))
    # Throttle blocks
    assert len(stream.recent(kinds={"activity"})) == 0


def test_request_stop_no_op_before_connect():
    """request_stop безопасно вызывать без connect."""
    stream = SensorStream()
    adapter = PolarH10Adapter(stream)
    adapter.request_stop()  # не должен падать
