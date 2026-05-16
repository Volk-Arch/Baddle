"""CognitionLoad (System 1/2 tracker) tests."""

from __future__ import annotations

import pytest

from process.cognition_load import CognitionLoad


# ── Basic tracker ──────────────────────────────────────────────────────────


def test_init_empty():
    cl = CognitionLoad()
    assert cl.system1_load(now=0.0) == 0
    assert cl.system2_load(now=0.0) == 0
    assert cl.system2_pressure(now=0.0) == 0.0


def test_record_system1_increments_count():
    cl = CognitionLoad(window_seconds=60.0)
    cl.record_system1(ts=1.0, kind="wave:focus")
    cl.record_system1(ts=2.0, kind="wave:dissonance")
    assert cl.system1_load(now=10.0) == 2


def test_record_system2_increments_count():
    cl = CognitionLoad(window_seconds=60.0)
    cl.record_system2(ts=1.0, kind="chat:llm")
    cl.record_system2(ts=2.0, kind="scout_manual")
    cl.record_system2(ts=3.0, kind="pump_manual")
    assert cl.system2_load(now=10.0) == 3


def test_window_drops_old_events():
    cl = CognitionLoad(window_seconds=60.0)
    cl.record_system1(ts=0.0, kind="wave:focus")
    cl.record_system1(ts=70.0, kind="wave:dissonance")  # newer
    # Window cutoff at 100 - 60 = 40 → first event dropped
    assert cl.system1_load(now=100.0) == 1


def test_window_keeps_in_range_events():
    cl = CognitionLoad(window_seconds=60.0)
    cl.record_system2(ts=50.0, kind="chat:llm")
    cl.record_system2(ts=99.0, kind="scout_manual")
    assert cl.system2_load(now=100.0) == 2


# ── Pressure / saturation ──────────────────────────────────────────────────


def test_system2_pressure_scales_with_load():
    cl = CognitionLoad(system2_capacity=7, window_seconds=60.0)
    for i in range(3):
        cl.record_system2(ts=i, kind="probe")
    # 3 / 7 ≈ 0.43
    assert abs(cl.system2_pressure(now=10.0) - (3 / 7)) < 1e-6


def test_system2_pressure_saturates_at_one():
    cl = CognitionLoad(system2_capacity=7, window_seconds=60.0)
    for i in range(15):  # well over capacity
        cl.record_system2(ts=i, kind="probe")
    assert cl.system2_pressure(now=20.0) == 1.0


def test_should_defer_llm_above_threshold():
    cl = CognitionLoad(system2_capacity=7, window_seconds=60.0)
    for i in range(6):  # 6/7 ≈ 0.857 > 0.85 default threshold
        cl.record_system2(ts=i, kind="probe")
    assert cl.should_defer_llm(now=10.0) is True


def test_should_defer_llm_below_threshold():
    cl = CognitionLoad(system2_capacity=7, window_seconds=60.0)
    for i in range(2):
        cl.record_system2(ts=i, kind="probe")
    assert cl.should_defer_llm(now=10.0) is False


def test_should_defer_llm_custom_threshold():
    cl = CognitionLoad(system2_capacity=10, window_seconds=60.0)
    for i in range(3):
        cl.record_system2(ts=i, kind="probe")
    # 3/10 = 0.3; defer at 0.25 threshold
    assert cl.should_defer_llm(now=10.0, threshold=0.25) is True
    assert cl.should_defer_llm(now=10.0, threshold=0.5) is False


# ── Snapshot ──────────────────────────────────────────────────────────────


def test_snapshot_includes_all_fields():
    cl = CognitionLoad(window_seconds=60.0, system2_capacity=7)
    cl.record_system1(ts=1.0, kind="wave:focus")
    cl.record_system2(ts=2.0, kind="chat:llm")
    snap = cl.snapshot(now=10.0)
    assert snap["system1_load"] == 1
    assert snap["system2_load"] == 1
    assert snap["system2_capacity"] == 7
    assert "system2_pressure" in snap
    assert snap["window_seconds"] == 60.0
    assert snap["system1_kinds"] == {"wave:focus": 1}
    assert snap["system2_kinds"] == {"chat:llm": 1}


def test_snapshot_kind_histogram():
    cl = CognitionLoad(window_seconds=60.0)
    cl.record_system1(ts=1, kind="wave:focus")
    cl.record_system1(ts=2, kind="wave:focus")
    cl.record_system1(ts=3, kind="wave:recall")
    snap = cl.snapshot(now=10.0)
    assert snap["system1_kinds"] == {"wave:focus": 2, "wave:recall": 1}


# ── Reset ─────────────────────────────────────────────────────────────────


def test_reset_clears_both_buffers():
    cl = CognitionLoad()
    cl.record_system1(ts=1.0, kind="wave:focus")
    cl.record_system2(ts=2.0, kind="chat:llm")
    cl.reset()
    assert cl.system1_load(now=10.0) == 0
    assert cl.system2_load(now=10.0) == 0


# ── Runtime integration ───────────────────────────────────────────────────


def test_runtime_wires_cognition_load():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    assert rt.cognition_load is not None


def test_runtime_state_snapshot_exposes_cognition():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    snap = rt.state_snapshot()
    assert "cognition" in snap
    assert "system1_load" in snap["cognition"]
    assert "system2_load" in snap["cognition"]
    assert "system2_pressure" in snap["cognition"]


def test_runtime_record_helpers_safe_when_no_load():
    """Helpers swallow exceptions so they never break tick chain."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    # Both helpers are no-throw
    rt._record_s1("test_kind")
    rt._record_s2("test_kind")
    snap = rt.cognition_load.snapshot(now=rt.loop.ts)
    assert snap["system1_load"] == 1
    assert snap["system2_load"] == 1


def test_runtime_reset_clears_cognition():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt._record_s1("test")
    rt._record_s2("test")
    rt.reset()
    snap = rt.state_snapshot()
    assert snap["cognition"]["system1_load"] == 0
    assert snap["cognition"]["system2_load"] == 0
