"""HRV phase extraction tests."""

import math

from adapters.hrv_phase import (
    breath_phase_from_rr,
    extract_hrv_phases,
    hr_phase_from_rr,
)


def test_hr_phase_advances_per_beat():
    """Each beat → 2π phase advance."""
    phase0 = 0.0
    phase1 = hr_phase_from_rr([800.0], current_phase=phase0)
    # 1 beat = 2π → wraps к 0
    assert abs(phase1) < 1e-9 or abs(phase1 - 2 * math.pi) < 1e-9


def test_hr_phase_3_beats():
    """3 beats from 0 → 6π ≈ 0 mod 2π."""
    phase = hr_phase_from_rr([800, 800, 800], current_phase=0.0)
    assert phase < 1e-9 or abs(phase - 2 * math.pi) < 1e-9


def test_hr_phase_partial_continuation():
    """Phase continues от current_phase + N×2π."""
    initial = math.pi / 3
    phase = hr_phase_from_rr([800], current_phase=initial)
    # Plus 2π wraps to same angle
    assert abs(phase - initial) < 1e-9


def test_hr_phase_empty_rr_returns_current():
    assert hr_phase_from_rr([], current_phase=math.pi) == math.pi


def test_hr_phase_in_range():
    """Result всегда в [0, 2π)."""
    phase = hr_phase_from_rr([800] * 100, current_phase=0.0)
    assert 0 <= phase < 2 * math.pi


def test_breath_phase_too_short_returns_none():
    assert breath_phase_from_rr([800, 810]) is None


def test_breath_phase_with_oscillation():
    """RR с modulation в breath band → valid phase."""
    # Simulate breath modulation ~0.25 Hz at 4Hz sampling
    rr = [800 + 50 * math.sin(2 * math.pi * i / 16) for i in range(80)]
    phase = breath_phase_from_rr(rr)
    assert phase is not None
    assert 0 <= phase < 2 * math.pi


def test_extract_hrv_phases_returns_both():
    rr = [800 + 30 * math.sin(2 * math.pi * i / 16) for i in range(50)]
    phases = extract_hrv_phases(rr, hr_phase_prev=0.0)
    assert "hr_phase" in phases
    assert "breath_phase" in phases
    assert phases["hr_phase"] is not None


def test_extract_hrv_phases_empty():
    phases = extract_hrv_phases([])
    assert phases["hr_phase"] == 0.0  # current_phase=0 returned
    assert phases["breath_phase"] is None
