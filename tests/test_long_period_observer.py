"""LongPeriodObserver (biological antenna) tests."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from process.long_period_observer import LongPeriodObserver, _Observation


@dataclass
class _StubPosterior:
    mean: float
    variance: float = 0.04
    evidence_count: int = 0


def _make_posteriors(means: dict, variances: dict | None = None) -> dict:
    variances = variances or {}
    return {
        name: _StubPosterior(mean=m, variance=variances.get(name, 0.04))
        for name, m in means.items()
    }


# ── Sample gating ──────────────────────────────────────────────────────────


def test_sample_gating_respects_interval():
    obs = LongPeriodObserver(sample_interval_seconds=60.0)
    posteriors = _make_posteriors({"gain": 0.5, "valence": 0.5})
    # First sample taken
    assert obs.maybe_sample(ts=100.0, posteriors=posteriors, balance=1.0) is True
    # Within interval — no new sample
    assert obs.maybe_sample(ts=130.0, posteriors=posteriors, balance=1.0) is False
    # After interval — new sample
    assert obs.maybe_sample(ts=170.0, posteriors=posteriors, balance=1.0) is True
    assert obs.buffer_size == 2


def test_sample_records_means_and_variances():
    obs = LongPeriodObserver(sample_interval_seconds=0.0)
    p = _make_posteriors({"gain": 0.7}, variances={"gain": 0.05})
    obs.maybe_sample(ts=1.0, posteriors=p, balance=1.2)
    assert obs.buffer_size == 1
    sample = obs._samples[0]
    assert sample.means["gain"] == 0.7
    assert sample.variances["gain"] == 0.05
    assert sample.balance == 1.2


# ── Analysis gating ────────────────────────────────────────────────────────


def test_analysis_gating_respects_interval():
    obs = LongPeriodObserver(
        sample_interval_seconds=0.0,
        analysis_interval_seconds=100.0,
        min_samples_for_analysis=2,
    )
    p = _make_posteriors({"gain": 0.5})
    obs.maybe_sample(ts=0.0, posteriors=p, balance=1.0)
    obs.maybe_sample(ts=1.0, posteriors=p, balance=1.0)
    # First analyze sets last_analysis_ts but yields None (no signal)
    assert obs.maybe_analyze(ts=1.0) is None
    # Within interval — gated, returns None even с new sample
    obs.maybe_sample(ts=50.0, posteriors=_make_posteriors({"gain": 1.0}), balance=1.0)
    assert obs.maybe_analyze(ts=50.0) is None


def test_analysis_skip_when_below_min_samples():
    obs = LongPeriodObserver(
        sample_interval_seconds=0.0,
        analysis_interval_seconds=0.0,
        min_samples_for_analysis=10,
    )
    obs.maybe_sample(ts=0.0, posteriors=_make_posteriors({"gain": 0.5}), balance=1.0)
    assert obs.maybe_analyze(ts=1.0) is None


# ── Balance drift detection ────────────────────────────────────────────────


def test_balance_drift_detected():
    obs = LongPeriodObserver(
        sample_interval_seconds=0.0,
        analysis_interval_seconds=0.0,
        emit_cooldown_seconds=0.0,
        min_samples_for_analysis=3,
        balance_drift_threshold=0.3,
    )
    # Drift balance from 1.0 to 1.4 over 7 days
    day = 86400.0
    obs.maybe_sample(ts=0.0, posteriors=_make_posteriors({"gain": 0.5}), balance=1.0)
    obs.maybe_sample(ts=3*day, posteriors=_make_posteriors({"gain": 0.5}), balance=1.2)
    obs.maybe_sample(ts=7*day, posteriors=_make_posteriors({"gain": 0.5}), balance=1.4)
    o = obs.maybe_analyze(ts=7*day)
    assert o is not None
    assert o.kind == "balance_drift"
    assert "баланс" in o.text
    assert "растёт" in o.text
    assert o.details["delta"] == pytest.approx(0.4, abs=1e-9)


def test_balance_drift_below_threshold_no_fire():
    obs = LongPeriodObserver(
        sample_interval_seconds=0.0,
        analysis_interval_seconds=0.0,
        emit_cooldown_seconds=0.0,
        min_samples_for_analysis=3,
        balance_drift_threshold=0.5,
    )
    day = 86400.0
    obs.maybe_sample(ts=0.0, posteriors=_make_posteriors({"gain": 0.5}), balance=1.0)
    obs.maybe_sample(ts=3*day, posteriors=_make_posteriors({"gain": 0.5}), balance=1.1)
    obs.maybe_sample(ts=7*day, posteriors=_make_posteriors({"gain": 0.5}), balance=1.2)
    assert obs.maybe_analyze(ts=7*day) is None


# ── Axis drift detection ───────────────────────────────────────────────────


def test_axis_drift_detected_picks_max_delta():
    obs = LongPeriodObserver(
        sample_interval_seconds=0.0,
        analysis_interval_seconds=0.0,
        emit_cooldown_seconds=0.0,
        min_samples_for_analysis=2,
        balance_drift_threshold=999,  # disable balance criterion
        drift_threshold=0.15,
    )
    day = 86400.0
    obs.maybe_sample(
        ts=0.0,
        posteriors=_make_posteriors({"gain": 0.5, "valence": 0.5}),
        balance=1.0,
    )
    obs.maybe_sample(
        ts=5*day,
        posteriors=_make_posteriors({"gain": 0.55, "valence": 0.75}),
        balance=1.0,
    )
    o = obs.maybe_analyze(ts=5*day)
    assert o is not None
    assert o.kind == "axis_drift"
    # Bigger delta is valence (0.5→0.75 = +0.25)
    assert o.details["axis"] == "valence"
    assert "настроение" in o.text  # ru label
    assert "вырос" in o.text


def test_axis_drift_negative_direction():
    obs = LongPeriodObserver(
        sample_interval_seconds=0.0,
        analysis_interval_seconds=0.0,
        emit_cooldown_seconds=0.0,
        min_samples_for_analysis=2,
        balance_drift_threshold=999,
        drift_threshold=0.15,
    )
    day = 86400.0
    obs.maybe_sample(
        ts=0.0,
        posteriors=_make_posteriors({"gain": 0.7}),
        balance=1.0,
    )
    obs.maybe_sample(
        ts=5*day,
        posteriors=_make_posteriors({"gain": 0.4}),
        balance=1.0,
    )
    o = obs.maybe_analyze(ts=5*day)
    assert o is not None
    assert o.kind == "axis_drift"
    assert "снизился" in o.text


# ── Variance shrink detection ──────────────────────────────────────────────


def test_variance_shrink_detected():
    obs = LongPeriodObserver(
        sample_interval_seconds=0.0,
        analysis_interval_seconds=0.0,
        emit_cooldown_seconds=0.0,
        min_samples_for_analysis=2,
        balance_drift_threshold=999,
        drift_threshold=999,  # disable other criteria
        variance_shrink_ratio=0.5,
    )
    day = 86400.0
    # Variance shrinks от 0.04 к 0.01 (ratio 0.25 < 0.5)
    obs.maybe_sample(
        ts=0.0,
        posteriors=_make_posteriors({"gain": 0.5}, variances={"gain": 0.04}),
        balance=1.0,
    )
    obs.maybe_sample(
        ts=4*day,
        posteriors=_make_posteriors({"gain": 0.5}, variances={"gain": 0.01}),
        balance=1.0,
    )
    o = obs.maybe_analyze(ts=4*day)
    assert o is not None
    assert o.kind == "variance_shrink"
    assert "стабилизируется" in o.text


def test_variance_floor_blocks_tiny_changes():
    obs = LongPeriodObserver(
        sample_interval_seconds=0.0,
        analysis_interval_seconds=0.0,
        emit_cooldown_seconds=0.0,
        min_samples_for_analysis=2,
        balance_drift_threshold=999,
        drift_threshold=999,
        variance_shrink_ratio=0.5,
        variance_floor=0.01,
    )
    # Both variances below floor — skipped
    obs.maybe_sample(
        ts=0.0,
        posteriors=_make_posteriors({"gain": 0.5}, variances={"gain": 0.005}),
        balance=1.0,
    )
    obs.maybe_sample(
        ts=86400.0,
        posteriors=_make_posteriors({"gain": 0.5}, variances={"gain": 0.001}),
        balance=1.0,
    )
    assert obs.maybe_analyze(ts=86400.0) is None


# ── Cooldown ──────────────────────────────────────────────────────────────


def test_emit_cooldown_prevents_immediate_refire():
    obs = LongPeriodObserver(
        sample_interval_seconds=0.0,
        analysis_interval_seconds=0.0,
        emit_cooldown_seconds=10000.0,
        min_samples_for_analysis=2,
        balance_drift_threshold=0.3,
    )
    day = 86400.0
    obs.maybe_sample(ts=0.0, posteriors=_make_posteriors({"gain": 0.5}), balance=1.0)
    obs.maybe_sample(ts=day, posteriors=_make_posteriors({"gain": 0.5}), balance=1.4)
    first = obs.maybe_analyze(ts=day)
    assert first is not None
    # Immediately after — cooldown blocks
    obs.maybe_sample(
        ts=day + 100, posteriors=_make_posteriors({"gain": 0.5}), balance=1.4,
    )
    assert obs.maybe_analyze(ts=day + 100) is None


# ── Observation history ───────────────────────────────────────────────────


def test_recent_observations_newest_first():
    obs = LongPeriodObserver(
        sample_interval_seconds=0.0,
        analysis_interval_seconds=0.0,
        emit_cooldown_seconds=0.0,
        min_samples_for_analysis=2,
        balance_drift_threshold=0.3,
        window_seconds=86400.0,  # 1-day window — old samples fall out
    )
    day = 86400.0
    # First observation: balance 1.0 → 1.4 within window
    obs.maybe_sample(ts=0.0, posteriors=_make_posteriors({"gain": 0.5}), balance=1.0)
    obs.maybe_sample(ts=day, posteriors=_make_posteriors({"gain": 0.5}), balance=1.4)
    o1 = obs.maybe_analyze(ts=day)
    assert o1 is not None
    # Second observation later: ts=0 sample falls out of window;
    # in-window samples balance 1.4 → 1.8 (still drifting)
    obs.maybe_sample(ts=1.5*day, posteriors=_make_posteriors({"gain": 0.5}), balance=1.6)
    obs.maybe_sample(ts=2*day, posteriors=_make_posteriors({"gain": 0.5}), balance=1.8)
    o2 = obs.maybe_analyze(ts=2*day)
    assert o2 is not None
    recent = obs.recent_observations(limit=5)
    assert len(recent) == 2
    # Newest first
    assert recent[0]["ts"] > recent[1]["ts"]


def test_reset_clears_state():
    obs = LongPeriodObserver(sample_interval_seconds=0.0)
    obs.maybe_sample(ts=0.0, posteriors=_make_posteriors({"gain": 0.5}), balance=1.0)
    obs.reset()
    assert obs.buffer_size == 0
    assert obs.recent_observations() == []


# ── Window limit ──────────────────────────────────────────────────────────


def test_old_samples_excluded_from_window():
    """Samples older than window_seconds are ignored in analysis."""
    obs = LongPeriodObserver(
        sample_interval_seconds=0.0,
        analysis_interval_seconds=0.0,
        emit_cooldown_seconds=0.0,
        min_samples_for_analysis=2,
        balance_drift_threshold=0.3,
        window_seconds=86400.0,  # 1-day window
    )
    # Drifting sample 10 days old — outside window
    obs.maybe_sample(
        ts=0.0, posteriors=_make_posteriors({"gain": 0.5}), balance=0.5,
    )
    # Recent samples — balance steady, no drift in window
    obs.maybe_sample(
        ts=10*86400.0 + 100,
        posteriors=_make_posteriors({"gain": 0.5}), balance=1.4,
    )
    # Only 1 sample в window → below min_samples_for_analysis
    assert obs.maybe_analyze(ts=10*86400.0 + 100) is None


# ── Runtime integration ───────────────────────────────────────────────────


def test_runtime_wires_observer():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    assert rt.long_period_observer is not None


def test_runtime_state_snapshot_exposes_antenna():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    snap = rt.state_snapshot()
    assert "antenna" in snap
    assert "buffer_size" in snap["antenna"]
    assert "recent" in snap["antenna"]


def test_runtime_tick_samples_observer():
    """Per-tick maybe_sample call increases buffer when interval elapsed."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    # Drop sample interval — every tick samples
    rt.long_period_observer.sample_interval_seconds = 0.0
    initial = rt.long_period_observer.buffer_size
    rt.tick(3)
    assert rt.long_period_observer.buffer_size > initial


def test_runtime_reset_clears_observer():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt.long_period_observer.sample_interval_seconds = 0.0
    rt.tick(2)
    assert rt.long_period_observer.buffer_size > 0
    rt.reset()
    assert rt.long_period_observer.buffer_size == 0
