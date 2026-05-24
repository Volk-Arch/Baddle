"""Fragility index (critical-slowing-down EWS) — pure-fn tests on synthetic
signals. Rising-AR(1) (slowing recovery) reads fragile; stationary reads calm;
a single rising axis stays calm (coordination, not single-axis noise). No Runtime."""

from __future__ import annotations

import numpy as np

from process.fragility import (
    AXES,
    fragility_index,
    _lag1_autocorr,
    _recovery_time,
)


def _ar1_rising(n, lo=0.15, hi=0.93, sigma=0.1, seed=0):
    """AR(1) whose coefficient ramps up → autocorrelation + variance rise across
    the window = critical slowing down."""
    rng = np.random.default_rng(seed)
    phis = np.linspace(lo, hi, n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = phis[t] * y[t - 1] + rng.normal(0, sigma)
    return y


def _ar1_stable(n, phi=0.5, sigma=0.1, seed=0):
    """Stationary AR(1) — constant autocorrelation, no trend = calm."""
    rng = np.random.default_rng(seed)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = phi * y[t - 1] + rng.normal(0, sigma)
    return y


def _window(cols):
    """Stack 5 1-D series into an (N, 5) chem window."""
    return np.stack(cols, axis=1)


def test_lag1_autocorr_basic():
    assert _lag1_autocorr(_ar1_stable(2000, phi=0.8, seed=1)) > 0.6
    assert abs(_lag1_autocorr(np.random.default_rng(2).normal(0, 1, 2000))) < 0.1


def test_recovery_time_slower_for_high_autocorr():
    import numpy as _np
    # high-phi AR(1) lingers outside the corridor longer than near-white noise
    slow = _recovery_time(_ar1_stable(4000, phi=0.92, seed=1))
    fast = _recovery_time(_ar1_stable(4000, phi=0.1, seed=1))
    assert slow > fast


def test_per_axis_reports_recovery():
    r = fragility_index(_window([_ar1_rising(600, seed=i) for i in range(5)]), decimate=1)
    for ax in r["per_axis"].values():
        assert "recovery" in ax and "rec_trend" in ax


def test_fragile_window_reads_fragile():
    # 3 axes slowing down together, 2 stable → coordinated rise
    cols = [
        _ar1_rising(600, seed=1), _ar1_rising(600, seed=2), _ar1_rising(600, seed=3),
        _ar1_stable(600, seed=4), _ar1_stable(600, seed=5),
    ]
    r = fragility_index(_window(cols), decimate=1)
    assert r is not None
    assert r["index"] > 0.3
    assert r["band"] in ("копится", "хрупко")
    assert r["n_rising"] >= 2


def test_calm_window_reads_calm():
    cols = [_ar1_stable(600, seed=10 + i) for i in range(5)]
    r = fragility_index(_window(cols), decimate=1)
    assert r is not None
    assert r["index"] < 0.3
    assert r["band"] == "спокойно"


def test_single_rising_axis_stays_calm():
    # one axis slowing, four stable — must NOT trip (coordination, not one spike)
    cols = [
        _ar1_rising(600, seed=1),
        _ar1_stable(600, seed=21), _ar1_stable(600, seed=22),
        _ar1_stable(600, seed=23), _ar1_stable(600, seed=24),
    ]
    r = fragility_index(_window(cols), decimate=1)
    assert r["index"] == 0.0
    assert r["band"] == "спокойно"


def test_index_bounded_and_shaped():
    cols = [_ar1_rising(600, seed=i) for i in range(5)]
    r = fragility_index(_window(cols), decimate=1)
    assert 0.0 <= r["index"] <= 1.0
    assert set(r["per_axis"].keys()) == set(AXES)
    for ax in r["per_axis"].values():
        assert "autocorr" in ax and "rising" in ax and "ru" in ax


def test_insufficient_data_returns_none():
    assert fragility_index(np.zeros((20, 5)), decimate=1) is None
    assert fragility_index(np.zeros((0, 5))) is None
    assert fragility_index(np.zeros((200, 3))) is None  # wrong axis count


def test_state_prefix_voices_fragility_when_building():
    """The voice line appears only when fragility is accumulating, and is phrased
    FROM baddle (first person), not as a clinical user diagnosis."""
    from core.state_vector import StateVector
    from process.llm_gateway import build_state_prefix

    class _Sub:
        posteriors: dict = {}

    class _RT:
        _last_sync_regime = "FLOW"
        _fragility_latest = {"index": 0.7, "band": "хрупко", "n_rising": 3}

        def _current_dominant_loop(self):
            return "B1_Homeostasis"

    p = build_state_prefix(StateVector(), _Sub(), runtime=_RT(), lang="ru")
    assert "хрупкость" in p
    assert "прихожу в себя" in p          # spoken from baddle, first person

    class _Calm(_RT):
        _fragility_latest = {"index": 0.1, "band": "спокойно", "n_rising": 1}

    assert "хрупкость" not in build_state_prefix(StateVector(), _Sub(), runtime=_Calm(), lang="ru")


def test_all_axes_rising_reads_more_fragile():
    five = fragility_index(_window([_ar1_rising(600, seed=i) for i in range(5)]), decimate=1)
    two = fragility_index(_window([
        _ar1_rising(600, seed=0), _ar1_rising(600, seed=1),
        _ar1_stable(600, seed=2), _ar1_stable(600, seed=3), _ar1_stable(600, seed=4),
    ]), decimate=1)
    # coordination across more axes → higher index
    assert five["index"] >= two["index"]
