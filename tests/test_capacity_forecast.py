"""Capacity forecast — anticipatory overload warning over the capacity contours.
Pure-fn engine + a stubbed maybe_forecast (no Runtime / ST)."""

import types
from collections import deque

import process.capacity_forecast as cf


def _hist(cogload_series, phys=0.2, affect=0.2):
    return [{"phys": phys, "affect": affect, "cogload": float(v)}
            for v in cogload_series]


def test_slope_sign_and_value():
    assert cf._slope([0, 1, 2, 3]) == 1.0       # rising, slope 1/step
    assert cf._slope([3, 2, 1, 0]) == -1.0      # falling
    assert cf._slope([1, 1, 1, 1]) == 0.0       # flat


def test_rising_to_overload_warns():
    w = cf.forecast_capacity(
        _hist([0.30, 0.35, 0.40, 0.45, 0.50, 0.55]), horizon=30, threshold=0.6)
    assert len(w) == 1 and w[0]["contour"] == "cogload"
    assert w[0]["current"] == 0.55
    assert w[0]["projected"] >= 0.6
    assert w[0]["samples_to_overload"] > 0


def test_flat_no_warn():
    assert cf.forecast_capacity(_hist([0.4] * 6), threshold=0.6) == []


def test_falling_no_warn():
    assert cf.forecast_capacity(
        _hist([0.55, 0.5, 0.45, 0.4, 0.35, 0.3]), threshold=0.6) == []


def test_already_over_no_warn():
    # current already ≥ threshold → reactive path handles it, not a forecast
    assert cf.forecast_capacity(
        _hist([0.5, 0.55, 0.6, 0.65, 0.7, 0.72]), threshold=0.6) == []


def test_rising_but_wont_reach_no_warn():
    # rising slowly — projection stays below threshold within horizon
    assert cf.forecast_capacity(
        _hist([0.300, 0.301, 0.302, 0.303, 0.304, 0.305]),
        horizon=30, threshold=0.6) == []


def test_accelerating_warns_sooner_than_linear():
    # same endpoints (0.30→0.51, cur 0.51 < 0.6), but one accelerates (convex up)
    accel = cf.forecast_capacity(
        _hist([0.30, 0.31, 0.33, 0.37, 0.43, 0.51]), horizon=30, threshold=0.6)
    linear = cf.forecast_capacity(
        _hist([0.30, 0.342, 0.384, 0.426, 0.468, 0.51]), horizon=30, threshold=0.6)
    assert accel and linear
    assert accel[0]["accelerating"] is True
    assert linear[0]["accelerating"] is False
    # the acceleration-aware crossing fires earlier than the linear projection
    assert accel[0]["samples_to_overload"] < linear[0]["samples_to_overload"]


def test_linear_rising_not_flagged_accelerating():
    w = cf.forecast_capacity(
        _hist([0.30, 0.35, 0.40, 0.45, 0.50, 0.55]), horizon=30, threshold=0.6)
    assert w and w[0]["accelerating"] is False


def test_too_few_samples():
    assert cf.forecast_capacity(_hist([0.3, 0.5]), min_samples=5) == []


def test_soonest_contour_first():
    # cogload climbs faster than affect → cogload warned first
    hist = [
        {"phys": 0.2, "affect": a, "cogload": c}
        for a, c in zip(
            [0.40, 0.42, 0.44, 0.46, 0.48, 0.50],
            [0.40, 0.44, 0.48, 0.52, 0.55, 0.58])
    ]
    w = cf.forecast_capacity(hist, horizon=30, threshold=0.6)
    assert [x["contour"] for x in w][0] == "cogload"


def test_maybe_forecast_emits_and_sets_cooldown():
    rt = types.SimpleNamespace()
    rt.loop = types.SimpleNamespace(ts=1000.0, tick_count=0)
    rt._smoothed_capacity_pressure = lambda: {
        "phys": 0.2, "affect": 0.2, "cogload": 0.58}
    rt._capacity_history = deque(
        _hist([0.30, 0.35, 0.40, 0.45, 0.50, 0.55]), maxlen=60)
    events = []
    rt._emit_event = lambda k, p: events.append((k, p))
    top = cf.maybe_forecast_capacity(rt, force=True)
    assert top is not None and top["contour"] == "cogload"
    assert events and events[0][0] == "capacity_forecast"
    assert rt._last_capacity_forecast_ts == 1000.0
    # live status stored for the header (decoupled from the emit-cooldown)
    assert rt._capacity_forecast_latest is not None
    assert rt._capacity_forecast_latest["contour"] == "cogload"


def test_maybe_forecast_interval_gate():
    rt = types.SimpleNamespace()
    rt.loop = types.SimpleNamespace(ts=1000.0, tick_count=7)   # not a sample tick
    called = []
    rt._smoothed_capacity_pressure = lambda: called.append(1) or {}
    assert cf.maybe_forecast_capacity(rt, force=False) is None
    assert called == []                                        # gated, didn't sample
