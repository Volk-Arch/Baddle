"""CategoryCalibration primitive — math + persistence sanity tests."""

from __future__ import annotations

import math

import pytest

from core.category_calibration import (
    CategoryCalibration,
    Welford,
    overrun_from_ratio,
)


# ── Welford ──────────────────────────────────────────────────────────────


def test_welford_empty_returns_none_stats():
    w = Welford()
    assert w.variance() is None
    assert w.stdev() is None


def test_welford_matches_numpy_mean_and_var():
    """Single-pass Welford matches batch np-style mean/sample-variance."""
    xs = [0.1, -0.3, 0.4, 0.0, 0.2, -0.5, 0.7]
    w = Welford()
    for x in xs:
        w.absorb(x)
    expected_mean = sum(xs) / len(xs)
    expected_var = sum((x - expected_mean) ** 2 for x in xs) / (len(xs) - 1)
    assert w.count == len(xs)
    assert w.mean == pytest.approx(expected_mean, abs=1e-9)
    assert w.variance() == pytest.approx(expected_var, abs=1e-9)
    assert w.stdev() == pytest.approx(math.sqrt(expected_var), abs=1e-9)


def test_welford_round_trip_persistence():
    w = Welford()
    for x in (1.0, 2.0, 3.0, 4.0):
        w.absorb(x)
    w2 = Welford.from_dict(w.to_dict())
    assert w2.count == w.count
    assert w2.mean == pytest.approx(w.mean)
    assert w2.m2 == pytest.approx(w.m2)


# ── Estimation ratio Welford ─────────────────────────────────────────────


def test_estimation_ratio_log_space_symmetric():
    """2× over and 0.5× under should cancel в log-space mean → 1.0 ratio."""
    c = CategoryCalibration()
    c.absorb_estimation_ratio("work", 2.0)
    c.absorb_estimation_ratio("work", 0.5)
    stats = c.estimation_ratio_stats("work")
    assert stats["count"] == 2
    assert stats["mean_log"] == pytest.approx(0.0, abs=1e-9)
    assert stats["mean_ratio"] == pytest.approx(1.0, abs=1e-9)


def test_estimation_ratio_drops_invalid():
    c = CategoryCalibration()
    c.absorb_estimation_ratio("work", 0)       # ≤ 0 dropped
    c.absorb_estimation_ratio("work", -1.0)    # ≤ 0 dropped
    c.absorb_estimation_ratio("work", None)    # cast fail
    c.absorb_estimation_ratio("work", "abc")   # cast fail
    assert c.estimation_ratio_stats("work") is None


def test_estimation_ratio_convergence_к_typical_ratio():
    """Steady overrun 1.4× → mean_ratio converges к ≈1.4 after many."""
    c = CategoryCalibration()
    for _ in range(30):
        c.absorb_estimation_ratio("creative", 1.4)
    stats = c.estimation_ratio_stats("creative")
    assert stats["mean_ratio"] == pytest.approx(1.4, abs=1e-3)


def test_estimation_ratio_default_category_key():
    c = CategoryCalibration()
    c.absorb_estimation_ratio(None, 1.5)
    assert c.estimation_ratio_stats(None) is not None
    assert "_none" in c.estimation_ratio


# ── Contour distribution EMA ─────────────────────────────────────────────


def test_contours_cold_start_seeds_от_observation():
    """First observation directly seeds (no slow ramp от 0/0/0)."""
    c = CategoryCalibration()
    c.absorb_contours("work", {"phys": 0.1, "affect": 0.2, "cogload": 0.7})
    dist = c.contour_distribution("work")
    assert dist == pytest.approx({"phys": 0.1, "affect": 0.2, "cogload": 0.7})


def test_contours_ema_pulls_toward_observation():
    """Each new observation pulls EMA toward new value по α."""
    c = CategoryCalibration(alpha=0.5)
    c.absorb_contours("work", {"phys": 0.0, "affect": 0.0, "cogload": 1.0})
    c.absorb_contours("work", {"phys": 1.0, "affect": 0.0, "cogload": 0.0})
    dist = c.contour_distribution("work")
    # After (1-0.5)·{0,0,1} + 0.5·{1,0,0} = {0.5, 0.0, 0.5}.
    assert dist["phys"] == pytest.approx(0.5, abs=1e-9)
    assert dist["cogload"] == pytest.approx(0.5, abs=1e-9)


def test_contours_normalize_observation_before_absorb():
    """Non-normalized observation (e.g. 50/30/20 ratios) is normalized first."""
    c = CategoryCalibration()
    c.absorb_contours("work", {"phys": 50, "affect": 30, "cogload": 20})
    dist = c.contour_distribution("work")
    assert dist["phys"] == pytest.approx(0.5)
    assert dist["affect"] == pytest.approx(0.3)
    assert dist["cogload"] == pytest.approx(0.2)


def test_contours_returns_prior_when_unseen():
    c = CategoryCalibration()
    prior = {"phys": 0.2, "affect": 0.3, "cogload": 0.5}
    assert c.contour_distribution("unseen", prior=prior) == prior


def test_contours_invalid_observation_dropped():
    c = CategoryCalibration()
    c.absorb_contours("x", None)
    c.absorb_contours("x", {})
    c.absorb_contours("x", {"phys": 0, "affect": 0, "cogload": 0})  # sum 0
    assert c.contour_distribution("x") == {
        "phys": 0.0, "affect": 0.0, "cogload": 0.0,
    }


# ── Overrun rate ─────────────────────────────────────────────────────────


def test_overrun_ema_climbs_toward_one_under_steady_overrun():
    c = CategoryCalibration(alpha=0.1)
    for _ in range(50):
        c.absorb_overrun("work", "yellow", True)
    rate = c.overrun_rate("work", "yellow")
    assert rate > 0.95


def test_overrun_independent_per_bucket():
    c = CategoryCalibration()
    c.absorb_overrun("work", "green", False)
    c.absorb_overrun("work", "red", True)
    # Cold start → 0 for both, but red just absorbed True.
    assert c.overrun_rate("work", "green") < c.overrun_rate("work", "red")


def test_overrun_from_ratio_classifier():
    assert overrun_from_ratio(1.5) is True
    assert overrun_from_ratio(1.0) is False
    assert overrun_from_ratio(0.5) is False
    assert overrun_from_ratio("garbage") is False


# ── Persistence round-trip ───────────────────────────────────────────────


def test_round_trip_preserves_all_namespaces():
    c = CategoryCalibration()
    c.absorb_estimation_ratio("work", 1.3)
    c.absorb_estimation_ratio("work", 0.9)
    c.absorb_contours("work", {"phys": 0.1, "affect": 0.3, "cogload": 0.6})
    c.absorb_overrun("work", "yellow", True)
    c.absorb_overrun("health", "green", False)

    d = c.to_dict()
    c2 = CategoryCalibration.from_dict(d)

    s1 = c.estimation_ratio_stats("work")
    s2 = c2.estimation_ratio_stats("work")
    assert s1["count"] == s2["count"]
    assert s1["mean_ratio"] == pytest.approx(s2["mean_ratio"])

    assert c.contour_distribution("work") == pytest.approx(
        c2.contour_distribution("work"),
    )
    assert c.overrun_rate("work", "yellow") == pytest.approx(
        c2.overrun_rate("work", "yellow"),
    )
    assert c.overrun_rate("health", "green") == pytest.approx(
        c2.overrun_rate("health", "green"),
    )


def test_round_trip_empty_init():
    c = CategoryCalibration.from_dict({})
    assert c.estimation_ratio == {}
    assert c.contours == {}
    assert c.overrun == {}
