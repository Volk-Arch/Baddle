"""HRV metrics pure-function tests."""

import math

import numpy as np

from adapters.hrv_metrics import (
    calculate_coherence,
    calculate_frequency_domain,
    calculate_hrv_metrics,
    calculate_pnn50,
    calculate_rmssd,
    calculate_sdnn,
)


def _stable_rr(n: int = 50, mean_ms: float = 800.0) -> list[float]:
    """Stable RR series для baseline tests."""
    return [mean_ms] * n


def _oscillating_rr(n: int = 50, mean_ms: float = 800.0, amp: float = 50.0) -> list[float]:
    """RR с sinusoidal variation."""
    return [mean_ms + amp * math.sin(2 * math.pi * i / 10) for i in range(n)]


def test_rmssd_zero_for_stable():
    assert calculate_rmssd(_stable_rr()) == 0.0


def test_rmssd_positive_for_varying():
    rr = [800, 850, 800, 850, 800]
    rmssd = calculate_rmssd(rr)
    assert rmssd is not None
    assert rmssd > 0


def test_rmssd_too_short_returns_none():
    assert calculate_rmssd([800]) is None


def test_sdnn_zero_for_stable():
    assert calculate_sdnn(_stable_rr()) == 0.0


def test_sdnn_positive_for_varying():
    sdnn = calculate_sdnn([800, 900, 700, 850])
    assert sdnn is not None
    assert sdnn > 0


def test_pnn50_zero_for_small_diffs():
    rr = [800, 820, 810, 825]  # все diffs < 50
    assert calculate_pnn50(rr) == 0.0


def test_pnn50_positive_for_large_diffs():
    rr = [800, 900, 800, 900]  # diffs 100, all > 50
    val = calculate_pnn50(rr)
    assert val is not None
    assert val > 50


def test_frequency_domain_returns_lf_hf():
    rr = _oscillating_rr(n=100)
    freq = calculate_frequency_domain(rr)
    assert freq["lf"] is not None
    assert freq["hf"] is not None


def test_frequency_domain_too_short_returns_nones():
    freq = calculate_frequency_domain([800, 810, 820])
    assert freq["lf"] is None
    assert freq["hf"] is None


def test_coherence_in_range():
    rr = _oscillating_rr(n=100)
    coh = calculate_coherence(rr)
    assert coh is not None
    assert 0.0 <= coh <= 1.0


def test_coherence_too_short_returns_none():
    assert calculate_coherence([800, 810]) is None


def test_hrv_metrics_full():
    rr = _oscillating_rr(n=80)
    metrics = calculate_hrv_metrics(rr)
    for key in ("rmssd", "sdnn", "pnn50", "heart_rate", "lf", "hf", "lf_hf_ratio", "coherence"):
        assert key in metrics
    assert metrics["heart_rate"] is not None
    assert metrics["rmssd"] is not None


def test_hrv_metrics_empty_returns_nones():
    metrics = calculate_hrv_metrics([])
    for v in metrics.values():
        assert v is None


def test_hrv_metrics_heart_rate_correct():
    """HR = 60000/mean_rr. 800ms mean → 75 BPM."""
    rr = _stable_rr(n=20, mean_ms=800.0)
    metrics = calculate_hrv_metrics(rr)
    assert abs(metrics["heart_rate"] - 75.0) < 0.01
