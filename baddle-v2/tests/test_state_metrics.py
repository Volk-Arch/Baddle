"""Phase 3c chunk 2 — HRV-derived state layer.

frequency_regime / frequency_proximities + activity_zone_rich (pure
projections) + HrvSurpriseTracker (stateful TOD-keyed baseline) + the
Runtime wiring that surfaces them in state_snapshot.
"""

from core.projections import (
    activity_zone_rich,
    frequency_proximities,
    frequency_regime,
)
from core.state_metrics import HRV_BASELINE_DECAY, HrvSurpriseTracker, tod_bucket
from core.state_vector import StateVector


def _state(chem_value: float) -> StateVector:
    """StateVector with every chem axis pinned — drives activity_zone."""
    s = StateVector()
    s.chem[:] = chem_value
    return s


# ── tod_bucket ───────────────────────────────────────────────────────────


def test_tod_bucket_boundaries():
    assert tod_bucket(5) == "morning"
    assert tod_bucket(11) == "morning"
    assert tod_bucket(12) == "day"
    assert tod_bucket(17) == "day"
    assert tod_bucket(18) == "evening"
    assert tod_bucket(22) == "evening"
    assert tod_bucket(23) == "night"
    assert tod_bucket(3) == "night"


# ── HrvSurpriseTracker ───────────────────────────────────────────────────


def test_hrv_surprise_unseeded_returns_zero():
    t = HrvSurpriseTracker()
    assert t.surprise(0.8, hour=10) == 0.0
    assert t.baseline(hour=10) is None


def test_hrv_surprise_seeds_then_tracks():
    t = HrvSurpriseTracker()
    t.feed(0.7, hour=10)  # seed the morning bucket
    assert t.baseline(hour=10) == 0.7
    assert t.surprise(0.7, hour=10) == 0.0          # matches baseline
    assert abs(t.surprise(0.4, hour=10) - 0.3) < 1e-9  # |0.4 − 0.7|


def test_hrv_surprise_ema_blends():
    t = HrvSurpriseTracker()
    t.feed(0.5, hour=10)   # seed
    t.feed(1.0, hour=10)   # blend
    expected = HRV_BASELINE_DECAY * 0.5 + (1.0 - HRV_BASELINE_DECAY) * 1.0
    assert abs(t.baseline(hour=10) - expected) < 1e-9


def test_hrv_surprise_buckets_are_independent():
    t = HrvSurpriseTracker()
    t.feed(0.9, hour=10)   # morning
    t.feed(0.2, hour=20)   # evening
    assert t.baseline(hour=10) == 0.9
    assert t.baseline(hour=20) == 0.2
    assert t.baseline(hour=14) is None  # day untouched


def test_hrv_surprise_to_dict_from_dict_roundtrip():
    t = HrvSurpriseTracker()
    t.feed(0.6, hour=8)
    t.feed(0.3, hour=20)
    t2 = HrvSurpriseTracker.from_dict(t.to_dict())
    assert t2.baseline(hour=8) == 0.6
    assert t2.baseline(hour=20) == 0.3


def test_hrv_surprise_from_dict_empty():
    t = HrvSurpriseTracker.from_dict({})
    assert t.baseline(hour=10) is None


# ── frequency_proximities / frequency_regime ─────────────────────────────


def test_frequency_proximities_no_hrv_returns_empty():
    assert frequency_proximities(None, None, ne=0.5) == {}
    assert frequency_proximities(0.8, None, ne=0.5) == {}


def test_frequency_regime_flat_without_hrv():
    assert frequency_regime(None, None, ne=0.5) == "flat"


def test_frequency_regime_long_wave():
    # high coherence + high RMSSD + low NE — all three crossed → long_wave
    assert frequency_regime(0.9, 60.0, ne=0.2) == "long_wave"


def test_frequency_regime_short_wave():
    # low coherence → short_wave dominates
    assert frequency_regime(0.2, 20.0, ne=0.5) == "short_wave"


def test_frequency_regime_short_wave_from_high_ne():
    # high NE alone also drives short_wave
    assert frequency_regime(0.7, 50.0, ne=0.9) == "short_wave"


def test_frequency_regime_mixed():
    # middling on every axis — neither proximity dominates
    assert frequency_regime(0.5, 30.0, ne=0.5) == "mixed"


def test_frequency_proximities_in_unit_range():
    prox = frequency_proximities(0.6, 40.0, ne=0.4)
    assert 0.0 <= prox["long_wave"] <= 1.0
    assert 0.0 <= prox["short_wave"] <= 1.0


# ── activity_zone_rich ───────────────────────────────────────────────────


def test_activity_zone_rich_no_hrv_returns_none():
    assert activity_zone_rich(_state(0.5), None) is None


def test_activity_zone_rich_recovery():
    # not active (low chem) + healthy HRV → recovery
    z = activity_zone_rich(_state(0.3), hrv_coherence=0.8)
    assert z["zone"] == "recovery"
    assert z["active"] is False and z["hrv_ok"] is True


def test_activity_zone_rich_overload():
    # active (high chem) + low HRV → overload
    z = activity_zone_rich(_state(0.7), hrv_coherence=0.2)
    assert z["zone"] == "overload"
    assert z["active"] is True and z["hrv_ok"] is False


def test_activity_zone_rich_has_advice_and_emoji():
    z = activity_zone_rich(_state(0.7), hrv_coherence=0.9)
    assert z["zone"] == "healthy_load"
    assert isinstance(z["advice"], str) and z["advice"]
    assert isinstance(z["emoji"], str) and z["emoji"]


# ── Runtime integration ──────────────────────────────────────────────────


def test_state_snapshot_includes_hrv_layer():
    from api.runtime import Runtime
    rt = Runtime()
    snap = rt.state_snapshot()
    assert "frequency_regime" in snap
    assert "frequency_proximities" in snap
    assert "activity_zone_rich" in snap
    assert "hrv_surprise" in snap
    # no HRV snapshot yet → flat regime, no rich zone, zero surprise
    assert snap["frequency_regime"] == "flat"
    assert snap["activity_zone_rich"] is None
    assert snap["hrv_surprise"] == 0.0


def test_maybe_feed_hrv_surprise_feeds_tracker():
    from api.runtime import Runtime
    from sensors.stream import SensorReading
    rt = Runtime()
    rt.sensor_stream.push(SensorReading(
        ts=rt.loop.ts + 1.0, source="test", kind="hrv_snapshot",
        metrics={"hrv_coherence": 0.7, "hrv_rmssd": 45.0},
    ))
    rt._maybe_feed_hrv_surprise()
    assert rt.hrv_surprise_tracker.baseline(rt._current_hour()) == 0.7


def test_maybe_feed_hrv_surprise_only_once_per_snapshot():
    """Feeding twice off the same snapshot ts must not double-count the EMA."""
    from api.runtime import Runtime
    from sensors.stream import SensorReading
    rt = Runtime()
    rt.sensor_stream.push(SensorReading(
        ts=100.0, source="test", kind="hrv_snapshot",
        metrics={"hrv_coherence": 0.9},
    ))
    rt._maybe_feed_hrv_surprise()
    first = rt.hrv_surprise_tracker.baseline(rt._current_hour())
    rt._maybe_feed_hrv_surprise()  # same snapshot ts — ignored
    assert rt.hrv_surprise_tracker.baseline(rt._current_hour()) == first


def test_hrv_surprise_tracker_persists(tmp_path):
    from api.runtime import Runtime
    path = tmp_path / "bundle.json"
    rt = Runtime(data_path=path)
    rt.hrv_surprise_tracker.feed(0.8, hour=10)
    rt.save()

    rt2 = Runtime(data_path=path)
    rt2.load()
    assert rt2.hrv_surprise_tracker.baseline(hour=10) == 0.8


def test_reset_clears_hrv_surprise_tracker():
    from api.runtime import Runtime
    rt = Runtime()
    rt.hrv_surprise_tracker.feed(0.5, hour=10)
    rt.reset()
    assert rt.hrv_surprise_tracker.baseline(hour=10) is None
