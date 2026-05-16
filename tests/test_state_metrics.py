"""Phase 3c chunks 2-4 — state metrics.

Chunk 2 — HRV-derived state layer: frequency_regime / frequency_proximities
+ activity_zone_rich + HrvSurpriseTracker.
Chunk 3 — synthesis layer: FocusResidue + dominant_loop + project(domain).
Chunk 4b — named_state → 8-region Voronoi + named_state_proximities +
horizon_state. Plus the Runtime wiring that surfaces them in state_snapshot.
"""

from core.projections import (
    HORIZON_STATES,
    _NAMED_STATE_ANCHORS,
    activity_zone_rich,
    dominant_loop,
    frequency_proximities,
    frequency_regime,
    horizon_state,
    named_state,
    named_state_proximities,
    project,
)
from core.state_metrics import (
    HRV_BASELINE_DECAY,
    FocusResidue,
    HrvSurpriseTracker,
    tod_bucket,
)
from core.state_vector import StateVector


def _state(chem_value: float) -> StateVector:
    """StateVector with every chem axis pinned — drives activity_zone."""
    s = StateVector()
    s.chem[:] = chem_value
    return s


def _state_chem(chem: tuple) -> StateVector:
    """StateVector with explicit per-axis chem (DA, 5HT, NE, ACh, GABA)."""
    s = StateVector()
    s.chem[:] = chem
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


# ── FocusResidue (chunk 3) ───────────────────────────────────────────────


def test_focus_residue_starts_at_zero():
    assert FocusResidue().value == 0.0


def test_focus_residue_bump_dissonance():
    f = FocusResidue()
    f.bump_dissonance()
    assert f.value > 0.0


def test_focus_residue_regime_switch_bumps_more_than_dissonance():
    a, b = FocusResidue(), FocusResidue()
    a.bump_dissonance()
    b.bump_regime_switch()
    assert b.value > a.value  # V1: mode switch (0.15) > input (0.05)


def test_focus_residue_decays_toward_zero():
    f = FocusResidue(value=0.5)
    f.decay(60.0)  # one minute of idle
    assert f.value < 0.5


def test_focus_residue_clamped_to_unit_range():
    f = FocusResidue()
    for _ in range(50):
        f.bump_regime_switch()
    assert f.value == 1.0  # saturates, never exceeds 1
    f.decay(10_000.0)
    assert f.value == 0.0  # floors at 0, never negative


def test_focus_residue_to_dict_from_dict_roundtrip():
    f = FocusResidue()
    f.bump_dissonance()
    f.bump_regime_switch()
    f2 = FocusResidue.from_dict(f.to_dict())
    assert f2.value == f.value


# ── dominant_loop (chunk 3) ──────────────────────────────────────────────


def test_dominant_loop_r2_stress_from_protect():
    assert dominant_loop(_state(0.5), "mixed", "PROTECT") == "R2_Stress"


def test_dominant_loop_r2_stress_from_short_wave():
    # short_wave HRV carrier → R2_Stress even though sync_regime is FLOW
    assert dominant_loop(_state(0.5), "short_wave", "FLOW") == "R2_Stress"


def test_dominant_loop_b3_recovery_from_rest_regime():
    assert dominant_loop(_state(0.5), "mixed", "REST") == "B3_Recovery"


def test_dominant_loop_b3_recovery_from_long_wave_at_rest():
    # long_wave carrier + rest activity zone → winding down
    assert dominant_loop(_state(0.1), "long_wave", "FLOW") == "B3_Recovery"


def test_dominant_loop_r1_flow_from_active_zone():
    # high chem activation → active/intense zone → active productive flow
    assert dominant_loop(_state(0.7), "mixed", "FLOW") == "R1_Flow"


def test_dominant_loop_b1_homeostasis_default():
    # not flow/overload/burnout, not an active zone → the default attractor
    # chem → named_state «apathy», chem_sum 2.0 → «light» zone
    state = _state_chem((0.4, 0.5, 0.3, 0.4, 0.4))
    assert dominant_loop(state, "mixed", "FLOW") == "B1_Homeostasis"


# ── project(domain) (chunk 3) ────────────────────────────────────────────


def test_project_named_state_domain():
    out = project("named_state", _state(0.5))
    assert "named_state" in out and "balance" in out


def test_project_capacity_domain():
    out = project("capacity", _state(0.5), hrv_coherence=0.8)
    assert "activity_zone" in out
    assert out["activity_zone_rich"] is not None  # hrv_coherence given


def test_project_frequency_domain():
    out = project(
        "frequency", _state(0.5), hrv_coherence=0.9, hrv_rmssd=60.0, ne=0.2,
    )
    assert out["frequency_regime"] == "long_wave"
    assert "frequency_proximities" in out


def test_project_unknown_domain_returns_empty():
    assert project("nonsense", _state(0.5)) == {}


# ── Runtime integration (chunk 3) ────────────────────────────────────────


def test_state_snapshot_includes_dominant_loop_and_focus_residue():
    from api.runtime import Runtime
    rt = Runtime()
    snap = rt.state_snapshot()
    assert "dominant_loop" in snap
    assert "focus_residue" in snap
    assert snap["focus_residue"] == 0.0  # fresh substrate


def test_focus_residue_persists(tmp_path):
    from api.runtime import Runtime
    path = tmp_path / "bundle.json"
    rt = Runtime(data_path=path)
    rt.focus_residue.bump_regime_switch()
    saved = rt.focus_residue.value
    rt.save()

    rt2 = Runtime(data_path=path)
    rt2.load()
    assert rt2.focus_residue.value == saved


def test_reset_clears_focus_residue():
    from api.runtime import Runtime
    rt = Runtime()
    rt.focus_residue.bump_regime_switch()
    rt.reset()
    assert rt.focus_residue.value == 0.0


# ── named_state → 8-region Voronoi (chunk 4b) ────────────────────────────


def test_named_state_resolves_each_anchor():
    """A chem state sitting exactly on an anchor → that region wins."""
    for name, anchor in _NAMED_STATE_ANCHORS.items():
        assert named_state(_state_chem(anchor)) == name


def test_named_state_proximities_sum_to_one():
    prox = named_state_proximities(_state(0.5))
    assert len(prox) == 8
    assert abs(sum(prox.values()) - 1.0) < 1e-3
    assert all(0.0 <= v <= 1.0 for v in prox.values())


def test_named_state_proximities_peaks_at_nearest():
    for name, anchor in _NAMED_STATE_ANCHORS.items():
        prox = named_state_proximities(_state_chem(anchor))
        assert max(prox, key=prox.get) == name


# ── horizon_state (chunk 4b) ─────────────────────────────────────────────


def test_horizon_state_protective_freeze_highest_priority():
    # freeze_active wins over every other signal
    assert horizon_state(
        precision=0.9, hrv_coherence=0.1, freeze_active=True,
        recent_surprise=1.0, pe_degrading=True,
    ) == "protective_freeze"


def test_horizon_state_stabilize_on_low_hrv():
    assert horizon_state(precision=0.5, hrv_coherence=0.2) == "stabilize"


def test_horizon_state_conflict_on_pe_degrading():
    assert horizon_state(
        precision=0.5, hrv_coherence=0.8, pe_degrading=True,
    ) == "conflict"


def test_horizon_state_recovery_on_surprise_spike():
    assert horizon_state(
        precision=0.5, hrv_coherence=0.8, recent_surprise=0.5,
    ) == "recovery"


def test_horizon_state_precision_bands():
    assert horizon_state(precision=0.2, hrv_coherence=0.8) == "exploration"
    assert horizon_state(precision=0.9, hrv_coherence=0.8) == "execution"
    assert horizon_state(precision=0.6, hrv_coherence=0.8) == "integration"


def test_horizon_state_returns_known_label():
    assert horizon_state(precision=0.5) in HORIZON_STATES


# ── Runtime integration (chunk 4b) ───────────────────────────────────────


def test_state_snapshot_includes_named_proximities_and_horizon():
    from api.runtime import Runtime
    rt = Runtime()
    snap = rt.state_snapshot()
    assert len(snap["named_state_proximities"]) == 8
    assert abs(sum(snap["named_state_proximities"].values()) - 1.0) < 1e-3
    assert snap["horizon_state"] in HORIZON_STATES
