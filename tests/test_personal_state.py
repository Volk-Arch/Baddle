"""Tests for PersonalState — substrate primitive с posterior (Rule 9, Slice 0).

См. src/substrate/personal_state.py + planning/continuous-substrate.md.
"""
import pytest

from src.substrate.personal_state import (
    PersonalState,
    aggregate_multi_source,
    bayesian_update,
    get_axis_prior,
    get_sensor_weight,
    reset_prior_cache,
    set_prior_cache,
)


# ── Median-person prior fixture ───────────────────────────────────────────


@pytest.fixture
def mock_median_person():
    """Override prior cache с synthetic data — cleaner чем file I/O."""
    data = {
        "axes": {
            "gain":      {"mean": 0.5, "variance": 0.04},
            "hyst":      {"mean": 0.5, "variance": 0.04},
            "aperture":  {"mean": 0.5, "variance": 0.04},
            "valence":   {"mean": 0.0, "variance": 0.16},
        },
        "sensor_reliability": {
            "hrv_coherence":         {"hyst": 1.0},
            "hrv_stress":            {"aperture": 1.0},
            "engagement_signal":     {"gain": 1.0},
            "response_latency_var":  {"hyst": 0.4},
            "sentiment_volatility":  {"hyst": 0.3, "valence": 0.6},
            "feedback_accept_rate":  {"gain": 0.5},
        },
    }
    set_prior_cache(data)
    yield data
    reset_prior_cache()


@pytest.fixture
def empty_prior():
    """Override cache с empty dict → fallback (0.5, 1.0) на всех axes."""
    set_prior_cache({"axes": {}, "sensor_reliability": {}})
    yield
    reset_prior_cache()


# ── bayesian_update math ──────────────────────────────────────────────────


def test_bayesian_update_basic_identity():
    """Prior + obs с равными var → posterior средним между ними."""
    new_mean, new_var = bayesian_update(0.0, 1.0, 1.0, 1.0)
    assert new_mean == pytest.approx(0.5)
    assert new_var == pytest.approx(0.5)


def test_bayesian_update_shrinkage_with_evidence():
    """Многократный update тем же obs → posterior сходится к obs, var ↓."""
    mean, var = 0.0, 1.0
    for _ in range(100):
        mean, var = bayesian_update(mean, var, 0.7, 1.0)
    assert mean == pytest.approx(0.7, abs=0.01)
    assert var < 0.02


def test_bayesian_update_high_obs_variance_keeps_prior():
    """Noisy obs (huge var) почти не двигает posterior."""
    new_mean, _ = bayesian_update(0.5, 0.04, 0.9, 1000.0)
    assert new_mean == pytest.approx(0.5, abs=0.01)


def test_bayesian_update_low_obs_variance_dominates():
    """Sharp obs (low var) перетягивает posterior к obs."""
    new_mean, _ = bayesian_update(0.5, 0.04, 0.9, 0.001)
    assert new_mean == pytest.approx(0.9, abs=0.01)


def test_bayesian_update_degenerate_returns_prior():
    """Zero variance → unchanged prior."""
    assert bayesian_update(0.5, 0.0, 0.9, 1.0) == (0.5, 0.0)
    assert bayesian_update(0.5, 1.0, 0.9, 0.0) == (0.5, 1.0)


# ── aggregate_multi_source ────────────────────────────────────────────────


def test_aggregate_single_primary_sensor(mock_median_person):
    """Один primary sensor (weight=1.0) → obs_var=1.0, mean=value."""
    obs, var = aggregate_multi_source({"hrv_coherence": 0.7}, "hyst")
    assert obs == pytest.approx(0.7)
    assert var == pytest.approx(1.0)


def test_aggregate_multiple_sensors_increases_precision(mock_median_person):
    """Несколько sensors на один axis → total weight↑ → var↓."""
    obs, var = aggregate_multi_source({
        "hrv_coherence": 0.7,             # weight 1.0
        "response_latency_var": 0.6,      # weight 0.4
    }, "hyst")
    # weighted avg: (0.7*1.0 + 0.6*0.4) / (1.0 + 0.4) = 0.94 / 1.4
    assert obs == pytest.approx(0.94 / 1.4, abs=1e-6)
    # obs_var = 1 / total_weight = 1 / 1.4
    assert var == pytest.approx(1.0 / 1.4, abs=1e-6)


def test_aggregate_irrelevant_sensors_excluded(mock_median_person):
    """Sensor с weight=0 для axis игнорируется (e.g. hrv_stress для hyst)."""
    obs, var = aggregate_multi_source({
        "hrv_coherence": 0.7,    # primary для hyst
        "hrv_stress": 0.3,       # для aperture, не для hyst → 0 weight
    }, "hyst")
    assert obs == pytest.approx(0.7)
    assert var == pytest.approx(1.0)


def test_aggregate_no_relevant_sensors_returns_none(mock_median_person):
    """Все sensors irrelevant для axis → None."""
    result = aggregate_multi_source({"hrv_stress": 0.5}, "hyst")
    assert result is None


def test_aggregate_empty_observations_returns_none(mock_median_person):
    assert aggregate_multi_source({}, "hyst") is None


def test_aggregate_unknown_axis_returns_none(mock_median_person):
    """Axis не в файле → no sensor weights → None."""
    result = aggregate_multi_source({"hrv_coherence": 0.7}, "nonexistent_axis")
    assert result is None


# ── Prior loading + caching ───────────────────────────────────────────────


def test_get_axis_prior_from_file(mock_median_person):
    mean, var = get_axis_prior("gain")
    assert mean == 0.5
    assert var == 0.04


def test_get_axis_prior_fallback_for_unknown(mock_median_person):
    """Unknown axis → wide-prior fallback (0.5, 1.0)."""
    assert get_axis_prior("unknown_xyz") == (0.5, 1.0)


def test_get_axis_prior_no_file_fallback(empty_prior):
    """Нет median_person.json → fallback на любом axis."""
    assert get_axis_prior("gain") == (0.5, 1.0)


def test_get_sensor_weight_primary(mock_median_person):
    assert get_sensor_weight("hrv_coherence", "hyst") == 1.0


def test_get_sensor_weight_proxy(mock_median_person):
    assert get_sensor_weight("response_latency_var", "hyst") == 0.4


def test_get_sensor_weight_unknown_zero(mock_median_person):
    assert get_sensor_weight("unknown_sensor", "hyst") == 0.0
    assert get_sensor_weight("hrv_coherence", "unknown_axis") == 0.0


# ── PersonalState ─────────────────────────────────────────────────────────


def test_personal_state_from_prior_loads_median(mock_median_person):
    state = PersonalState.from_prior("gain")
    assert state.mean == 0.5
    assert state.variance == 0.04
    assert state.evidence_count == 0
    assert state.axis_name == "gain"


def test_personal_state_update_integrates_observation(mock_median_person):
    state = PersonalState.from_prior("hyst")
    initial_var = state.variance
    applied = state.update({"hrv_coherence": 0.8})
    assert applied is True
    assert state.evidence_count == 1
    # Posterior сдвинулся к obs, variance сужается
    assert state.mean > 0.5  # начало 0.5, obs 0.8
    assert state.variance < initial_var


def test_personal_state_update_no_relevant_sensors_no_change(mock_median_person):
    state = PersonalState.from_prior("hyst")
    snapshot = (state.mean, state.variance, state.evidence_count)
    # hrv_stress не для hyst
    applied = state.update({"hrv_stress": 0.5})
    assert applied is False
    assert (state.mean, state.variance, state.evidence_count) == snapshot


def test_personal_state_update_empty_observations(mock_median_person):
    state = PersonalState.from_prior("hyst")
    assert state.update({}) is False
    assert state.evidence_count == 0


def test_personal_state_ci_width(mock_median_person):
    state = PersonalState(mean=0.5, variance=0.04, axis_name="hyst")
    assert state.ci_width == pytest.approx(0.4)  # 2 × √0.04


def test_personal_state_is_confident_threshold(mock_median_person):
    """is_confident = ci_width < threshold."""
    state = PersonalState(mean=0.5, variance=0.04, axis_name="hyst")
    # ci_width ≈ 0.4
    assert state.is_confident(threshold=0.5) is True
    assert state.is_confident(threshold=0.3) is False
    # После shrinkage CI узкий
    state.variance = 0.001
    assert state.is_confident(threshold=0.1) is True


def test_personal_state_normalized_deviation(mock_median_person):
    """normalized_deviation = (current - mean) / σ."""
    state = PersonalState(mean=0.5, variance=0.04, axis_name="hyst")
    # σ = √0.04 = 0.2
    assert state.normalized_deviation(0.7) == pytest.approx(1.0)
    assert state.normalized_deviation(0.9) == pytest.approx(2.0)
    assert state.normalized_deviation(0.5) == pytest.approx(0.0)


def test_personal_state_normalized_deviation_degenerate():
    state = PersonalState(mean=0.5, variance=0.0, axis_name="hyst")
    assert state.normalized_deviation(0.7) == 0.0


def test_personal_state_to_dict_from_dict_roundtrip(mock_median_person):
    state = PersonalState.from_prior("gain")
    state.update({"engagement_signal": 0.7})
    d = state.to_dict()
    restored = PersonalState.from_dict(d)
    assert restored.mean == state.mean
    assert restored.variance == state.variance
    assert restored.evidence_count == state.evidence_count
    assert restored.axis_name == state.axis_name


# ── Synthetic «бабушка» vs «парень» — showcase test ──────────────────────


def test_granny_vs_guy_same_logic_different_posteriors(mock_median_person):
    """Same code, different observations → divergent personal posteriors.

    Бабушка: устойчиво низкие HRV coherence (slow ВНС, low arousal).
    Парень: высокие coherence (responsive, energetic).

    Обе стартуют с одного prior, посылают N=100 observations, и должны:
    - Posterior mean diverge (granny ~0.3, guy ~0.7)
    - is_confident(0.5) → True для обоих (накопили evidence)
    - Same compensation logic: normalized_deviation(personal_obs) ≈ 0
      для каждой — relative to their own baseline.

    N=100 нужно потому что prior сравнительно tight (var=0.04, prec=25).
    Это **realistic Bayesian convergence**: tight prior требует много
    evidence; loose prior (бо́льший variance) сошёлся бы быстрее.
    """
    granny = PersonalState.from_prior("hyst")
    guy = PersonalState.from_prior("hyst")
    assert granny.mean == guy.mean  # начинают одинаково

    for _ in range(100):
        granny.update({"hrv_coherence": 0.30})
        guy.update({"hrv_coherence": 0.70})

    assert granny.mean == pytest.approx(0.30, abs=0.05)
    assert guy.mean == pytest.approx(0.70, abs=0.05)
    assert granny.is_confident(threshold=0.5)
    assert guy.is_confident(threshold=0.5)

    # Same compensation logic — relative deviation для personal baseline
    # ОДИН absolute number 0.3: для granny = на baseline, для guy = severe drop.
    granny_dev = granny.normalized_deviation(0.30)
    guy_dev = guy.normalized_deviation(0.30)
    assert abs(granny_dev) < 0.5     # near granny's baseline
    assert guy_dev < -2.0            # severe deviation для guy


def test_hrv_missing_proxies_hold_posterior(mock_median_person):
    """Без HRV (Polar disconnected) proxies всё ещё updating posterior,
    но slower / wider CI.

    Primary имеет weight=1.0 → каждый update даёт +1.0 precision.
    Proxy (response_latency_var) имеет weight=0.4 → +0.4 precision.
    После N updates: primary получит больше precision → mean ближе к obs +
    variance ниже. Это **graceful degradation** Polar-less environment.
    """
    primary = PersonalState.from_prior("hyst")
    proxy_only = PersonalState.from_prior("hyst")

    for _ in range(20):
        primary.update({"hrv_coherence": 0.7})
        proxy_only.update({"response_latency_var": 0.7})

    # Both moved from prior 0.5 toward observed 0.7, но primary moved further
    assert primary.mean > 0.55
    assert proxy_only.mean > 0.5
    assert primary.mean > proxy_only.mean
    # Primary CI узче (sharper updates от primary sensor)
    assert primary.variance < proxy_only.variance


def test_cold_start_behavior_first_tick(mock_median_person):
    """С первого тика state работает (на prior); evidence_count=0."""
    state = PersonalState.from_prior("aperture")
    # Без updates — values из prior
    assert state.mean == 0.5   # neutral midpoint per Slice 0g+ aperture prior
    assert state.variance == 0.04
    assert state.evidence_count == 0
    # is_confident на default threshold False (CI ≈ 0.4 > 0.1)
    assert not state.is_confident()
    # normalized_deviation работает с первого тика
    dev = state.normalized_deviation(0.7)
    assert dev > 0


# ── Slice 0g: personal τ recovery tracker ────────────────────────────────


def test_personal_tau_none_until_min_samples(mock_median_person):
    """Без recovery events — personal_tau_s = None."""
    state = PersonalState.from_prior("hyst")
    assert state.personal_tau_s is None


def test_recovery_event_recorded_on_return_to_baseline(mock_median_person):
    """Deviation > 2σ затем возврат < 1σ → recovery duration recorded."""
    state = PersonalState.from_prior("hyst")
    # Push posterior strongly (low obs_var) toward 0.9 — fast deviation
    base_ts = 1000.0
    # Multiple sharp updates → mean drift into deviated zone
    for i in range(15):
        state.update({"hrv_coherence": 0.95}, ts=base_ts + i)
    # Mean now far from prior 0.5 — deviated
    assert state._is_deviated is True
    # Now drive back toward 0.5
    for i in range(50):
        state.update({"hrv_coherence": 0.5}, ts=base_ts + 100 + i)
    # Should have recorded one recovery duration
    assert len(state._recovery_durations) >= 1
    duration = state._recovery_durations[0]
    assert duration > 0


def test_personal_tau_median_after_three_recoveries(mock_median_person):
    """3+ recovery events → median = personal_tau_s."""
    state = PersonalState.from_prior("hyst")
    # Manually pump 3 deviation/recovery cycles
    for cycle in range(3):
        base = 1000.0 + cycle * 1000
        # Deviate
        for i in range(15):
            state.update({"hrv_coherence": 0.95}, ts=base + i)
        # Recover
        for i in range(30):
            state.update({"hrv_coherence": 0.5}, ts=base + 100 + i * 5)
    assert len(state._recovery_durations) >= 3
    tau = state.personal_tau_s
    assert tau is not None
    assert tau > 0


def test_recovery_duration_persists_via_to_dict(mock_median_person):
    """_recovery_durations serializes / restores."""
    state = PersonalState.from_prior("hyst")
    state._recovery_durations.append(120.0)
    state._recovery_durations.append(180.0)
    state._recovery_durations.append(240.0)
    d = state.to_dict()
    assert "_recovery_durations" in d
    restored = PersonalState.from_dict(d)
    assert len(restored._recovery_durations) == 3
    assert restored.personal_tau_s == 180.0  # median


def test_no_recovery_for_continuous_baseline_obs(mock_median_person):
    """Constant baseline observations → no deviations registered."""
    state = PersonalState.from_prior("hyst")
    for i in range(30):
        state.update({"hrv_coherence": 0.5}, ts=1000.0 + i)
    assert state._is_deviated is False
    assert len(state._recovery_durations) == 0
    assert state.personal_tau_s is None


def test_granny_vs_guy_different_recovery_rates(mock_median_person):
    """Бабушка медленно восстанавливается (τ большой), парень быстро."""
    granny = PersonalState.from_prior("hyst")
    guy = PersonalState.from_prior("hyst")

    # Both have 3 deviation cycles; granny takes 5x longer to recover
    for cycle in range(3):
        # Granny: deviation at base, recovery 500s later
        granny_base = 1000.0 + cycle * 5000
        for i in range(15):
            granny.update({"hrv_coherence": 0.95}, ts=granny_base + i)
        for i in range(30):
            granny.update({"hrv_coherence": 0.5}, ts=granny_base + 100 + i * 20)
        # Guy: deviation at base, recovery 100s later (5x faster)
        guy_base = 1000.0 + cycle * 1000
        for i in range(15):
            guy.update({"hrv_coherence": 0.95}, ts=guy_base + i)
        for i in range(30):
            guy.update({"hrv_coherence": 0.5}, ts=guy_base + 50 + i * 4)

    assert granny.personal_tau_s is not None
    assert guy.personal_tau_s is not None
    assert granny.personal_tau_s > guy.personal_tau_s
