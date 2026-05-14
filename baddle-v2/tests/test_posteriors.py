"""BaddleAxisPosterior + bias-from-posteriors integration tests."""

import numpy as np

from core.couplings import CouplingMatrix
from core.langevin import langevin_step
from core.posteriors import (
    BaddleAxisPosterior,
    aggregate_multi_source,
    bayesian_update,
    bias_from_posteriors,
    make_default_posteriors,
    reset_prior_cache,
    set_prior_cache,
)
from core.state_vector import AUX_AXES, CHEM_AXES, StateVector


def test_posterior_loads_from_median_prior():
    p = BaddleAxisPosterior.from_prior("gain")
    assert abs(p.mean - 0.5) < 1e-6
    assert abs(p.variance - 0.04) < 1e-6
    assert p.evidence_count == 0
    assert p.axis_name == "gain"


def test_posterior_update_shifts_toward_observation():
    p = BaddleAxisPosterior.from_prior("gain")
    initial_mean = p.mean
    initial_var = p.variance
    applied = p.update({"engagement_signal": 1.0})
    assert applied is True
    assert p.mean > initial_mean
    assert p.evidence_count == 1
    assert p.variance < initial_var


def test_posterior_update_irrelevant_sensor_returns_false():
    p = BaddleAxisPosterior.from_prior("burnout")
    initial_mean = p.mean
    applied = p.update({"engagement_signal": 1.0})  # gain-only sensor
    assert applied is False
    assert p.mean == initial_mean
    assert p.evidence_count == 0


def test_bayesian_update_combines_precisions():
    new_mean, new_var = bayesian_update(0.5, 0.04, 0.8, 0.04)
    assert abs(new_mean - 0.65) < 1e-9
    assert abs(new_var - 0.02) < 1e-9


def test_bayesian_update_degenerate_returns_prior():
    assert bayesian_update(0.5, 0.0, 0.8, 0.04) == (0.5, 0.0)
    assert bayesian_update(0.5, 0.04, 0.8, 0.0) == (0.5, 0.04)


def test_aggregate_multi_source_weights_correctly():
    obs = {"hrv_coherence": 0.6, "hrv_rmssd": 0.4}
    result = aggregate_multi_source(obs, "hyst")
    assert result is not None
    obs_mean, obs_var = result
    expected_mean = (0.6 * 1.0 + 0.4 * 0.7) / 1.7
    assert abs(obs_mean - expected_mean) < 1e-9
    assert abs(obs_var - 1 / 1.7) < 1e-9


def test_aggregate_unknown_axis_returns_none():
    assert aggregate_multi_source({"hrv_coherence": 0.5}, "burnout") is None


def test_aggregate_empty_observations_returns_none():
    assert aggregate_multi_source({}, "gain") is None


def test_bias_from_posteriors_layout():
    posteriors = make_default_posteriors()
    bias = bias_from_posteriors(posteriors)
    assert bias.shape == (StateVector.n_units(),)
    n_chem_aux = len(CHEM_AXES) + len(AUX_AXES)
    for i, name in enumerate(CHEM_AXES + AUX_AXES):
        assert abs(bias[i] - posteriors[name].mean) < 1e-9
    for i in range(n_chem_aux, StateVector.n_units()):
        assert bias[i] == 0.0


def test_bias_from_partial_posteriors():
    """Missing axes → 0 в bias (graceful)."""
    posteriors = {"gain": BaddleAxisPosterior.from_prior("gain")}
    bias = bias_from_posteriors(posteriors)
    assert bias.shape == (StateVector.n_units(),)
    assert abs(bias[0] - 0.5) < 1e-9  # gain
    for i in range(1, StateVector.n_units()):
        assert bias[i] == 0.0


def test_settling_with_bias_attracts_toward_posterior_means():
    """Bias from posteriors → state drifts toward bias values (chem axes)."""
    rng = np.random.default_rng(42)
    couplings = CouplingMatrix(n_units=StateVector.n_units(), seed=7, scale=0.05)
    posteriors = make_default_posteriors()
    posteriors["gain"].mean = 0.9
    posteriors["damping"].mean = 0.1
    bias = bias_from_posteriors(posteriors)

    state = StateVector(
        chem=np.full(5, 0.5),
        aux=np.zeros(3),
        body=np.zeros(3),
    )

    for _ in range(2000):
        state = langevin_step(state, couplings, bias=bias, dt=0.05, sigma=0.02, rng=rng)

    assert state.chem[0] > 0.7, f"gain={state.chem[0]:.3f}, expected > 0.7"
    assert state.chem[4] < 0.3, f"damping={state.chem[4]:.3f}, expected < 0.3"


def test_recovery_tracking_persistent_deviation():
    """3 consecutive deviating obs → entry; 3 calm → exit + record duration."""
    p = BaddleAxisPosterior.from_prior("gain")
    # Prior σ=0.2; 0.95 - 0.5 = 0.45 = 2.25σ → deviating
    p.update({"engagement_signal": 0.95}, ts=10.0)
    p.update({"engagement_signal": 0.95}, ts=20.0)
    p.update({"engagement_signal": 0.95}, ts=30.0)
    assert p._is_deviated is True
    assert p._deviation_start_ts == 30.0

    # Recovery: obs near prior_mean (within 1σ = ±0.2)
    p.update({"engagement_signal": 0.5}, ts=40.0)
    p.update({"engagement_signal": 0.5}, ts=50.0)
    p.update({"engagement_signal": 0.5}, ts=60.0)
    assert p._is_deviated is False
    assert len(p._recovery_durations) == 1
    assert p._recovery_durations[0] == 30.0


def test_safe_ci_width_uses_prior_floor_until_clt():
    """Pre-CLT: max(posterior, prior) σ floor."""
    p = BaddleAxisPosterior.from_prior("gain")
    # Cold start: posterior σ = √0.04 = 0.2; prior σ = 0.2; floor = 0.4 (k=2)
    assert abs(p.safe_ci_width() - 0.4) < 1e-9
    # Even with one sharp observation, prior floor holds
    p.update({"engagement_signal": 0.5})
    assert p.safe_ci_width() >= 0.4 - 1e-9  # prior floor still applied


def test_serialization_roundtrip():
    p = BaddleAxisPosterior.from_prior("gain")
    p.update({"engagement_signal": 0.7}, ts=100.0)
    d = p.to_dict()
    p2 = BaddleAxisPosterior.from_dict(d)
    assert p2.mean == p.mean
    assert p2.variance == p.variance
    assert p2.evidence_count == p.evidence_count
    assert p2.axis_name == p.axis_name


def test_set_prior_cache_override():
    """set_prior_cache + reset_prior_cache for test isolation."""
    custom = {"axes": {"test_axis": {"mean": 0.7, "variance": 0.01}}}
    set_prior_cache(custom)
    p = BaddleAxisPosterior.from_prior("test_axis")
    assert abs(p.mean - 0.7) < 1e-9
    assert abs(p.variance - 0.01) < 1e-9
    reset_prior_cache()
