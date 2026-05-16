"""Paradigm-agnostic posteriors-module helpers: aggregation, bias-field,
prior-cache. SuppressionPosterior-specific tests live в
test_suppression_posterior.py."""

import numpy as np

from core.couplings import CouplingMatrix
from core.langevin import langevin_step
from core.posteriors import (
    aggregate_multi_source,
    bias_from_posteriors,
    make_default_posteriors,
    reset_prior_cache,
    set_prior_cache,
)
from core.state_vector import AUX_AXES, CHEM_AXES, StateVector
from core.suppression_posterior import SuppressionPosterior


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


def test_make_default_posteriors_returns_suppression_bank():
    """c.2 paradigm shift: default bank = SuppressionPosterior, not
    additive BaddleAxisPosterior."""
    posteriors = make_default_posteriors()
    for name in CHEM_AXES + AUX_AXES:
        assert name in posteriors
        assert isinstance(posteriors[name], SuppressionPosterior)
        assert posteriors[name].axis_name == name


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
    posteriors = {"gain": SuppressionPosterior.from_prior("gain")}
    bias = bias_from_posteriors(posteriors)
    assert bias.shape == (StateVector.n_units(),)
    assert abs(bias[0] - 0.5) < 1e-9  # gain prior mean
    for i in range(1, StateVector.n_units()):
        assert bias[i] == 0.0


def test_settling_with_bias_attracts_toward_posterior_means():
    """Bias from posteriors → state drifts toward bias values (chem axes).

    Post-c.2: posterior.mean comes от kernel-bank weighted-mean. Forcing
    a kernel centred at 0.9 via absorb shifts the bank's effective mean
    upward, bias follows.
    """
    rng = np.random.default_rng(42)
    couplings = CouplingMatrix(n_units=StateVector.n_units(), seed=7, scale=0.05)
    posteriors = make_default_posteriors()
    # Strongly bias `gain` upward and `damping` downward via repeated absorb
    for _ in range(20):
        posteriors["gain"].absorb(0.9)
        posteriors["damping"].absorb(0.1)
    bias = bias_from_posteriors(posteriors)
    state = StateVector(
        chem=np.full(5, 0.5),
        aux=np.zeros(3),
        body=np.zeros(3),
    )
    for _ in range(2000):
        state = langevin_step(
            state, couplings, bias=bias, dt=0.05, sigma=0.02, rng=rng,
        )
    assert state.chem[0] > 0.7, f"gain={state.chem[0]:.3f}, expected > 0.7"
    assert state.chem[4] < 0.3, f"damping={state.chem[4]:.3f}, expected < 0.3"


def test_set_prior_cache_override():
    """set_prior_cache + reset_prior_cache for test isolation."""
    custom = {"axes": {"test_axis": {"mean": 0.7, "variance": 0.01}}}
    set_prior_cache(custom)
    p = SuppressionPosterior.from_prior("test_axis")
    assert abs(p.kernel_centres[0] - 0.7) < 1e-9
    reset_prior_cache()
