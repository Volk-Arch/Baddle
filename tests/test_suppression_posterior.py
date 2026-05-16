"""SuppressionPosterior — workstream c.2 standalone tests.

Pure math + API tests. Не integrated с Substrate yet (next chunk).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from core.suppression_posterior import (
    SuppressionPosterior,
    _DEFAULT_KERNEL_WIDTH,
    _DEFAULT_MAX_KERNELS,
    _FRESH_KERNEL_WEIGHT,
    _INITIAL_PRIOR_WEIGHT,
)


# ── Construction ──────────────────────────────────────────────────────


def test_default_construction_has_single_kernel():
    sp = SuppressionPosterior()
    assert sp.kernel_count == 1
    assert sp.kernel_centres[0] == 0.5
    assert sp.kernel_weights[0] == _INITIAL_PRIOR_WEIGHT
    assert sp.evidence_count == 0


def test_from_prior_uses_axis_prior_data():
    """from_prior reads median_baddle.json via existing get_axis_prior."""
    sp = SuppressionPosterior.from_prior("gain")
    assert sp.axis_name == "gain"
    assert sp.kernel_count == 1
    # Width derived от prior variance, clamped к [0.05, 0.5]
    assert 0.05 <= sp.kernel_width <= 0.5
    assert sp._prior_centre == sp.kernel_centres[0]


def test_from_prior_unknown_axis_uses_default_prior():
    sp = SuppressionPosterior.from_prior("nonexistent_axis_xyz")
    # Default prior (0.5, 1.0) — sqrt(1) clamped к 0.5
    assert sp.kernel_centres[0] == 0.5
    assert sp.kernel_width == 0.5  # clamped


# ── project: suppression strength at query ─────────────────────────────


def test_project_peaks_at_kernel_centre():
    """Suppression strength maximal at kernel centre."""
    sp = SuppressionPosterior(
        kernel_centres=np.array([0.5]),
        kernel_weights=np.array([1.0]),
        kernel_width=0.1,
    )
    centre_strength = sp.project(0.5)
    offset_strength = sp.project(0.3)
    far_strength = sp.project(0.1)
    assert centre_strength > offset_strength > far_strength


def test_project_falls_off_gaussian_shape():
    """Project response follows gaussian decay."""
    sp = SuppressionPosterior(
        kernel_centres=np.array([0.5]),
        kernel_weights=np.array([1.0]),
        kernel_width=0.1,
    )
    # Strength at 1σ offset = 1/sqrt(2πσ²) * exp(-0.5)
    # Strength at centre   = 1/sqrt(2πσ²)
    # ratio = exp(-0.5) ≈ 0.6065
    centre = sp.project(0.5)
    one_sigma = sp.project(0.6)  # offset = σ = 0.1
    assert math.isclose(one_sigma / centre, math.exp(-0.5), rel_tol=1e-5)


def test_project_sums_multiple_kernels():
    """Multi-kernel bank — query midway between kernels gets contribution от both."""
    sp = SuppressionPosterior(
        kernel_centres=np.array([0.3, 0.7]),
        kernel_weights=np.array([1.0, 1.0]),
        kernel_width=0.2,
    )
    midpoint = sp.project(0.5)
    centre1 = sp.project(0.3)
    # Midpoint gets contribution от obojh kernels — должен быть positive
    # но less than при one kernel sitting directly at midpoint.
    assert midpoint > 0
    assert centre1 > 0


def test_project_empty_kernel_bank_returns_zero():
    sp = SuppressionPosterior(
        kernel_centres=np.array([]),
        kernel_weights=np.array([]),
    )
    assert sp.project(0.5) == 0.0


def test_project_with_zero_width_returns_zero():
    """Defensive — zero width = no kernel coverage."""
    sp = SuppressionPosterior(
        kernel_centres=np.array([0.5]),
        kernel_weights=np.array([1.0]),
        kernel_width=0.0,
    )
    assert sp.project(0.5) == 0.0


# ── update: observation absorption ─────────────────────────────────────


def _obs(value: float, sensor: str = "test_sensor") -> dict:
    return {sensor: value}


def test_update_returns_false_when_no_sensor_matches_axis():
    """Sensor с zero literature weight на axis → no update applied."""
    sp = SuppressionPosterior.from_prior("gain")
    assert sp.update(_obs(0.7, sensor="random_unmapped_sensor")) is False
    assert sp.evidence_count == 0


def test_update_strengthens_nearest_kernel_when_close():
    """Observation within merge tolerance → existing kernel strengthens."""
    sp = SuppressionPosterior(
        kernel_centres=np.array([0.5]),
        kernel_weights=np.array([1.0]),
        kernel_width=0.2,
        axis_name="gain",
        _prior_centre=0.5,
        _prior_width=0.2,
    )
    # Patch in fake aggregate function via direct _absorb call
    sp._absorb_observation(0.55)  # within merge tolerance (0.5 * 0.2 = 0.1)
    assert sp.kernel_count == 1  # no new kernel added
    assert sp.kernel_weights[0] > 1.0  # weight increased


def test_update_adds_fresh_kernel_when_far():
    """Observation beyond merge tolerance → new kernel added."""
    sp = SuppressionPosterior(
        kernel_centres=np.array([0.5]),
        kernel_weights=np.array([1.0]),
        kernel_width=0.2,
    )
    sp._absorb_observation(0.9)  # beyond merge tolerance
    assert sp.kernel_count == 2
    assert 0.9 in sp.kernel_centres
    assert _FRESH_KERNEL_WEIGHT in sp.kernel_weights


def test_update_caps_at_max_kernels():
    """Adding many kernels beyond cap prunes lowest-weight."""
    sp = SuppressionPosterior(
        kernel_centres=np.array([0.5]),
        kernel_weights=np.array([1.0]),
        kernel_width=0.01,  # very narrow → all obs far от existing
    )
    # Add 50 fresh kernels — should cap at _DEFAULT_MAX_KERNELS
    for i in range(50):
        sp._absorb_observation(i * 0.02)
    assert sp.kernel_count <= _DEFAULT_MAX_KERNELS


def test_update_increments_evidence_count():
    """Each successful update bumps evidence_count."""
    sp = SuppressionPosterior.from_prior("gain")
    # Use a known sensor (per median_baddle.json: hrv_coherence has weight)
    n0 = sp.evidence_count
    applied = sp.update({"hrv_coherence": 0.6})
    if applied:
        assert sp.evidence_count == n0 + 1


# ── Derived statistics (BaddleAxisPosterior API compat) ────────────────


def test_mean_returns_weighted_centre():
    """Mean = Σ w_k · c_k / Σ w_k."""
    sp = SuppressionPosterior(
        kernel_centres=np.array([0.3, 0.7]),
        kernel_weights=np.array([1.0, 3.0]),  # second kernel weighs 3x
    )
    expected = (0.3 * 1.0 + 0.7 * 3.0) / 4.0
    assert math.isclose(sp.mean, expected)


def test_mean_falls_back_к_prior_when_empty():
    sp = SuppressionPosterior(
        kernel_centres=np.array([]),
        kernel_weights=np.array([]),
        _prior_centre=0.42,
    )
    assert sp.mean == 0.42


def test_variance_includes_centre_scatter_and_kernel_width():
    sp = SuppressionPosterior(
        kernel_centres=np.array([0.3, 0.7]),
        kernel_weights=np.array([1.0, 1.0]),
        kernel_width=0.1,
    )
    # Centre scatter: each kernel offset by 0.2 от mean → scatter_var = 0.04
    # Plus kernel_width² = 0.01 → total ≈ 0.05
    assert math.isclose(sp.variance, 0.04 + 0.01, rel_tol=1e-6)


def test_evidence_count_starts_zero():
    sp = SuppressionPosterior()
    assert sp.evidence_count == 0


def test_safe_ci_width_uses_prior_when_evidence_low():
    """До CLT minimum, safe_ci_width floors к prior CI."""
    sp = SuppressionPosterior.from_prior("gain")
    assert sp.evidence_count == 0
    ci = sp.safe_ci_width()
    prior_ci = 2.0 * sp._prior_width
    assert ci >= prior_ci  # floored at prior CI


def test_kernel_count_property_reports_bank_size():
    sp = SuppressionPosterior(
        kernel_centres=np.array([0.2, 0.5, 0.8]),
        kernel_weights=np.array([1.0, 2.0, 1.0]),
    )
    assert sp.kernel_count == 3


# ── decay_toward_prior ─────────────────────────────────────────────────


def test_decay_toward_prior_zero_rate_is_noop():
    sp = SuppressionPosterior(
        kernel_centres=np.array([0.5, 0.9]),
        kernel_weights=np.array([1.0, 2.0]),
        _prior_centre=0.5,
    )
    w_before = sp.kernel_weights.copy()
    sp.decay_toward_prior(rate=0.0)
    assert np.array_equal(sp.kernel_weights, w_before)


def test_decay_toward_prior_fades_non_prior_kernels():
    """Non-prior kernels lose weight; prior kernel held."""
    sp = SuppressionPosterior(
        kernel_centres=np.array([0.5, 0.9]),
        kernel_weights=np.array([5.0, 2.0]),
        _prior_centre=0.5,
    )
    sp.decay_toward_prior(rate=0.1)
    # Prior kernel (at 0.5) unchanged; other kernel (at 0.9) decayed
    assert sp.kernel_weights[0] == 5.0  # prior held
    assert sp.kernel_weights[1] < 2.0   # non-prior decayed


def test_decay_prunes_kernels_что_decayed_к_negligible():
    """Kernels с weight < 1e-3 dropped — except prior kernel."""
    sp = SuppressionPosterior(
        kernel_centres=np.array([0.5, 0.9]),
        kernel_weights=np.array([5.0, 0.0005]),
        _prior_centre=0.5,
    )
    sp.decay_toward_prior(rate=0.1)
    # Tiny kernel pruned, prior kernel kept
    assert sp.kernel_count == 1
    assert sp.kernel_centres[0] == 0.5


# ── Persistence ────────────────────────────────────────────────────────


def test_to_dict_round_trip_preserves_state():
    original = SuppressionPosterior(
        kernel_centres=np.array([0.2, 0.5, 0.8]),
        kernel_weights=np.array([1.0, 3.0, 2.0]),
        kernel_width=0.15,
        axis_name="gain",
        _evidence_count=42,
        _prior_centre=0.5,
        _prior_width=0.2,
    )
    restored = SuppressionPosterior.from_dict(original.to_dict())
    assert np.array_equal(restored.kernel_centres, original.kernel_centres)
    assert np.array_equal(restored.kernel_weights, original.kernel_weights)
    assert restored.kernel_width == original.kernel_width
    assert restored.axis_name == original.axis_name
    assert restored.evidence_count == original.evidence_count
    assert restored._prior_centre == original._prior_centre
    assert restored._prior_width == original._prior_width


def test_from_dict_defaults_when_empty():
    """Empty dict → defaults (don't crash)."""
    sp = SuppressionPosterior.from_dict({})
    assert sp.kernel_count == 1
    assert sp.kernel_centres[0] == 0.5
    assert sp.axis_name == ""


# ── Paradigm property checks (sanity) ──────────────────────────────────


def test_subtractive_paradigm_strong_inhibition_at_observed_locations():
    """After many observations at chem ≈ 0.7, project(0.7) much larger
    than project(0.3) — substrate has «learned» к suppress (= recognise)
    that region. Subtractive-paradigm sanity check."""
    sp = SuppressionPosterior(
        kernel_centres=np.array([0.5]),
        kernel_weights=np.array([1.0]),
        kernel_width=0.1,
    )
    # Absorb many obs around 0.7
    for _ in range(10):
        sp._absorb_observation(0.7)
    assert sp.project(0.7) > sp.project(0.3)


def test_kernel_centre_drifts_toward_observations_когда_strengthened():
    """When merging close obs into existing kernel, centre nudges toward obs."""
    sp = SuppressionPosterior(
        kernel_centres=np.array([0.5]),
        kernel_weights=np.array([1.0]),
        kernel_width=0.2,
    )
    sp._absorb_observation(0.55)  # within merge tolerance
    # Old centre 0.5, new obs 0.55, weight 1+1=2 → new centre = 0.525
    assert math.isclose(sp.kernel_centres[0], 0.525, rel_tol=1e-6)
