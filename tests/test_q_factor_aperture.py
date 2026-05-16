"""Q-factor + aperture surface metrics tests.

Per `docs/resonance-model.md` § Конус как резонатор:
- Q-factor = precision × coherence
- Aperture = geometric cone width (NE-driven)
"""

from __future__ import annotations

import math

import numpy as np

from core.posteriors import BaddleAxisPosterior
from core.projections import (
    aperture_radians,
    posterior_confidence,
    q_factor,
)
from core.state_vector import StateVector


# ── posterior_confidence ──────────────────────────────────────────────────


def test_posterior_confidence_none_returns_zero():
    assert posterior_confidence(None) == 0.0


def test_posterior_confidence_wide_ci_low_confidence():
    p = BaddleAxisPosterior(
        mean=0.5, variance=0.5, evidence_count=100,
        axis_name="gain", _prior_mean=0.5, _prior_var=0.04,
    )
    conf = posterior_confidence(p)
    # variance 0.5 → CI width ~1.4 → confidence clamped к 0
    assert conf < 0.1


def test_posterior_confidence_tight_ci_high():
    p = BaddleAxisPosterior(
        mean=0.5, variance=0.001, evidence_count=100,
        axis_name="gain", _prior_mean=0.5, _prior_var=0.04,
    )
    conf = posterior_confidence(p)
    # variance 0.001 → CI width ~0.06 → confidence ~0.94
    assert conf > 0.8


def test_posterior_confidence_pre_clt_uses_floor():
    """Pre-CLT (evidence < 30), `safe_ci_width` floors к prior CI."""
    p = BaddleAxisPosterior(
        mean=0.5, variance=0.001, evidence_count=5,
        axis_name="gain", _prior_mean=0.5, _prior_var=0.04,
    )
    conf = posterior_confidence(p)
    # prior_var=0.04, prior σ=0.2, prior CI=0.4 → confidence ~0.6
    # Even though posterior var tiny, safe_ci_width returns prior CI
    assert conf < 0.7


# ── q_factor ───────────────────────────────────────────────────────────────


def test_q_factor_empty_posteriors_returns_zero():
    body = np.zeros(3)
    assert q_factor({}, body) == 0.0


def test_q_factor_zero_phases_returns_zero():
    # No phases → coherence undefined, returns 0
    posteriors = {"gain": BaddleAxisPosterior(
        mean=0.5, variance=0.001, evidence_count=100,
        axis_name="gain", _prior_mean=0.5, _prior_var=0.04,
    )}
    assert q_factor(posteriors, np.array([])) == 0.0


def test_q_factor_high_precision_high_coherence():
    """Tight posterior + locked phases → Q close к 1."""
    posteriors = {"gain": BaddleAxisPosterior(
        mean=0.5, variance=0.001, evidence_count=100,
        axis_name="gain", _prior_mean=0.5, _prior_var=0.04,
    )}
    # All-zero phases → perfect coherence (R=1)
    body = np.zeros(3)
    tw = np.zeros(3)
    q = q_factor(posteriors, body, timewave_phases=tw)
    assert q > 0.8


def test_q_factor_high_precision_low_coherence():
    """Confident posterior но scattered phases → low Q."""
    posteriors = {"gain": BaddleAxisPosterior(
        mean=0.5, variance=0.001, evidence_count=100,
        axis_name="gain", _prior_mean=0.5, _prior_var=0.04,
    )}
    # Phases scattered around circle → R near 0
    body = np.array([0.0, 2 * math.pi / 3, 4 * math.pi / 3])
    q = q_factor(posteriors, body)
    assert q < 0.2


def test_q_factor_clamped_to_unit():
    posteriors = {"gain": BaddleAxisPosterior(
        mean=0.5, variance=0.0001, evidence_count=1000,
        axis_name="gain", _prior_mean=0.5, _prior_var=0.04,
    )}
    body = np.zeros(3)
    q = q_factor(posteriors, body)
    assert 0.0 <= q <= 1.0


def test_q_factor_uses_primary_axis_kwarg():
    """primary_axis selects which posterior contributes precision."""
    posteriors = {
        "gain": BaddleAxisPosterior(
            mean=0.5, variance=0.5, evidence_count=100,
            axis_name="gain", _prior_mean=0.5, _prior_var=0.04,
        ),  # low precision
        "aperture": BaddleAxisPosterior(
            mean=0.5, variance=0.001, evidence_count=100,
            axis_name="aperture", _prior_mean=0.5, _prior_var=0.04,
        ),  # high precision
    }
    body = np.zeros(3)
    q_gain = q_factor(posteriors, body, primary_axis="gain")
    q_aperture = q_factor(posteriors, body, primary_axis="aperture")
    assert q_aperture > q_gain


# ── aperture_radians ───────────────────────────────────────────────────────


def test_aperture_max_when_ne_zero():
    """chem[2]=0 (NE quiet) → wide aperture."""
    state = StateVector(
        chem=np.array([0.5, 0.5, 0.0, 0.5, 0.5]),
        aux=np.array([0.5, 0.5, 0.5]),
        body=np.zeros(3),
    )
    ap = aperture_radians(state)
    assert math.isclose(ap, math.pi / 2, abs_tol=1e-6)


def test_aperture_min_when_ne_high():
    """chem[2]=1 (NE max) → narrow aperture."""
    state = StateVector(
        chem=np.array([0.5, 0.5, 1.0, 0.5, 0.5]),
        aux=np.array([0.5, 0.5, 0.5]),
        body=np.zeros(3),
    )
    ap = aperture_radians(state)
    assert math.isclose(ap, math.pi / 12, abs_tol=1e-6)


def test_aperture_monotonic_decreasing_with_ne():
    """As NE increases, aperture narrows monotonically."""
    ne_values = [0.0, 0.25, 0.5, 0.75, 1.0]
    aps: list[float] = []
    for ne in ne_values:
        state = StateVector(
            chem=np.array([0.5, 0.5, ne, 0.5, 0.5]),
            aux=np.array([0.5, 0.5, 0.5]),
            body=np.zeros(3),
        )
        aps.append(aperture_radians(state))
    for a, b in zip(aps, aps[1:]):
        assert a > b, f"aperture should decrease as NE rises; got {aps}"


def test_aperture_clamped_for_extreme_ne():
    """Out-of-range chem values clamped к [0, 1]."""
    state_high = StateVector(
        chem=np.array([0.5, 0.5, 5.0, 0.5, 0.5]),
        aux=np.array([0.5, 0.5, 0.5]),
        body=np.zeros(3),
    )
    state_low = StateVector(
        chem=np.array([0.5, 0.5, -2.0, 0.5, 0.5]),
        aux=np.array([0.5, 0.5, 0.5]),
        body=np.zeros(3),
    )
    assert math.isclose(aperture_radians(state_high), math.pi / 12, abs_tol=1e-6)
    assert math.isclose(aperture_radians(state_low), math.pi / 2, abs_tol=1e-6)


# ── Runtime integration ───────────────────────────────────────────────────


def test_runtime_state_snapshot_exposes_q_factor_and_aperture():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    snap = rt.state_snapshot()
    assert "q_factor" in snap
    assert "aperture_radians" in snap
    assert 0.0 <= snap["q_factor"] <= 1.0
    assert math.pi / 12 <= snap["aperture_radians"] <= math.pi / 2


def test_runtime_q_factor_drops_when_state_scattered():
    """Manipulate body phases — Q should drop with scattered phases."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    # Pin timewaves к a coherent (all-zero) phase state. q_factor() blends
    # body + timewave phases, so without this the test is at the mercy of
    # wall-clock timewave phases — a timewave sum pointing against the body
    # can invert the ordering (flaky). t_seconds=0 → phases() == [0, 0, 0].
    rt.substrate.timewaves.t_seconds = 0.0
    # Sharpen primary posterior — fix precision high
    rt.substrate.posteriors["gain"].variance = 0.001
    rt.substrate.posteriors["gain"].evidence_count = 100

    # Coherent phases — high Q
    rt.loop.state.body[:] = 0.0
    q_coh = rt.state_snapshot()["q_factor"]

    # Scattered phases — low Q
    rt.loop.state.body[:] = np.array([0.0, 2 * math.pi / 3, 4 * math.pi / 3])
    q_scat = rt.state_snapshot()["q_factor"]

    assert q_coh > q_scat
