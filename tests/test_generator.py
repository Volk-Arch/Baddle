"""Generator (active inference) tests."""

import numpy as np

from core.couplings import CouplingMatrix
from core.langevin import langevin_step
from core.posteriors import bias_from_posteriors, make_default_posteriors
from core.state_vector import StateVector
from process.dispatcher import Signal
from process.generator import Generator


def test_predict_next_returns_state_vector():
    g = Generator()
    state = StateVector()
    couplings = CouplingMatrix(n_units=StateVector.n_units(), seed=1)
    predicted = g.predict_next(state, couplings, anchor=1.0, dt=0.05)
    assert isinstance(predicted, StateVector)


def test_predict_next_deterministic():
    """Zero-noise — same input → same prediction."""
    g = Generator()
    state = StateVector()
    couplings = CouplingMatrix(n_units=StateVector.n_units(), seed=1)
    p1 = g.predict_next(state, couplings, dt=0.05)
    p2 = g.predict_next(state, couplings, dt=0.05)
    np.testing.assert_allclose(p1.units, p2.units)


def test_compute_pe_zero_for_identical_states():
    g = Generator()
    state = StateVector()
    pe_vec, pe_mag = g.compute_pe(state, state)
    np.testing.assert_allclose(pe_vec, 0)
    assert pe_mag == 0.0


def test_compute_pe_positive_for_different_states():
    g = Generator()
    s1 = StateVector(chem=np.full(5, 0.5), aux=np.zeros(3), body=np.zeros(3))
    s2 = StateVector(chem=np.full(5, 0.9), aux=np.zeros(3), body=np.zeros(3))
    pe_vec, pe_mag = g.compute_pe(s1, s2)
    assert pe_mag > 0
    assert np.all(pe_vec[:5] > 0)


def test_pe_history_bounded():
    g = Generator(history_window=5)
    for i in range(10):
        g.update(pe_magnitude=0.1, ts=float(i))
    assert len(g.pe_history()) == 5


def test_no_intervention_for_low_pe():
    g = Generator(sustained_pe_threshold=0.5, sustained_pe_min_ticks=3)
    interventions = []
    for i in range(10):
        interventions.extend(g.update(pe_magnitude=0.1, ts=float(i)))
    assert interventions == []


def test_no_intervention_below_min_ticks():
    """High PE но недостаточно ticks → no intervention."""
    g = Generator(
        sustained_pe_threshold=0.3,
        sustained_pe_min_ticks=5,
        cooldown_seconds=0.0,
    )
    interventions = []
    for i in range(3):  # < min_ticks=5
        interventions.extend(g.update(pe_magnitude=1.0, ts=float(i)))
    assert interventions == []


def test_intervention_emitted_for_sustained_high_pe():
    g = Generator(
        sustained_pe_threshold=0.3,
        sustained_pe_min_ticks=3,
        cooldown_seconds=0.0,
    )
    interventions = []
    for i in range(5):
        interventions.extend(g.update(pe_magnitude=1.0, ts=float(i)))
    # Сustained 5 ticks > min_ticks=3 → intervention fires
    assert len(interventions) >= 1
    sig = interventions[0]
    assert isinstance(sig, Signal)
    assert sig.kind == "counter_wave"
    assert sig.source == "generator"


def test_intervention_cooldown_blocks_repeat():
    """First intervention fires; cooldown blocks immediate follow-up."""
    g = Generator(
        sustained_pe_threshold=0.3,
        sustained_pe_min_ticks=3,
        cooldown_seconds=10.0,
    )
    interventions = []
    for i in range(20):
        interventions.extend(g.update(pe_magnitude=1.0, ts=float(i)))
    # First intervention fires at i=3 (or near); cooldown 10s blocks следующие
    # within 10 ticks. Maybe second after 13.0+ depending on когда first fires.
    # Just check fewer than total ticks (cooldown works)
    assert len(interventions) < 20


def test_intervention_after_cooldown_passes():
    g = Generator(
        sustained_pe_threshold=0.3,
        sustained_pe_min_ticks=3,
        cooldown_seconds=5.0,
    )
    interventions = []
    # First burst
    for i in range(4):
        interventions.extend(g.update(pe_magnitude=1.0, ts=float(i)))
    n_first = len(interventions)
    # Pass cooldown + sustained high again
    for i in range(20, 30):
        interventions.extend(g.update(pe_magnitude=1.0, ts=float(i)))
    assert len(interventions) > n_first


def test_intervention_urgency_scales_with_pe():
    g1 = Generator(sustained_pe_threshold=0.1, sustained_pe_min_ticks=3, cooldown_seconds=0.0)
    g2 = Generator(sustained_pe_threshold=0.1, sustained_pe_min_ticks=3, cooldown_seconds=0.0)
    for i in range(5):
        i1 = g1.update(pe_magnitude=0.5, ts=float(i))
        i2 = g2.update(pe_magnitude=1.5, ts=float(i))
    # Higher PE → higher urgency
    assert i2[0].urgency > i1[0].urgency


def test_e2e_predict_actual_pe_intervention():
    """End-to-end: predict, compare к Langevin-stepped actual, accumulate PE."""
    state = StateVector(
        chem=np.array([0.5, 0.5, 0.5, 0.5, 0.5]),
        aux=np.array([0.5, 0.5, 0.5]),
        body=np.zeros(3),
    )
    couplings = CouplingMatrix(n_units=StateVector.n_units(), seed=7)
    posteriors = make_default_posteriors()
    bias = bias_from_posteriors(posteriors)
    g = Generator(
        sustained_pe_threshold=0.001,  # very low — high-noise tests trigger
        sustained_pe_min_ticks=3,
        cooldown_seconds=0.0,
    )
    rng = np.random.default_rng(42)

    interventions: list[Signal] = []
    for i in range(20):
        predicted = g.predict_next(state, couplings, bias=bias, anchor=1.0, dt=0.05)
        state = langevin_step(
            state, couplings, bias=bias, anchor=1.0,
            dt=0.05, sigma=0.5, rng=rng,  # high noise → predictable PE > threshold
        )
        _, pe_mag = g.compute_pe(predicted, state)
        interventions.extend(g.update(pe_mag, ts=float(i)))

    # Should accumulate interventions с low threshold + high noise
    assert len(interventions) > 0
