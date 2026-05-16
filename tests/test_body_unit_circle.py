"""Body phases on unit-circle — Langevin freezes body indices, only
Kuramoto (evolve_body_phases) updates them.

Regression tests for «угол срезан»: anchor term -α·u в Langevin would
pull cos/sin к 0 if body slots subjected to amplitude SDE, destroying
phase signal. Fix: zero gradient + noise on indices [n_chem+n_aux:].
"""

import math

import numpy as np

from core.couplings import CouplingMatrix
from core.langevin import langevin_step
from core.phase_dynamics import (
    DEFAULT_INTRINSIC_SCALE,
    PhaseDynamics,
    evolve_body_phases,
)
from core.state_vector import AUX_AXES, CHEM_AXES, StateVector


_N_AMP = len(CHEM_AXES) + len(AUX_AXES)


# ── Body phases preserved by Langevin ───────────────────────────────────


def test_body_radians_unchanged_by_langevin():
    """Single Langevin step leaves state.body (radians) bitwise-equal."""
    rng = np.random.default_rng(0)
    body = np.array([0.5, 1.5, 2.5])
    state = StateVector(
        chem=rng.uniform(0, 1, 5),
        aux=rng.uniform(-1, 1, 3),
        body=body.copy(),
    )
    couplings = CouplingMatrix(n_units=StateVector.n_units(), seed=7)
    new_state = langevin_step(state, couplings, dt=0.01, sigma=0.0, rng=rng)
    np.testing.assert_allclose(new_state.body, body, atol=1e-12)


def test_body_unit_circle_invariant_under_langevin():
    """cos²+sin² = 1 для каждого body phase, после 500 Langevin steps."""
    rng = np.random.default_rng(1)
    state = StateVector(
        chem=rng.uniform(0, 1, 5),
        aux=rng.uniform(-1, 1, 3),
        body=rng.uniform(0, 2 * np.pi, 3),
    )
    couplings = CouplingMatrix(n_units=StateVector.n_units(), seed=2)
    for _ in range(500):
        state = langevin_step(state, couplings, dt=0.01, sigma=0.05, rng=rng)
    # body cos/sin live на unit circle
    body_cos = state.units[_N_AMP : _N_AMP + 3]
    body_sin = state.units[_N_AMP + 3 :]
    radii = np.sqrt(body_cos ** 2 + body_sin ** 2)
    np.testing.assert_allclose(radii, np.ones(3), atol=1e-9)


def test_body_unchanged_when_anchor_strong():
    """С большим anchor (α=10) body cos/sin would decay к 0 если не frozen.
    Verify body preserves regardless of anchor magnitude.
    """
    rng = np.random.default_rng(2)
    body = np.array([math.pi / 3, math.pi, 5 * math.pi / 4])
    state = StateVector(
        chem=np.full(5, 0.5),
        aux=np.zeros(3),
        body=body.copy(),
    )
    couplings = CouplingMatrix(n_units=StateVector.n_units(), seed=3)
    for _ in range(200):
        state = langevin_step(state, couplings, anchor=10.0,
                              dt=0.01, sigma=0.0, rng=rng)
    # Body radians preserved despite strong anchor pull
    np.testing.assert_allclose(state.body, body, atol=1e-9)


# ── Kuramoto still evolves body ─────────────────────────────────────────


def test_kuramoto_still_advances_body_phases():
    """evolve_body_phases должен evolve body даже после Langevin freeze."""
    state = StateVector(
        chem=np.full(5, 0.5),
        aux=np.zeros(3),
        body=np.array([0.0, 1.0, 2.0]),
    )
    pd = PhaseDynamics(n_phases=3, seed=1)
    new_state = evolve_body_phases(state, pd, dt=0.1)
    # Body changes (нонzero intrinsic + coupling drive)
    assert not np.allclose(new_state.body, state.body)
    # Chem/aux preserved
    np.testing.assert_array_equal(new_state.chem, state.chem)
    np.testing.assert_array_equal(new_state.aux, state.aux)


# ── Intrinsic velocity convention ───────────────────────────────────────


def test_intrinsic_velocity_default_matches_v1_convention():
    """V1 convention: ω ~ N(0, 1)/√(2π). DEFAULT_INTRINSIC_SCALE = 1/√(2π)."""
    assert abs(DEFAULT_INTRINSIC_SCALE - 1.0 / math.sqrt(2 * math.pi)) < 1e-15


def test_intrinsic_velocity_default_yields_v1_rms():
    """Default PhaseDynamics() — ω имеет RMS примерно 1/√(2π)."""
    # Sample large N для statistical estimate
    pd = PhaseDynamics(n_phases=500, seed=42)
    rms = float(np.sqrt(np.mean(pd.omega ** 2)))
    expected = 1.0 / math.sqrt(2 * math.pi)
    # Within 10% of expected (sample variance)
    assert abs(rms - expected) / expected < 0.1, (
        f"rms={rms:.4f}, expected≈{expected:.4f}"
    )


def test_intrinsic_velocity_override_works():
    """User может override intrinsic_scale (e.g. for slow oscillators)."""
    pd = PhaseDynamics(n_phases=10, seed=1, intrinsic_scale=0.0)
    np.testing.assert_array_equal(pd.omega, np.zeros(10))


# ── Cross-substrate coupling (chem ↔ body) preserved ────────────────────


def test_body_still_drives_chem_through_hopfield():
    """Even though body frozen в Langevin, body cos/sin contribute к chem
    gradient via -w·u. Critical: chem ≠ same trajectory if body changes.
    """
    rng = np.random.default_rng(3)
    couplings = CouplingMatrix(n_units=StateVector.n_units(), seed=5)
    # Force a strong chem-body coupling to make the effect observable
    couplings.w[0, 8] = 0.5  # gain ↔ body_cos[0]
    couplings.w[8, 0] = 0.5

    state_a = StateVector(
        chem=np.full(5, 0.5), aux=np.zeros(3),
        body=np.array([0.0, 0.0, 0.0]),  # cos=[1,1,1], sin=[0,0,0]
    )
    state_b = StateVector(
        chem=np.full(5, 0.5), aux=np.zeros(3),
        body=np.array([np.pi, np.pi, np.pi]),  # cos=[-1,-1,-1], sin=[0,0,0]
    )
    # One Langevin step (no noise) — chem should differ because of different
    # body cos contribution to -w·u
    a_next = langevin_step(state_a, couplings, dt=0.05, sigma=0.0,
                           rng=np.random.default_rng(0))
    b_next = langevin_step(state_b, couplings, dt=0.05, sigma=0.0,
                           rng=np.random.default_rng(0))
    assert not np.allclose(a_next.chem, b_next.chem), (
        "chem trajectory должна зависеть от body via Hopfield coupling"
    )
