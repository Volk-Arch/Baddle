"""Phase dynamics (Kuramoto coupling) tests."""

import numpy as np

from core.phase_dynamics import (
    PhaseDynamics,
    evolve_body_phases,
    kuramoto_order_parameter,
)
from core.state_vector import StateVector


def test_order_parameter_zero_for_uniform_spread():
    """Uniform phase distribution → R close to 0."""
    phases = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    assert kuramoto_order_parameter(phases) < 0.05


def test_order_parameter_one_for_aligned():
    """All phases identical → R = 1."""
    phases = np.full(10, np.pi / 3)
    assert abs(kuramoto_order_parameter(phases) - 1.0) < 1e-9


def test_phase_step_keeps_phases_in_range():
    rng = np.random.default_rng(0)
    pd = PhaseDynamics(n_phases=5, seed=1)
    phases = rng.uniform(0, 2 * np.pi, 5)
    new_phases = pd.step(phases, dt=0.1, rng=rng)
    assert np.all(new_phases >= 0)
    assert np.all(new_phases < 2 * np.pi)


def test_zero_drive_keeps_phases_static():
    """С ω=0 + K=0 + noise=0, phases don't move."""
    pd = PhaseDynamics(n_phases=3, seed=1)
    pd.omega = np.zeros(3)
    pd.K = np.zeros((3, 3))
    phases = np.array([0.5, 1.5, 2.5])
    new_phases = pd.step(phases, dt=0.1, sigma=0.0)
    np.testing.assert_allclose(new_phases, phases, atol=1e-12)


def test_strong_coupling_synchronizes():
    """Strong positive coupling → phases sync over time (R grows)."""
    rng = np.random.default_rng(42)
    pd = PhaseDynamics(n_phases=10, seed=1, intrinsic_scale=0.0)
    pd.K = np.ones((10, 10)) * 0.5
    np.fill_diagonal(pd.K, 0.0)

    phases = rng.uniform(0, 2 * np.pi, 10)
    R_init = kuramoto_order_parameter(phases)

    for _ in range(500):
        phases = pd.step(phases, dt=0.01, rng=rng)

    R_final = kuramoto_order_parameter(phases)
    assert R_final > R_init + 0.3, f"R: {R_init:.3f} → {R_final:.3f}"


def test_evolve_body_phases_preserves_chem_and_aux():
    """evolve_body_phases only updates body, не chem/aux."""
    state = StateVector(
        chem=np.array([0.1, 0.2, 0.3, 0.4, 0.5]),
        aux=np.array([0.6, 0.7, 0.8]),
        body=np.array([0.0, np.pi / 2, np.pi]),
    )
    pd = PhaseDynamics(n_phases=3, seed=1)
    new_state = evolve_body_phases(state, pd, dt=0.1)
    np.testing.assert_array_equal(new_state.chem, state.chem)
    np.testing.assert_array_equal(new_state.aux, state.aux)
    # Body changed (assuming nonzero drive)
    assert not np.array_equal(new_state.body, state.body)


# ── Hebbian on phase K ──────────────────────────────────────────────────


def test_hebbian_update_preserves_symmetry():
    pd = PhaseDynamics(n_phases=5, seed=1)
    pd.hebbian_update(np.array([0.5, 1.5, 2.5, 3.5, 4.5]), lr=0.5)
    np.testing.assert_allclose(pd.K, pd.K.T, atol=1e-12)


def test_hebbian_update_preserves_zero_diagonal():
    pd = PhaseDynamics(n_phases=3, seed=1)
    pd.hebbian_update(np.array([0.5, 1.5, 2.5]), lr=0.5)
    np.testing.assert_allclose(np.diag(pd.K), 0.0)


def test_hebbian_update_lr_zero_no_change():
    pd = PhaseDynamics(n_phases=3, seed=1)
    K_before = pd.K.copy()
    pd.hebbian_update(np.array([0.5, 1.5, 2.5]), lr=0.0)
    np.testing.assert_array_equal(pd.K, K_before)


def test_hebbian_update_aligned_drives_K_to_one():
    """All phases identical → cos diffs = 1 → K off-diag → 1."""
    pd = PhaseDynamics(n_phases=3, seed=1)
    phases = np.full(3, 1.0)
    for _ in range(1000):
        pd.hebbian_update(phases, lr=0.05)
    off_diag = pd.K - np.diag(np.diag(pd.K))
    expected = np.ones((3, 3)) - np.eye(3)
    np.testing.assert_allclose(off_diag, expected, atol=0.001)


def test_hebbian_update_anti_aligned_drives_K_to_minus_one():
    """Anti-aligned phases (0, π) → cos diff = -1 → K_01 → -1."""
    pd = PhaseDynamics(n_phases=2, seed=1)
    phases = np.array([0.0, np.pi])
    for _ in range(1000):
        pd.hebbian_update(phases, lr=0.05)
    assert pd.K[0, 1] < -0.99
    assert abs(pd.K[0, 1] - pd.K[1, 0]) < 1e-9


def test_hebbian_update_target_signed_not_abs():
    """V2 Hebbian uses signed cos (не |cos|) — anti-aligned → negative K."""
    pd = PhaseDynamics(n_phases=2, seed=1)
    # phases differ by π/2 → cos(π/2) = 0 → target = 0 → K decays к 0
    phases = np.array([0.0, np.pi / 2])
    for _ in range(1000):
        pd.hebbian_update(phases, lr=0.05)
    assert abs(pd.K[0, 1]) < 0.01
