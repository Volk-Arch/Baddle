"""Settling dynamics — state should drift toward lower-energy configs."""

import numpy as np

from core.couplings import CouplingMatrix
from core.energy import energy
from core.langevin import langevin_step
from core.state_vector import StateVector


def test_state_vector_roundtrip():
    """from_units(state.units) preserves chem, aux, body phases."""
    rng = np.random.default_rng(0)
    chem = rng.uniform(0, 1, 5)
    aux = rng.uniform(-1, 1, 3)
    body = rng.uniform(0, 2 * np.pi, 3)
    s = StateVector(chem=chem, aux=aux, body=body)
    s2 = StateVector.from_units(s.units)
    np.testing.assert_allclose(s2.chem, chem, atol=1e-10)
    np.testing.assert_allclose(s2.aux, aux, atol=1e-10)
    np.testing.assert_allclose(np.cos(s2.body), np.cos(body), atol=1e-10)
    np.testing.assert_allclose(np.sin(s2.body), np.sin(body), atol=1e-10)


def test_n_units_consistent():
    """state.units shape matches n_units()."""
    s = StateVector()
    assert s.units.shape == (StateVector.n_units(),)


def test_couplings_symmetric_zero_diagonal():
    """Init w_ij = w_ji, w_ii = 0."""
    c = CouplingMatrix(n_units=14, seed=1)
    np.testing.assert_allclose(c.w, c.w.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(c.w), 0.0, atol=1e-12)


def test_hebbian_update_preserves_invariants():
    """ΔW preserves symmetry and zero diagonal."""
    c = CouplingMatrix(n_units=14, seed=1)
    units = np.random.default_rng(0).standard_normal(14)
    c.hebbian_update(units, lr=0.1)
    np.testing.assert_allclose(c.w, c.w.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(c.w), 0.0, atol=1e-12)


def test_settling_reduces_energy():
    """Random init → 500 Langevin steps → energy decreased."""
    rng = np.random.default_rng(42)
    couplings = CouplingMatrix(n_units=StateVector.n_units(), seed=7)
    state = StateVector(
        chem=rng.uniform(0, 1, 5),
        aux=rng.uniform(-1, 1, 3),
        body=rng.uniform(0, 2 * np.pi, 3),
    )
    e_init = energy(state, couplings)

    for _ in range(500):
        state = langevin_step(state, couplings, dt=0.01, sigma=0.05, rng=rng)

    e_final = energy(state, couplings)
    assert e_final < e_init, f"energy did not decrease: init={e_init:.4f} final={e_final:.4f}"
