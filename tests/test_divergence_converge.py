"""Divergence-stuck → force convergence. The symmetric counterpart to the
epilepsy noise: when coherence stays LOW (the cone won't collapse), converge_K
tightens Kuramoto coupling so phases pull together."""

import numpy as np

from core.phase_dynamics import (
    _DIVERGENCE_WINDOW,
    PhaseDynamics,
    is_divergence_stuck,
    kuramoto_order_parameter,
)


def _off(K):
    return K[~np.eye(K.shape[0], dtype=bool)]


def test_converge_K_raises_net_coupling():
    pd = PhaseDynamics(n_phases=5, seed=1)
    before = _off(pd.K).mean()
    pd.converge_K(0.1)
    assert _off(pd.K).mean() > before          # net coupling raised
    assert np.all(np.diag(pd.K) == 0.0)        # diagonal preserved
    assert pd.K.max() <= 1.0 and pd.K.min() >= -1.0   # clamped


def test_converge_K_drives_synchronization():
    rng = np.random.default_rng(0)
    phases = rng.uniform(0, 2 * np.pi, 6)
    pd = PhaseDynamics(n_phases=6, seed=3)
    pd.converge_K(0.9)                          # strong tighten → ~all-positive K
    p = phases.copy()
    for _ in range(400):
        p = pd.step(p, dt=0.05)                 # sigma=0 → deterministic
    assert kuramoto_order_parameter(p) > 0.5    # phases pulled together


def test_divergence_stuck_sustained_low():
    assert is_divergence_stuck([0.1] * _DIVERGENCE_WINDOW) is True


def test_not_stuck_when_coherent():
    assert is_divergence_stuck([0.8] * _DIVERGENCE_WINDOW) is False


def test_not_stuck_insufficient_samples():
    assert is_divergence_stuck([0.1, 0.1]) is False
    assert is_divergence_stuck([]) is False
