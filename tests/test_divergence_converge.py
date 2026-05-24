"""Divergence-stuck → force convergence. The symmetric counterpart to the
epilepsy noise: when coherence stays LOW (the cone won't collapse), converge_K
tightens Kuramoto coupling so phases pull together."""

import numpy as np

from core.phase_dynamics import (
    _DIVERGENCE_APPROACH_WINDOW,
    _DIVERGENCE_WINDOW,
    PhaseDynamics,
    converge_reason,
    is_divergence_approaching,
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


# ── Anticipatory divergence — fire converge BEFORE the full window confirms ──


def test_approaching_fires_before_stuck():
    # A steep decline from above the floor toward it: anticipatory True while the
    # reactive detector hasn't confirmed yet — the whole point («не давать скатиться»).
    declining = [0.55, 0.52, 0.49, 0.46, 0.43, 0.40, 0.37, 0.34, 0.31, 0.28]
    assert is_divergence_approaching(declining) is True
    assert is_divergence_stuck(declining) is False


def test_approaching_false_when_stable_high():
    assert is_divergence_approaching([0.6] * _DIVERGENCE_APPROACH_WINDOW) is False


def test_approaching_false_when_rising():
    rising = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65]
    assert is_divergence_approaching(rising) is False


def test_approaching_false_when_already_below_floor():
    # Already below → the reactive path owns it, anticipatory steps aside.
    below = [0.20, 0.19, 0.18, 0.17, 0.16, 0.15, 0.15, 0.14, 0.13, 0.12]
    assert is_divergence_approaching(below) is False


def test_approaching_robust_to_shallow_dip_from_high():
    # A shallow decline from high coherence won't reach the floor within horizon.
    shallow = [0.80, 0.79, 0.79, 0.78, 0.78, 0.77, 0.77, 0.76, 0.76, 0.75]
    assert is_divergence_approaching(shallow) is False


def test_approaching_sensitivity_scales_near_floor():
    # Near the floor, even a mild decline projects across — more sensitive there.
    near = [0.32, 0.31, 0.31, 0.30, 0.30, 0.29, 0.29, 0.28, 0.28, 0.27]
    assert is_divergence_approaching(near) is True


def test_approaching_insufficient_samples():
    assert is_divergence_approaching([0.5, 0.4, 0.3]) is False
    assert is_divergence_approaching([]) is False


# ── converge_reason — the wired decision (cooldown + stuck/approaching) ──────

_STUCK = [0.1] * _DIVERGENCE_WINDOW
_APPROACHING = [0.55, 0.52, 0.49, 0.46, 0.43, 0.40, 0.37, 0.34, 0.31, 0.28]
_CALM = [0.8] * _DIVERGENCE_WINDOW


def test_converge_reason_cooldown_blocks():
    # Within cooldown → no fire, even when stuck.
    assert converge_reason(_STUCK, ts=100.0, last_converge_ts=50.0, cooldown=120.0) is None


def test_converge_reason_stuck_after_cooldown():
    assert converge_reason(_STUCK, ts=200.0, last_converge_ts=50.0, cooldown=120.0) == "stuck"


def test_converge_reason_approaching_after_cooldown():
    # Anticipatory fires before the reactive detector would confirm.
    assert converge_reason(_APPROACHING, ts=200.0, last_converge_ts=50.0, cooldown=120.0) == "approaching"


def test_converge_reason_calm_is_none():
    assert converge_reason(_CALM, ts=200.0, last_converge_ts=50.0, cooldown=120.0) is None


def test_converge_reason_fragility_when_calm_but_fragile():
    # Coherence calm (no stuck/approaching), but the EWS says brittle → the
    # substrate's own self-recovery fires earlier on fragility.
    assert converge_reason(
        _CALM, ts=200.0, last_converge_ts=50.0, cooldown=120.0, fragile=True) == "fragility"


def test_converge_reason_fragility_respects_cooldown():
    assert converge_reason(
        _CALM, ts=100.0, last_converge_ts=50.0, cooldown=120.0, fragile=True) is None


def test_converge_reason_stuck_precedes_fragility():
    # Direct coherence signals win over the broader EWS.
    assert converge_reason(
        _STUCK, ts=200.0, last_converge_ts=50.0, cooldown=120.0, fragile=True) == "stuck"
