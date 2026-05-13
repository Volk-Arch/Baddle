"""Asymmetric coupling — Hebbian lr scaled by pattern_health_score.

Per wave-paradigm.md § «Asymmetric coupling — meta-mechanism»:
healthy patterns → strong Hebbian; pathological → weak coupling.
"""

from __future__ import annotations

import numpy as np

from core.anti_attractor import StuckPatternDetector
from core.phase_dynamics import PhaseDynamics
from core.phase_memory import PhaseMemory
from core.soul import Substrate
from core.state_vector import StateVector
from core.wave_replay import replay


def _make_state_off_baseline() -> StateVector:
    return StateVector(
        chem=np.array([0.8, 0.3, 0.7, 0.4, 0.6]),
        aux=np.array([0.2, 0.8, 0.5]),
        body=np.zeros(3),
    )


# ── wave_replay health_score kwarg ─────────────────────────────────────────


def test_replay_default_health_full_lr():
    """Without health_score arg, replay uses full hebbian_lr (back-compat)."""
    state = _make_state_off_baseline()
    pd = PhaseDynamics(seed=0)
    mem = PhaseMemory(max_size=5)
    mem.add(np.array([0.1, 0.5, 1.0]), ts=1.0)
    result = replay(
        state, pd, mem,
        n_replays=1, replay_ticks=3, hebbian_lr=0.01,
    )
    assert result["effective_lr"] == 0.01


def test_replay_health_score_scales_lr():
    """health_score=0.3 → effective_lr = 0.3 × hebbian_lr."""
    state = _make_state_off_baseline()
    pd = PhaseDynamics(seed=0)
    mem = PhaseMemory(max_size=5)
    mem.add(np.array([0.1, 0.5, 1.0]), ts=1.0)
    result = replay(
        state, pd, mem,
        n_replays=1, replay_ticks=3, hebbian_lr=0.01,
        health_score=0.3,
    )
    assert abs(result["effective_lr"] - 0.003) < 1e-9


def test_replay_health_score_zero_disables_learning():
    """health_score=0 → effective_lr=0; couplings + K unchanged."""
    state = _make_state_off_baseline()
    pd = PhaseDynamics(seed=0)
    mem = PhaseMemory(max_size=5)
    mem.add(np.array([0.1, 0.5, 1.0]), ts=1.0)
    initial_K = pd.K.copy()
    from core.couplings import CouplingMatrix
    coup = CouplingMatrix(n_units=state.units.shape[0])
    initial_w = coup.w.copy()
    replay(
        state, pd, mem,
        n_replays=1, replay_ticks=5, hebbian_lr=0.5,
        couplings=coup,
        health_score=0.0,
    )
    assert np.allclose(pd.K, initial_K), "K should not change при health=0"
    assert np.allclose(coup.w, initial_w), "couplings should not change при health=0"


def test_replay_health_score_clamped_to_unit_range():
    """health_score above 1.0 clamped к 1.0; below 0 clamped к 0."""
    state = _make_state_off_baseline()
    pd = PhaseDynamics(seed=0)
    mem = PhaseMemory(max_size=5)
    mem.add(np.array([0.1, 0.5, 1.0]), ts=1.0)
    r = replay(state, pd, mem, n_replays=1, replay_ticks=2,
               hebbian_lr=0.01, health_score=5.0)
    assert r["effective_lr"] == 0.01  # clamped к 1.0 × 0.01

    r2 = replay(state, pd, mem, n_replays=1, replay_ticks=2,
                hebbian_lr=0.01, health_score=-1.0)
    assert r2["effective_lr"] == 0.0  # clamped к 0


# ── Runtime _current_pattern_health helper ─────────────────────────────────


def test_runtime_pattern_health_default_neutral():
    """Pre-warmup StuckPatternDetector — score 1.0 (neutral, не handicap)."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    assert rt._current_pattern_health() == 1.0


def test_runtime_pattern_health_in_state_snapshot():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    snap = rt.state_snapshot()
    assert "pattern_health" in snap
    assert 0.0 <= snap["pattern_health"] <= 1.0


def test_runtime_pattern_health_drops_on_pathological_substrate():
    """Saturated posteriors → low pattern_health_score → tonic Hebbian dampened."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    # Force pathological state — substrate stuck с saturated posteriors
    detector = StuckPatternDetector(
        sustained_min_ticks=5, history_window=10,
    )
    rt.stuck_detector = detector
    state = _make_state_off_baseline()
    # Push posteriors near saturation
    for p in rt.substrate.posteriors.values():
        p.mean = 0.95
        p.variance = 0.001
    # Accumulate stuck history
    for tick in range(8):
        detector.observe(state, rt.substrate.posteriors, n_events_this_tick=0, ts=tick * 0.2)
    health = rt._current_pattern_health()
    assert health < 0.5, f"unhealthy substrate should produce low score; got {health}"


# ── Runtime tick — Hebbian lr scaled by health ─────────────────────────────


def test_runtime_tick_hebbian_dampened_by_low_health():
    """Comparing low-health vs high-health: low-health → smaller delta in couplings."""
    from api.runtime import Runtime

    # Two parallel runtimes, identical initial state, different health
    def _setup_and_run(health_score: float) -> np.ndarray:
        rt = Runtime(auto_load=False)
        # Off-baseline state так что Hebbian имеет non-zero direction
        rt.loop.state = _make_state_off_baseline()
        initial_w = rt.substrate.couplings.w.copy()

        # Stub pattern_health to return desired score deterministically
        rt._current_pattern_health = lambda: health_score

        # Tonic ticks accumulate Hebbian
        for _ in range(20):
            # Repeat off-baseline state to avoid drift к 0.5
            rt.loop.state = _make_state_off_baseline()
            rt.tick(1)
        return rt.substrate.couplings.w - initial_w

    delta_healthy = _setup_and_run(1.0)
    delta_sick = _setup_and_run(0.1)

    # Healthy substrate Hebbian magnitude > sick
    mag_healthy = float(np.linalg.norm(delta_healthy))
    mag_sick = float(np.linalg.norm(delta_sick))
    assert mag_healthy > mag_sick, (
        f"healthy Hebbian should dominate sick; "
        f"healthy={mag_healthy:.4e}, sick={mag_sick:.4e}"
    )
