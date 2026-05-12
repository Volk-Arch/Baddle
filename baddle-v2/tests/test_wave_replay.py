"""V1 wave replay tests — bridge.consolidate port."""

from __future__ import annotations

import numpy as np

from core.couplings import CouplingMatrix
from core.phase_dynamics import PhaseDynamics
from core.phase_memory import PhaseMemory
from core.state_vector import StateVector
from core.wave_replay import replay


def _populated_memory(n: int = 5, n_phases: int = 3) -> PhaseMemory:
    mem = PhaseMemory(max_size=100)
    rng = np.random.default_rng(42)
    for i in range(n):
        mem.add(
            phases=rng.uniform(0, 2 * np.pi, n_phases),
            ts=float(i * 10.0),
            context={"label": f"snap_{i}"},
        )
    return mem


# ── Basic replay behavior ─────────────────────────────────────────────────


def test_replay_empty_memory_returns_zero():
    state = StateVector()
    pd = PhaseDynamics(seed=42)
    mem = PhaseMemory()
    result = replay(state, pd, mem)
    assert result["replays"] == 0
    assert result["snapshot_ts"] == []


def test_replay_zero_replays_returns_zero():
    state = StateVector()
    pd = PhaseDynamics(seed=42)
    mem = _populated_memory()
    result = replay(state, pd, mem, n_replays=0)
    assert result["replays"] == 0


def test_replay_zero_ticks_returns_zero():
    state = StateVector()
    pd = PhaseDynamics(seed=42)
    mem = _populated_memory()
    result = replay(state, pd, mem, replay_ticks=0)
    assert result["replays"] == 0


def test_replay_executes_n_snapshots():
    state = StateVector()
    pd = PhaseDynamics(seed=42)
    mem = _populated_memory(n=5)
    result = replay(state, pd, mem, n_replays=3, replay_ticks=5)
    assert result["replays"] == 3
    assert len(result["snapshot_ts"]) == 3


def test_replay_clamps_to_memory_size():
    """Requesting more than memory has — returns memory.len."""
    state = StateVector()
    pd = PhaseDynamics(seed=42)
    mem = _populated_memory(n=3)
    result = replay(state, pd, mem, n_replays=10)
    assert result["replays"] == 3


# ── Effect on substrate ───────────────────────────────────────────────────


def test_replay_modifies_phase_K_via_hebbian():
    """Hebbian learning during replay → K matrix changes."""
    state = StateVector()
    pd = PhaseDynamics(seed=42)
    K_before = pd.K.copy()
    mem = _populated_memory(n=5)
    replay(state, pd, mem, n_replays=3, replay_ticks=10, hebbian_lr=0.05)
    assert not np.allclose(K_before, pd.K)


def test_replay_modifies_couplings_when_provided():
    """If couplings passed → w matrix changes via Hebbian."""
    state = StateVector()
    pd = PhaseDynamics(seed=42)
    couplings = CouplingMatrix.biology_init()
    w_before = couplings.w.copy()
    mem = _populated_memory(n=5)
    replay(state, pd, mem, n_replays=2, replay_ticks=5,
            hebbian_lr=0.01, couplings=couplings)
    assert not np.allclose(w_before, couplings.w)


def test_replay_skips_couplings_when_none():
    """Без couplings — Hebbian only on K, w untouched."""
    state = StateVector()
    pd = PhaseDynamics(seed=42)
    couplings = CouplingMatrix.biology_init()
    w_before = couplings.w.copy()
    mem = _populated_memory(n=5)
    replay(state, pd, mem, n_replays=2, replay_ticks=5)
    # couplings не передан — w unchanged
    assert np.allclose(w_before, couplings.w)


def test_replay_forces_body_phases_to_snapshot():
    """state.body before replay → reset к snap phases (first replay)."""
    state = StateVector()
    state.body = np.array([0.0, 0.0, 0.0])  # zeros
    pd = PhaseDynamics(seed=42)
    mem = PhaseMemory()
    known = np.array([1.0, 2.0, 3.0])
    mem.add(phases=known, ts=0.0)
    # Single replay, single tick — body should be close to (known after 1 step)
    replay(state, pd, mem, n_replays=1, replay_ticks=1, hebbian_lr=0.0)
    # After 1 phase_dynamics.step body shifts от known + drive
    # Not exactly known, but не zeros anymore
    assert not np.allclose(state.body, 0.0)


def test_replay_preserves_K_clipping():
    """Hebbian update + clip к [-1, 1] keeps K bounded."""
    state = StateVector()
    pd = PhaseDynamics(seed=42)
    mem = _populated_memory(n=10)
    replay(state, pd, mem, n_replays=5, replay_ticks=20, hebbian_lr=0.5)
    assert np.all(pd.K >= -1.0)
    assert np.all(pd.K <= 1.0)
    assert np.allclose(np.diag(pd.K), 0.0)


def test_replay_deterministic_with_rng():
    """Same rng seed → same replay picks."""
    pd1 = PhaseDynamics(seed=42)
    pd2 = PhaseDynamics(seed=42)
    state1 = StateVector()
    state2 = StateVector()
    mem1 = _populated_memory(n=5)
    mem2 = _populated_memory(n=5)
    rng1 = np.random.default_rng(7)
    rng2 = np.random.default_rng(7)
    r1 = replay(state1, pd1, mem1, n_replays=3, replay_ticks=3, rng=rng1)
    r2 = replay(state2, pd2, mem2, n_replays=3, replay_ticks=3, rng=rng2)
    assert r1["snapshot_ts"] == r2["snapshot_ts"]


def test_replay_skips_short_phase_snapshots():
    """Snapshot.phases shorter than state.body → skipped, no crash."""
    state = StateVector()  # body = 3 phases
    pd = PhaseDynamics(seed=42)
    mem = PhaseMemory()
    mem.add(phases=np.array([1.0]), ts=0.0)  # only 1 phase — too short
    result = replay(state, pd, mem, n_replays=1, replay_ticks=3)
    # snapshot skipped (n_body=3 > 1) → no ts recorded
    assert result["snapshot_ts"] == []
