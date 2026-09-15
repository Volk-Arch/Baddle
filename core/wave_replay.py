"""Wave replay — hippocampal pattern reactivation at night.

Sample random phase_memory snapshots, force state.body to recorded phases,
run the body ring forward N ticks без external input; Hebbian plasticity on
the phase coupling K strengthens recurring patterns (sharp-wave-ripple analogue).

Triggered by the REM cycle (`process/rem_cycle`). Replay is body-only.
"""

from __future__ import annotations

import logging

import numpy as np

from .phase_dynamics import PhaseDynamics
from .phase_memory import PhaseMemory
from .state_vector import StateVector

log = logging.getLogger(__name__)


DEFAULT_N_REPLAYS = 5
DEFAULT_REPLAY_TICKS = 20
DEFAULT_REPLAY_LR = 0.01



def replay(
    state: StateVector,
    phase_dynamics: PhaseDynamics,
    phase_memory: PhaseMemory,
    n_replays: int = DEFAULT_N_REPLAYS,
    replay_ticks: int = DEFAULT_REPLAY_TICKS,
    hebbian_lr: float = DEFAULT_REPLAY_LR,
    rng: np.random.Generator | None = None,
    health_score: float = 1.0,
    phase_dim: int | None = None,
) -> dict:
    """Replay random phase_memory snapshots — Hebbian strengthening.

    `phase_dim` — the length of the observer's own signature (body ⊕ timewaves): only THOSE snapshots
    are the body's past and get replayed. ⊗ 09-16: without it the pick ran over the whole store, and a
    sentence's 256 word-code phases or an audio trace were forced onto breath · heart as «the body then».

    Per replay:
      1. Random snapshot sampled от phase_memory (of the body's own signature shape)
      2. state.body forced к snapshot.phases[:n_body]
      3. replay_ticks of phase_dynamics.step (no external drive, sigma=0
         — deterministic re-experience)
      4. Hebbian update K on body phases each tick

    Asymmetric coupling: `health_score` ∈ [0, 1] scales effective Hebbian
    lr — REM during pathological substrate state replays patterns with
    weaker reinforcement (won't deeply consolidate pathological associations).

    Returns {"replays": int, "snapshot_ts": list[float], "ticks_per": int,
    "effective_lr": float}.
    """
    if rng is None:
        rng = np.random.default_rng()
    if n_replays <= 0 or replay_ticks <= 0:
        return {
            "replays": 0, "snapshot_ts": [], "ticks_per": replay_ticks,
            "effective_lr": 0.0,
        }
    effective_lr = float(hebbian_lr) * float(max(0.0, min(1.0, health_score)))

    snaps = [s for s in phase_memory._snapshots if phase_dim is None or s.phases.shape[0] == int(phase_dim)]
    if not snaps:
        return {
            "replays": 0, "snapshot_ts": [], "ticks_per": replay_ticks,
            "effective_lr": effective_lr,
        }


    n_body = state.body.shape[0]
    n_total = len(snaps)
    picks = rng.choice(
        n_total, size=min(n_replays, n_total), replace=False,
    )

    replayed_ts: list[float] = []

    for idx in picks:
        snap = snaps[int(idx)]
        if snap.phases.size < n_body:
            continue
        # Re-experience: force body phases to recorded values
        state.body = (snap.phases[:n_body] % (2 * np.pi)).astype(float).copy()

        for _ in range(replay_ticks):
            # Advance phase substrate (no noise — biological replay is
            # deterministic re-experience, не stochastic exploration)
            state.body = phase_dynamics.step(state.body, dt=0.05, sigma=0.0, rng=rng)
            # Hebbian on phase K — strengthens coupling pattern.
            # Asymmetric coupling: effective_lr = hebbian_lr × health_score.
            phase_dynamics.hebbian_update(state.body, lr=effective_lr)
            np.clip(phase_dynamics.K, -1.0, 1.0, out=phase_dynamics.K)
            np.fill_diagonal(phase_dynamics.K, 0.0)
        replayed_ts.append(float(snap.ts))

    if replayed_ts:
        log.info(
            "[wave_replay] replayed %d snapshots × %d ticks", len(replayed_ts), replay_ticks,
        )

    return {
        "replays": len(replayed_ts),
        "snapshot_ts": replayed_ts,
        "ticks_per": replay_ticks,
        "effective_lr": effective_lr,
    }
