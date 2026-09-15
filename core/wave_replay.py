"""Wave replay — hippocampal pattern reactivation at night (sharp-wave-ripple analogue).

Random body snapshots from phase_memory are forced onto state.body and run forward without input;
Hebbian plasticity on the phase coupling K strengthens recurring patterns. Called by `process/rem_cycle`.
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
    plasticity: float = 1.0,
    phase_dim: int | None = None,
) -> dict:
    """Replay random body snapshots, strengthening K by Hebbian plasticity.

    `phase_dim` — length of the observer's own signature (body ⊕ timewaves): only snapshots of that shape
    are the body's past; others (word codes, audio traces) are never forced onto the body.
    `plasticity` ∈ [0, 1] (ACh against its rest) scales the Hebbian lr — the same learning gate as by day.

    Returns {"replays": int, "snapshot_ts": list[float], "ticks_per": int, "effective_lr": float}.
    """
    if rng is None:
        rng = np.random.default_rng()
    if n_replays <= 0 or replay_ticks <= 0:
        return {
            "replays": 0, "snapshot_ts": [], "ticks_per": replay_ticks,
            "effective_lr": 0.0,
        }
    effective_lr = float(hebbian_lr) * float(max(0.0, min(1.0, plasticity)))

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
            # no noise: replay is deterministic re-experience, not exploration
            state.body = phase_dynamics.step(state.body, dt=0.05, sigma=0.0, rng=rng)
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
