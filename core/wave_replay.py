"""Wave replay — hippocampal pattern reactivation at night.

Sample random phase_memory snapshots, force state.body to recorded phases,
run the body ring forward N ticks без external input; Hebbian plasticity on
the phase coupling K strengthens recurring patterns (sharp-wave-ripple analogue).
`replay_phonemic` does the same for heard sounds through the cortical phonemic slot.

Triggered by the REM cycle (`process/rem_cycle`). Replay is body-only: the cortex
advances as a side effect of the regular tick loop.
"""

from __future__ import annotations

import logging
from typing import Any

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
) -> dict:
    """Replay random phase_memory snapshots — Hebbian strengthening.

    Per replay:
      1. Random snapshot sampled от phase_memory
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

    snaps = list(phase_memory._snapshots)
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


def replay_phonemic(
    cortical_resonator: Any,
    phase_memory: PhaseMemory,
    phonemic_slots: tuple[int, int],
    n_replays: int = DEFAULT_N_REPLAYS,
    replay_ticks: int = DEFAULT_REPLAY_TICKS,
    rng: np.random.Generator | None = None,
) -> dict:
    """Q10 — phonemic-field consolidation: the cortical analogue of body `replay`.

    Body `replay` re-experiences felt moments through `state.body` + Hebbian K.
    A heard sound, though, lives in the cortical phonemic field, not the body
    ring — so it never consolidated. Here a sample of stored `source="audio"`
    snaps is replayed by feeding each one's `cochlear_phases` into the cortical
    phonemic slot and stepping the resonator, so its STDP reinforces the acoustic
    pattern (systems consolidation of sound). Audio snaps only; a no-op when none
    are stored. Reuses the existing `cortical_resonator.step` — no new machinery.
    """
    if rng is None:
        rng = np.random.default_rng()
    if n_replays <= 0 or replay_ticks <= 0:
        return {"phonemic_replays": 0, "snapshot_ts": []}
    audio = [
        s for s in phase_memory._snapshots
        if (s.context or {}).get("source") == "audio"
        and (s.context or {}).get("cochlear_phases")
    ]
    if not audio:
        return {"phonemic_replays": 0, "snapshot_ts": []}

    start, end = int(phonemic_slots[0]), int(phonemic_slots[1])
    width = end - start
    n_ch = int(cortical_resonator.n_channels)
    picks = rng.choice(
        len(audio), size=min(n_replays, len(audio)), replace=False,
    )
    replayed_ts: list[float] = []
    for idx in picks:
        snap = audio[int(idx)]
        coch = np.asarray(snap.context.get("cochlear_phases"), dtype=float)
        if coch.size != width:
            continue
        # Re-present the heard sound to the phonemic slot; the rest of the
        # input is silent (zero channels contribute no drive / inhibition).
        channel = np.zeros(n_ch, dtype=float)
        channel[start:end] = coch % (2 * np.pi)
        for _ in range(replay_ticks):
            try:
                cortical_resonator.step(channel)
            except Exception:
                break
        replayed_ts.append(float(snap.ts))

    if replayed_ts:
        log.info(
            "[wave_replay] phonemic-replayed %d audio snaps × %d ticks",
            len(replayed_ts), replay_ticks,
        )
    return {"phonemic_replays": len(replayed_ts), "snapshot_ts": replayed_ts}
