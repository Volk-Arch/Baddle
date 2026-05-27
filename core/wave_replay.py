"""Wave replay — V1 bridge.consolidate port. Hippocampal pattern reactivation.

Sample random phase_memory snapshots, force state.body to recorded phases,
run substrate forward N ticks без external input. Hebbian plasticity on
phase coupling K + amplitude couplings w strengthens recurring patterns
(SP wave replay — Sharp-wave ripple analogue).

Triggered:
  - REM cycle (24h burst replay, large n)
  - Optional intermittent rest (low-rate во время tick, small n)

V1 `wave_engine/bridge.py:consolidate(n_replays, replay_ticks)` ровно
этот mechanism. V2 adapted к body phases (N=3) instead of N=64 resonator
units. Cortical_resonator advance happens as side effect of regular tick
loop when wave_replay called from outside tick — replay is body-only.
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


DEFAULT_CONSOLIDATION_BOOST = 0.02
DEFAULT_CONSOLIDATION_THRESHOLD = 0.7
DEFAULT_CONSOLIDATION_TOP_K = 5


def replay(
    state: StateVector,
    phase_dynamics: PhaseDynamics,
    phase_memory: PhaseMemory,
    n_replays: int = DEFAULT_N_REPLAYS,
    replay_ticks: int = DEFAULT_REPLAY_TICKS,
    hebbian_lr: float = DEFAULT_REPLAY_LR,
    couplings: Any = None,
    rng: np.random.Generator | None = None,
    health_score: float = 1.0,
    graph: Any = None,
    consolidation_boost: float = DEFAULT_CONSOLIDATION_BOOST,
    consolidation_threshold: float = DEFAULT_CONSOLIDATION_THRESHOLD,
    consolidation_top_k: int = DEFAULT_CONSOLIDATION_TOP_K,
) -> dict:
    """Replay random phase_memory snapshots — Hebbian strengthening +
    hippocampus→neocortex consolidation when `graph` provided.

    Per replay:
      1. Random snapshot sampled от phase_memory
      2. state.body forced к snapshot.phases[:n_body]
      3. replay_ticks of phase_dynamics.step (no external drive, sigma=0
         — deterministic re-experience)
      4. Hebbian update K on body phases each tick
      5. (Optional) Hebbian update couplings.w на state.units каждый tick
      6. (Optional) Hippocampus→neocortex consolidation: query graph for
         nodes whose phases_at_creation matches snap.phases via
         circular_similarity; bump their confidence by `consolidation_boost`.
         Mark snap с replay_count++. Probe-verified mechanism (2d2a96a):
         REM picks high-weight phase_memory, replay strengthens semantic
         graph for nodes felt under similar substrate context.

    Asymmetric coupling: `health_score` ∈ [0, 1] scales effective Hebbian
    lr — REM during pathological substrate state replays patterns with
    weaker reinforcement (won't deeply consolidate pathological associations).
    Default 1.0 для backward compat. Per wave-paradigm.md § meta-mechanism.

    Returns {"replays": int, "snapshot_ts": list[float], "ticks_per": int,
    "effective_lr": float, "consolidated_nodes": dict[int, int],
    "consolidation_threshold": float}.
    """
    if rng is None:
        rng = np.random.default_rng()
    if n_replays <= 0 or replay_ticks <= 0:
        return {
            "replays": 0, "snapshot_ts": [], "ticks_per": replay_ticks,
            "effective_lr": 0.0, "consolidated_nodes": {},
            "consolidation_threshold": float(consolidation_threshold),
        }
    effective_lr = float(hebbian_lr) * float(max(0.0, min(1.0, health_score)))

    snaps = list(phase_memory._snapshots)
    if not snaps:
        return {
            "replays": 0, "snapshot_ts": [], "ticks_per": replay_ticks,
            "effective_lr": effective_lr, "consolidated_nodes": {},
            "consolidation_threshold": float(consolidation_threshold),
        }

    consolidate = graph is not None and consolidation_boost > 0.0
    query_fn = None
    if consolidate:
        from .wave_bridge import query_action_graph
        query_fn = query_action_graph(graph)
    consolidated_nodes: dict[int, int] = {}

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
            # Hebbian on amplitude couplings if provided (mean-centered —
            # см. CouplingMatrix.hebbian_update docstring)
            if couplings is not None and np.all(np.isfinite(state.units)):
                from .state_vector import CHEM_AXES
                _baseline = np.zeros(state.units.shape[0])
                _baseline[:len(CHEM_AXES)] = 0.5
                couplings.hebbian_update(
                    state.units, lr=effective_lr, baseline=_baseline,
                )
                np.clip(couplings.w, -1.0, 1.0, out=couplings.w)
                np.fill_diagonal(couplings.w, 0.0)
        replayed_ts.append(float(snap.ts))

        # Hippocampus → neocortex: replayed felt-moment strengthens semantic
        # graph nodes whose phases_at_creation resonates с this snap. Mechanism
        # verified в probe 2d2a96a — circular_similarity ≥ threshold selects
        # related-felt-moment nodes sharply (margin ~0.4 от neighbours).
        if consolidate and query_fn is not None:
            try:
                hits = query_fn(
                    snap.phases,
                    min_similarity=consolidation_threshold,
                    top_k=consolidation_top_k,
                )
                from memory.graph import _now_iso
                _touch_ts = _now_iso()
                for h in hits:
                    nid = int(h["payload"]["node_id"])
                    node = graph.get_node(nid)
                    if node is None or node.scope == "deleted":
                        continue
                    node.confidence = float(min(
                        1.0,
                        float(node.confidence) + float(consolidation_boost),
                    ))
                    # Mark node touched — substrate's relative-prune cycle
                    # reads last_accessed to skip recently-active nodes.
                    node.last_accessed = _touch_ts
                    consolidated_nodes[nid] = (
                        consolidated_nodes.get(nid, 0) + 1
                    )
                snap.context["replay_count"] = int(
                    snap.context.get("replay_count", 0),
                ) + 1
            except Exception as e:
                log.debug("[wave_replay] consolidation failed for snap: %s", e)

    if replayed_ts:
        log.info(
            "[wave_replay] replayed %d snapshots × %d ticks (consolidated "
            "%d graph nodes)",
            len(replayed_ts), replay_ticks, len(consolidated_nodes),
        )

    return {
        "replays": len(replayed_ts),
        "snapshot_ts": replayed_ts,
        "ticks_per": replay_ticks,
        "effective_lr": effective_lr,
        "consolidated_nodes": consolidated_nodes,
        "consolidation_threshold": float(consolidation_threshold),
    }
