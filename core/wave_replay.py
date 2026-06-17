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


DEFAULT_CONSOLIDATION_TOP_K = 5

# A graph node consolidated this many times has been LIVED enough to crystallise into the wave
# neocortex (belief_core). Matches phase_memory's CONSOLIDATION_REPLAY_THRESHOLD — the same «matured
# into neocortex» moment the hippocampus uses to release the episode. Self-beliefs reach it first
# (self-referential experience repeats most), so the self-core forms on its own.
BELIEF_MATURITY = 3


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
    consolidation_top_k: int = DEFAULT_CONSOLIDATION_TOP_K,
    belief_core: Any = None,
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
         nodes whose phases_at_creation matches snap.phases via substrate-
         relative adaptive cutoff (`mean + 2σ` on the candidate distribution —
         см. `query_action_graph`). Matched nodes get `replay_touches += 1` +
         last_accessed touched. Mark snap с replay_count++. Probe-verified
         (2d2a96a): substrate-relative cutoff selects related-felt-moment
         nodes sharply. `replay_touches` distribution → median feeds
         pruning, replacing the V1-era arbitrary `+0.02` confidence boost
         (Igor 2026-05-27 «node confidence should derive от lived data,
         не stored scalar»).

    Asymmetric coupling: `health_score` ∈ [0, 1] scales effective Hebbian
    lr — REM during pathological substrate state replays patterns with
    weaker reinforcement (won't deeply consolidate pathological associations).
    Default 1.0 для backward compat. Per wave-paradigm.md § meta-mechanism.

    Returns {"replays": int, "snapshot_ts": list[float], "ticks_per": int,
    "effective_lr": float, "consolidated_nodes": dict[int, int]}.
    """
    if rng is None:
        rng = np.random.default_rng()
    if n_replays <= 0 or replay_ticks <= 0:
        return {
            "replays": 0, "snapshot_ts": [], "ticks_per": replay_ticks,
            "effective_lr": 0.0, "consolidated_nodes": {},
        }
    effective_lr = float(hebbian_lr) * float(max(0.0, min(1.0, health_score)))

    snaps = list(phase_memory._snapshots)
    if not snaps:
        return {
            "replays": 0, "snapshot_ts": [], "ticks_per": replay_ticks,
            "effective_lr": effective_lr, "consolidated_nodes": {},
        }

    consolidate = graph is not None
    query_fn = None
    if consolidate:
        from .wave_bridge import query_action_graph
        query_fn = query_action_graph(graph)
    consolidated_nodes: dict[int, int] = {}
    matured: set[int] = set()                  # nodes that crystallised into the wave neocortex this run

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
        # verified в probe 2d2a96a — substrate-relative cutoff (`mean + 2σ`
        # in `query_action_graph`) selects related-felt-moment nodes sharply
        # (probe margin ~0.4 от neighbours). hard_floor=0.0 — adaptive
        # decides где правильный порог исходя из distribution.
        if consolidate and query_fn is not None:
            try:
                hits = query_fn(
                    snap.phases,
                    min_similarity=0.0,
                    top_k=consolidation_top_k,
                )
                from memory.graph import _now_iso
                _touch_ts = _now_iso()
                for h in hits:
                    nid = int(h["payload"]["node_id"])
                    node = graph.get_node(nid)
                    if node is None or node.scope == "deleted":
                        continue
                    # Substrate's lived experience IS the trust signal —
                    # bump usage counter, not a magic +0.02 confidence push.
                    node.replay_touches = int(node.replay_touches) + 1
                    # Mark node touched — substrate's relative-prune cycle
                    # reads last_accessed to skip recently-active nodes.
                    node.last_accessed = _touch_ts
                    consolidated_nodes[nid] = (
                        consolidated_nodes.get(nid, 0) + 1
                    )
                    # Crystallise the lived-often node into the wave neocortex (the graph teaches the
                    # wave). Re-planting an already-matured node re-strengthens its attractor — Hebbian
                    # «чаще→сильнее». Self-beliefs reach maturity first → the self-core forms on its own.
                    if (belief_core is not None and node.embedding
                            and int(node.replay_touches) >= BELIEF_MATURITY):
                        try:
                            belief_core.plant_belief(str(nid), node.embedding)
                            matured.add(nid)
                        except Exception:
                            pass
                snap.context["replay_count"] = int(
                    snap.context.get("replay_count", 0),
                ) + 1
            except Exception as e:
                log.debug("[wave_replay] consolidation failed for snap: %s", e)

    # Plant the CAUSAL structure: edges between matured nodes become asymmetric transitions in the
    # wave neocortex (graph's caused_by/followed_by → belief_core directed edges). Only edges touching
    # a node matured THIS run, both ends matured — keeps it local and cheap, the core stays a CORE.
    # SCAFFOLD→ATROPHY: if the wave ALREADY predicts the edge, the graph's teaching is done — skip the
    # re-plant. `atrophied / (atrophied + taught)` = how much causal structure the wave now carries on
    # its own = «вес к S1» made measurable. The graph edge stays for RAG; only its TEACHING role retires.
    edges_taught = edges_atrophied = 0
    if belief_core is not None and matured and graph is not None:
        try:
            for rel in ("caused_by", "followed_by"):
                for a, b in graph.get_edges(rel):
                    if a not in matured and b not in matured:
                        continue
                    na, nb = graph.get_node(a), graph.get_node(b)
                    if (na is not None and nb is not None and na.embedding and nb.embedding
                            and int(na.replay_touches) >= BELIEF_MATURITY
                            and int(nb.replay_touches) >= BELIEF_MATURITY):
                        pred, _ = belief_core.predict(belief_core._project(na.embedding))
                        if pred == str(b):
                            edges_atrophied += 1          # wave already carries it — teacher steps back
                        else:
                            belief_core.plant_relation(na.embedding, nb.embedding)
                            edges_taught += 1
        except Exception as e:
            log.debug("[wave_replay] belief-edge planting failed: %s", e)

    if replayed_ts:
        log.info(
            "[wave_replay] replayed %d snapshots × %d ticks (consolidated "
            "%d graph nodes, %d matured → belief_core; edges taught %d / atrophied %d)",
            len(replayed_ts), replay_ticks, len(consolidated_nodes), len(matured),
            edges_taught, edges_atrophied,
        )

    return {
        "replays": len(replayed_ts),
        "snapshot_ts": replayed_ts,
        "ticks_per": replay_ticks,
        "effective_lr": effective_lr,
        "consolidated_nodes": consolidated_nodes,
        "belief_matured": len(matured),
        "belief_edges_taught": edges_taught,
        "belief_edges_atrophied": edges_atrophied,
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
        snap.context["replay_count"] = int(
            snap.context.get("replay_count", 0),
        ) + 1
        replayed_ts.append(float(snap.ts))

    if replayed_ts:
        log.info(
            "[wave_replay] phonemic-replayed %d audio snaps × %d ticks",
            len(replayed_ts), replay_ticks,
        )
    return {"phonemic_replays": len(replayed_ts), "snapshot_ts": replayed_ts}
