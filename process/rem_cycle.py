"""V1 REM cycle port — dual-phase nightly consolidation.

Port of v1/src/process/night_cycle.py core REM logic. V2-native adaptation:
V1 workspace + state_graph + cognitive_loop scaffolding не существуют —
заменены на V2 ActionGraph + Runtime._tick_history.

Two parallel REM phases (biological: emotional consolidation + creative
associations) on 24h circadian trigger:

  1. **REM emotional** — pump highest-confidence recent graph nodes.
     Salient memories get LLM elaboration → новые связи поверх удивившего.

  2. **REM creative** — find embedding-close + graph-path-far node pairs,
     add manual_link edges. «Парадоксальные связи»: близкие по смыслу но
     не linked — creative bridge.

  3. **NREM consolidation** — systems consolidation (гиппокамп→неокортекс):
     cluster near-duplicate nodes → LLM-синтез-узел → archive members.
     The SAME organ as manual collapse (`process/consolidate.py`), let run
     nightly — экземпляры уплотняются в схемы, не хоардятся.

Trigger: circadian phase near target hour (e.g. 3am) + >24h since last run.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict, deque
from typing import Any, Optional

import numpy as np

from memory.graph import ActionGraph, cosine_similarity

log = logging.getLogger(__name__)


# ── Tunable constants ─────────────────────────────────────────────────────

from core.suppression_posterior import HALF_SATURATED, MOSTLY_SATURATED
from utils.swallow import swallowed

REM_COOLDOWN_HOURS = 24.0
REM_TARGET_HOUR = 3.0  # 3am — middle of typical sleep window
REM_TRIGGER_HOUR_WINDOW = 1.5  # ±h window around target
REST_REM_WINDOW_GAIN = 2.0     # active recovery goal widens the nap window

REM_EMO_MAX_PUMPS = 3
REM_EMO_CONFIDENCE_FLOOR = HALF_SATURATED  # «node confident enough к pump»
REM_EMO_RECENT_NODES_WINDOW = 50

REM_CREATIVE_SIM_MIN = 0.7  # similarity floor для creative merge — domain
REM_CREATIVE_PATH_DIST_MIN = 3
REM_CREATIVE_BFS_CAP = 8
REM_CREATIVE_MAX_MERGES = 5
REM_CREATIVE_MIN_GRAPH_SIZE = 6

# ⚠ Type-drift lesson (Igor: «события — как будто часть выпиливали», 2026-06-11):
# scout writes `scout_seed` and pump writes `pump_thought` (graph-core rebuild);
# the OLD names `scout_thought`/`pump_node` linger here for legacy corpus nodes
# only. Without the live names REM-emotional silently stopped pumping the
# curiosity output — the same drift already bit emissions.py once.
PUMPABLE_NODE_TYPES = frozenset({
    "thought", "hypothesis", "baddle_response", "wave_response",
    "scout_seed", "pump_thought", "book_text",
    "scout_thought", "pump_node",   # legacy node names (pre-rename saves)
})


# ── Trigger ───────────────────────────────────────────────────────────────


def should_run_rem(
    timewaves: Any,
    last_run_ts: float,
    current_ts: float,
    cooldown_hours: float = REM_COOLDOWN_HOURS,
    target_hour: float = REM_TARGET_HOUR,
    window_hours: float = REM_TRIGGER_HOUR_WINDOW,
) -> bool:
    """True iff (a) >cooldown_hours since last_run AND (b) circadian phase
    в window около target_hour.

    Mirrors V1 _throttled_idle 24h gate + adds biological «nighttime»
    timing (target_hour) so REM fires когда user actually sleeps.
    """
    if current_ts - last_run_ts < cooldown_hours * 3600.0:
        return False
    try:
        circ_phase = float(timewaves.phases()[0])
    except Exception:
        return False
    hour_of_day = (circ_phase / (2 * math.pi)) * 24.0
    delta = min(
        abs(hour_of_day - target_hour),
        abs(hour_of_day - target_hour + 24.0),
        abs(hour_of_day - target_hour - 24.0),
    )
    return delta <= window_hours


# ── REM emotional — pump salient recent nodes ─────────────────────────────


def rem_emotional(
    graph: ActionGraph,
    pump_fn: Any,
    text_encoder: Any,
    llm_gateway: Any,
    substrate: Any,
    state: Any,
    max_pumps: int = REM_EMO_MAX_PUMPS,
    confidence_floor: float = REM_EMO_CONFIDENCE_FLOOR,
    recent_window: int = REM_EMO_RECENT_NODES_WINDOW,
) -> dict:
    """Pump highest-confidence recent pumpable nodes — salient memories
    get LLM elaboration.

    V2 adaptation: V1 used state_graph |RPE| threshold to identify
    «эмоционально-насыщенные эпизоды». V2 substitutes high-confidence
    recent nodes (proxy: salient = often-touched = high confidence).

    Returns {"pumped": int, "node_ids": list[int]}.
    """
    if not callable(pump_fn):
        return {"pumped": 0, "error": "pump_fn not callable"}

    recent = list(graph.nodes)[-recent_window:]
    candidates: list[tuple[float, int]] = []
    for node in recent:
        if node.scope == "deleted":
            continue
        if node.type not in PUMPABLE_NODE_TYPES:
            continue
        if node.confidence < confidence_floor:
            continue
        if node.embedding is None:
            continue
        candidates.append((node.confidence, node.id))

    if not candidates:
        return {"pumped": 0, "reason": "no_candidates"}

    candidates.sort(key=lambda x: -x[0])
    pumped_ids: list[int] = []

    for _, nid in candidates[:max_pumps]:
        try:
            new_ids = pump_fn(
                graph, text_encoder, llm_gateway, substrate, state,
                seed_node_id=nid, depth=3,
            )
            if new_ids:
                pumped_ids.append(nid)
        except Exception as e:
            log.debug("[rem_emotional] pump failed for node %d: %s", nid, e)

    if pumped_ids:
        log.info("[rem_emotional] pumped %d nodes", len(pumped_ids))

    return {"pumped": len(pumped_ids), "node_ids": pumped_ids}


# ── REM creative — embedding-close + graph-path-far → manual_link ─────────


def _build_adjacency(graph: ActionGraph) -> dict[int, set[int]]:
    """Undirected adjacency from all edges (any relation). Excludes deleted."""
    adj: dict[int, set[int]] = defaultdict(set)
    deleted = {n.id for n in graph.nodes if n.scope == "deleted"}
    for pairs in graph.edges.values():
        for src, dst in pairs:
            if src in deleted or dst in deleted:
                continue
            adj[src].add(dst)
            adj[dst].add(src)
    return adj


def _path_distance(
    adj: dict[int, set[int]],
    start: int,
    goal: int,
    cap: int = REM_CREATIVE_BFS_CAP,
) -> int:
    """BFS shortest-path distance. Returns cap+1 if unreachable or >cap."""
    if start == goal:
        return 0
    visited = {start}
    queue = deque([(start, 0)])
    while queue:
        node, dist = queue.popleft()
        if dist >= cap:
            return cap + 1
        for neighbor in adj.get(node, ()):
            if neighbor == goal:
                return dist + 1
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, dist + 1))
    return cap + 1


def rem_creative(
    graph: ActionGraph,
    sim_min: float = REM_CREATIVE_SIM_MIN,
    path_dist_min: int = REM_CREATIVE_PATH_DIST_MIN,
    max_merges: int = REM_CREATIVE_MAX_MERGES,
    bfs_cap: int = REM_CREATIVE_BFS_CAP,
    min_graph_size: int = REM_CREATIVE_MIN_GRAPH_SIZE,
    relation: str = "manual_link",
) -> dict:
    """Find embedding-close + graph-path-far pairs, add `relation` edges.

    «Парадоксальные связи» — ноды думают похожее но не linked. Creative
    bridge без LLM synthesis (cheap) — просто manual_link для morning
    surface in briefing.

    Returns {"merged": int, "pairs": list[tuple[int, int, float, int]]}
    where each tuple = (node_a_id, node_b_id, embedding_sim, path_dist).
    """
    active_nodes = [n for n in graph.nodes
                    if n.scope != "deleted" and n.embedding is not None]
    if len(active_nodes) < min_graph_size:
        return {"merged": 0, "reason": "graph_too_small",
                "size": len(active_nodes)}

    adj = _build_adjacency(graph)

    # Collect pairwise embedding similarities — cap pairs to consider
    candidates: list[tuple[float, int, int, int]] = []
    for i, a in enumerate(active_nodes):
        emb_a = np.asarray(a.embedding, dtype=float)
        for b in active_nodes[i + 1:]:
            emb_b = np.asarray(b.embedding, dtype=float)
            sim = cosine_similarity(emb_a, emb_b)
            if sim < sim_min:
                continue
            dist = _path_distance(adj, a.id, b.id, cap=bfs_cap)
            if dist < path_dist_min:
                continue
            candidates.append((sim, a.id, b.id, dist))

    candidates.sort(key=lambda x: -x[0])
    merged: list[tuple[int, int, float, int]] = []

    for sim, a_id, b_id, dist in candidates[:max_merges]:
        if graph.add_edge(a_id, b_id, relation=relation):
            merged.append((a_id, b_id, round(sim, 3), dist))

    if merged:
        log.info("[rem_creative] merged %d pairs (relation=%s)",
                  len(merged), relation)

    return {"merged": len(merged), "pairs": merged,
            "candidates_considered": len(candidates)}


# ── Combined REM cycle orchestrator ───────────────────────────────────────


def run_rem_cycle(
    graph: ActionGraph,
    pump_fn: Any,
    text_encoder: Any,
    llm_gateway: Any,
    substrate: Any,
    state: Any,
    *,
    runtime: Any = None,
    skip_wave_replay: bool = False,
    skip_emotional: bool = False,
    skip_creative: bool = False,
    skip_nrem: bool = False,
    skip_pruning: bool = False,
    n_replays: int = 5,
    replay_ticks: int = 20,
    health_score: float = 1.0,
) -> dict:
    """Full sleep cycle: wave replay → emotional → creative → NREM → pruning.

    Phase 0 (wave replay) — hippocampal SP-wave analogue. Re-experience
    random phase_memory snapshots, Hebbian strengthens recurring patterns.
    Pure wave, no LLM/graph dependence.

    Phase 1 (emotional, LLM): pump top-N confidence graph nodes.
    Phase 2 (creative): embedding-close + path-far pairs → manual_link edges.
    Phase 3 (NREM, LLM): systems consolidation — near-duplicate clusters
    collapse into synthesis nodes, members archived (экземпляры → схема).
    Phase 4 (pruning): Hebbian decay + content prune (low-conf + old).

    `skip_*` flags allow selective firing (e.g. skip_emotional когда
    LLM unavailable). Each phase failure isolated, не aborts cycle.
    """
    summary: dict = {}

    if skip_wave_replay:
        summary["wave_replay"] = {"skipped": True}
    else:
        try:
            from core.wave_replay import replay as wave_replay_fn
            summary["wave_replay"] = wave_replay_fn(
                state, substrate.phase_dynamics, substrate.phase_memory,
                n_replays=n_replays, replay_ticks=replay_ticks,
                couplings=substrate.couplings,
                health_score=health_score,
                graph=graph,
            )
        except Exception as e:
            summary["wave_replay"] = {"error": str(e)}
        # Q10 — phonemic consolidation: replay heard sounds through the cortical
        # phonemic field (body replay above can't reach it). No-op until sounds
        # are stored (Runtime.feed_audio store_memory=True).
        try:
            from adapters.phase_text_phonemic import PHONEMIC_DIM
            from core.wave_replay import replay_phonemic
            summary["phonemic_replay"] = replay_phonemic(
                substrate.cortical_resonator, substrate.phase_memory,
                phonemic_slots=(0, PHONEMIC_DIM),
                n_replays=n_replays, replay_ticks=replay_ticks,
            )
        except Exception as e:
            summary["phonemic_replay"] = {"error": str(e)}
        # WAVE consolidation of the RESIDENT self-core + abstractions (Igor 2026-07-17, stages 1-3a). REM
        # synaptic downscale (Tononi SHY, «ночью связи ослабевают») weakens every durable basin — concepts AND
        # chunk-abstractions — so the rarely-active atrophy; then the resident «кто я» crystallises from the
        # most-often-ACTIVE concepts (held-activity). All in the WAVE — NO graph replay_touches: belief узнаёт +
        # КРИСТАЛЛИЗУЕТ сам (scaffold→atrophy complete). The graph keeps its OWN roles — store · RAG-grounding ·
        # confidence · teacher (plant_belief); only the consolidation SIGNAL moved off it.
        try:
            bc = getattr(substrate, "belief_core", None)
            if bc is not None:
                pruned = bc.rem_downscale()
                n_res = bc.consolidate_wave_resident()
                summary["belief_resident"] = {"resident": n_res, "pruned": len(pruned), "source": "wave",
                                              "durable_concepts": len(bc._durable_concepts),
                                              "durable_chunks": len(bc._durable_chunks)}
            # ⊙⊙⊙ …AND THE NIGHT REACHES EVERY WAVE ORGAN, not only the one the self is made of. The
            # map of places, the object identities, the vocabulary and the sentences are all the same
            # organ on other members, and they were never sleeping: nothing weakened, nothing atrophied,
            # so their only bound was a QUOTA — a hard ceiling of two dozen abstractions apiece, which
            # is not how a memory ends. Day DIVERGES (lay whatever the world offers), night CONVERGES
            # (what was not re-lived weakens and goes) — the rhythm `docs/cone.md` names as the brain's
            # own breathing, applied where it was missing rather than described again.
            if runtime is not None and hasattr(runtime, "sleep_wave_organs"):
                summary["wave_organs"] = runtime.sleep_wave_organs()
        except Exception as e:
            summary["belief_resident"] = {"error": str(e)}

    if skip_emotional:
        summary["emotional"] = {"skipped": True}
    else:
        try:
            summary["emotional"] = rem_emotional(
                graph, pump_fn, text_encoder, llm_gateway, substrate, state,
            )
        except Exception as e:
            summary["emotional"] = {"error": str(e)}

    if skip_creative:
        summary["creative"] = {"skipped": True}
    else:
        try:
            summary["creative"] = rem_creative(graph)
        except Exception as e:
            summary["creative"] = {"error": str(e)}

    if skip_nrem:
        summary["nrem"] = {"skipped": True}
    else:
        try:
            from process.consolidate import collapse_until_no_more_clusters
            # The organ's own calibration (MOSTLY_SATURATED) — sleep runs
            # the same collapse as the manual route, just unattended.
            synth_ids = collapse_until_no_more_clusters(
                graph, text_encoder, llm_gateway, substrate, state,
            )
            summary["nrem"] = {"consolidated": len(synth_ids),
                               "node_ids": synth_ids}
        except Exception as e:
            summary["nrem"] = {"error": str(e)}

    if skip_pruning:
        summary["pruning"] = {"skipped": True}
    else:
        try:
            from process.pruning import consolidate_all
            # Relative prune (substrate-balanced) — drops decayable nodes
            # not touched в last circadian cycle AND below median confidence.
            # No chem-modulated decay rate — confidence only goes UP via use;
            # «fading» emerges relatively as other nodes get strengthened.
            summary["pruning"] = consolidate_all(graph)
        except Exception as e:
            summary["pruning"] = {"error": str(e)}

    return summary


def maybe_run(rt: "Any") -> None:  # noqa: F821 — Runtime-typed at runtime
    """Per-tick REM hook (extracted 2026-05-15 per logic audit finding A).

    Fires `run_rem_cycle` on the 24h circadian trigger. Mutates
    `rt._last_rem_run_ts` + `rt._last_rem_summary`. Phase 3g — tags
    REM-pumped nodes с phase signature for universal address space.
    Silent on failure — tick chain must not break.
    """
    from process.pump import pump_node as pump_fn
    try:
        # Cheap cooldown pre-gate so self-goals are read at most once a day.
        if rt.loop.ts - rt._last_rem_run_ts < REM_COOLDOWN_HOURS * 3600.0:
            return
        # An active recovery goal widens the REM window — when run-down the
        # substrate naps a little more readily (still 24h-gated, still circadian
        # nighttime, just a wider band). Favours the restful consolidation cycle.
        from process.self_goals import behaviour_bias
        rest = bool(behaviour_bias(rt).get("rest", False))
        window = REM_TRIGGER_HOUR_WINDOW * (REST_REM_WINDOW_GAIN if rest else 1.0)
        if not should_run_rem(
            rt.substrate.timewaves, rt._last_rem_run_ts, rt.loop.ts,
            window_hours=window,
        ):
            return
        rt._last_rem_summary = run_rem_cycle(
            rt.graph, pump_fn,
            rt.text_encoder, rt.llm_gateway,
            rt.substrate, rt.loop.state,
            runtime=rt,
            skip_emotional=not rt._llm_active(),
            skip_nrem=not rt._llm_active(),
            health_score=rt._current_pattern_health(),
        )
        rt._last_rem_run_ts = rt.loop.ts
        try:
            rt._atrophy_object_teachers()            # taught object names atrophy — recognition rests on the self-learned address
        except Exception:
            swallowed()
        import time as _t
        rt._last_rem_wall_ts = _t.time()             # wall-clock stamp so the dream surfaces + age-decays in the feed
        # Phase-tag automatic via graph.phase_stamper — REM-pumped nodes
        # auto-tagged at creation per § Unifying principle move 2.
        # NO _record_s2 — REM is substrate's autonomic consolidation
        # cycle, not user cognitive load. См. Igor's catch 2026-05-18:
        # capacity_pressure tracks user state, substrate-internal
        # activity stays internal (energy depletes via Layer 2).
    except Exception:
        swallowed()
