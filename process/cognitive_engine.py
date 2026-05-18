"""Cognitive Engine — convergence orchestrator («пока не сойдётся»).

The heart of the V1↔V2 merger. V1 could run any query through a pipeline of
iterations — «выявляя сильное, убирая слабое, пока не сойдётся в единый
текст». This is that loop, reconstructed under the V2 paradigm:

    hybrid_think(query):
        thought = a query node + the session subgraph it grows
        loop:
            metrics = substrate_observe(runtime)   # the substrate IS the judge
            target  = pick the weakest refinable node (|conf − 0.5| max)
            action  = decide_action(metrics, ...)  # rule-based router
            execute(action, ...)                   # → thought_tools (the worker)
            if is_converged(...): break            # avg confidence plateau
        finalize → the strongest idea

**Substrate as judge, not driver.** The substrate runs its own dynamics in
the background; the engine consults `runtime.state_snapshot()` as an oracle
each iteration. Its observables (sync_regime / pattern_health / coherence /
cognition_load) divert the router — they are NOT new logic.

**Convergence is V1's, grounded.** V1 execute_deep stopped on a confidence
plateau: ≥3 refinable nodes whose average confidence crosses ~0.85, or a
stall (flat average for N iterations), or a hard iteration cap. `smartdc`
already drives node confidence via `graph.bayes_update`, so running the
loop naturally moves the average — no separate scoring machinery needed.

Per V3 merger plan Phase 3b + memory
project_onn_llm_cognitive_engine_20260514.md. V1 ref:
v1/src/process/assistant_exec.py:643 (execute_deep) + modes.py:184 (should_stop).

Litmus (feedback_v2_anti_bloat): module-level functions + a `Thought`
dataclass — NOT a `*Engine` class hierarchy. The orchestrator composes the
Phase 3a thought_tools; it adds no new substrate logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from memory.graph import ActionGraph, Node

from core.suppression_posterior import (
    HALF_SATURATED, MOSTLY_SATURATED, PlateauDetector,
)

from .thought_tools import elaborate, rephrase, smartdc, think

# Node types the engine treats as refinable «open ideas» — pick_weakest and
# the convergence average operate over these. elaboration / thesis /
# antithesis / synthesis nodes are tool byproducts, not refinement targets.
REFINABLE_TYPES = ("hypothesis", "thought")

# Convergence (V1 execute_deep — confidence plateau «пока не сойдётся»).
# Structural: confidence near 2×CLT_MIN observations equivalent saturation
# = «substrate has mostly converged on this set of beliefs».
CONVERGENCE_THRESHOLD = MOSTLY_SATURATED  # ≈ 0.87 — substrate mostly converged
CONVERGENCE_MIN_NODES = 3                  # domain: need ≥ 3 thoughts
# STALL plateau via `PlateauDetector` (window=3, ε = saturation alpha).
# Replaces `STALL_LIMIT=3` + `STALL_DELTA=0.015` magic with structural
# adaptive convergence per `feedback_auto_calibration_pattern`.

# Router thresholds.
BUDGET_PRESSURE = MOSTLY_SATURATED         # pressure ≥ mostly-saturated → stop
UNHEALTHY_PATTERN = HALF_SATURATED         # health below midpoint → rephrase
THIN_THOUGHT = 3                           # domain: < 3 refinable nodes
CREATIVE_COHERENCE = 1.0 - MOSTLY_SATURATED  # ≈ 0.13 — «near-incoherent» trigger


@dataclass
class Thought:
    """A query + the session subgraph it grows. Travels through the loop.

    `node_ids` is the V1 «session_indices» — every node created during this
    think session. `history` logs one dict per iteration (action, target,
    avg_confidence, observed metrics).
    """

    query: str
    root_node_id: int
    node_ids: list[int] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)
    avg_confidence: float = 0.5
    stop_reason: str = ""
    final_node_id: int | None = None
    final_text: str = ""


# ── Substrate observation — the judge's read ─────────────────────────────


def substrate_observe(runtime: Any) -> dict:
    """Read the substrate's current state — the «judge's» disposition.

    Plucks the router-relevant observables from `runtime.state_snapshot()`.
    The substrate runs its own dynamics in the background; the engine
    consults it as an oracle — it is not driven in lockstep.
    """
    try:
        snap = runtime.state_snapshot()
    except Exception:
        snap = {}
    cognition = snap.get("cognition") or {}
    return {
        "sync_regime": snap.get("sync_regime", "FLOW"),
        "pattern_health": float(snap.get("pattern_health", 1.0)),
        "coherence": float(snap.get("coherence_R", 0.0)),
        "stuck": snap.get("stuck_observation") is not None,
        "system2_pressure": float(cognition.get("system2_pressure", 0.0)),
    }


# ── Refinable-node helpers ───────────────────────────────────────────────


def _refinable_nodes(thought: Thought, graph: ActionGraph) -> list[Node]:
    """Live refinable «open idea» nodes in the thought's subgraph."""
    out: list[Node] = []
    for nid in thought.node_ids:
        node = graph.get_node(nid)
        if (
            node is not None and node.scope == "graph"
            and node.type in REFINABLE_TYPES
        ):
            out.append(node)
    return out


def _avg_confidence(thought: Thought, graph: ActionGraph) -> float:
    """Mean confidence over the refinable nodes. 0.5 when there are none."""
    nodes = _refinable_nodes(thought, graph)
    if not nodes:
        return 0.5
    return sum(n.confidence for n in nodes) / len(nodes)


def _pick_weakest(thought: Thought, graph: ActionGraph) -> int | None:
    """The most uncertain refinable node — min |confidence − 0.5|.

    V1's entropy selection: a node sitting at 0.5 confidence is maximally
    uncertain and most needs work; confident nodes are left alone. None if
    the thought has no refinable nodes.
    """
    nodes = _refinable_nodes(thought, graph)
    if not nodes:
        return None
    return min(nodes, key=lambda n: abs(n.confidence - 0.5)).id


# ── Router — the substrate is the judge ──────────────────────────────────


def decide_action(
    metrics: dict, thought: Thought, refinable_count: int,
    bypass_budget: bool = False,
) -> str:
    """Rule-based router. Returns «stop» / «rephrase» / «think» / «deepen».

    «deepen» (elaborate → smartdc) is V1's proven default; the substrate
    observables divert from it:
      - System 2 saturated → stop (budget gate)
      - substrate stuck / pathological pattern_health → rephrase (shake the
        thought loose), guarded against rephrase loops
      - thin thought (few refinable nodes) → think (expand laterally first)
      - low substrate coherence + an established thought → creative_seed:
        the substrate's wandering mind contributes a spontaneous recall as
        fresh material (guarded against loops)

    sync_regime is observed + recorded in history but not yet a router
    branch — pending empirical tuning (V3 merger plan open question #7).

    `bypass_budget` — set True when explicit user request triggered the
    loop. Skips the S2 saturation gate (caller already paid the cost via
    intent; substrate's autonomic budget tracking is for background
    probes, не deliberate user-initiated research). Per Igor's research-
    mode catch: «stopped immediately, 0 iter, budget».
    """
    if not bypass_budget and metrics.get("system2_pressure", 0.0) >= BUDGET_PRESSURE:
        return "stop"
    last_action = thought.history[-1]["action"] if thought.history else None
    unhealthy = (
        bool(metrics.get("stuck"))
        or metrics.get("pattern_health", 1.0) < UNHEALTHY_PATTERN
    )
    if unhealthy and last_action != "rephrase":
        return "rephrase"
    if refinable_count < THIN_THOUGHT:
        return "think"
    if (
        metrics.get("coherence", 1.0) < CREATIVE_COHERENCE
        and last_action != "creative_seed"
    ):
        return "creative_seed"
    return "deepen"


# ── Dispatcher — the LLM is the worker ───────────────────────────────────


def execute(
    action: str, thought: Thought, target_id: int, runtime: Any,
) -> dict:
    """Run the action's thought_tool(s), extend `thought.node_ids`, return
    an info dict for the iteration history.

    «stop» is handled by hybrid_think and never reaches here. Tool failures
    degrade inside the tools themselves (no new nodes) — the loop continues.
    """
    graph = runtime.graph
    encoder = runtime.text_encoder
    gateway = runtime.llm_gateway
    substrate = runtime.substrate
    state = runtime.loop.state
    new_ids: list[int] = []

    if action == "rephrase":
        rephrase(graph, encoder, gateway, substrate, state, target_id)
        # rephrase mutates the node in place — no new nodes
    elif action == "think":
        new_ids = think(
            graph, encoder, gateway, substrate, state, target_id, n=3,
        )
    elif action == "deepen":
        new_ids += elaborate(
            graph, encoder, gateway, substrate, state, target_id, n=2,
        )
        dc = smartdc(graph, encoder, gateway, substrate, state, target_id)
        if dc:
            for key in ("thesis_id", "antithesis_id", "synthesis_id"):
                nid = dc.get(key)
                if nid is not None:
                    new_ids.append(nid)
    elif action == "creative_seed":
        # The substrate's wandering mind contributes a spontaneous recall
        # (z-score outlier memory) as a fresh `thought` node — refinable
        # material the deliberate loop didn't ask for. No-op if the
        # substrate has nothing к surface.
        recall = None
        try:
            recall = runtime.spontaneous()
        except Exception:
            recall = None
        if recall and recall.get("text"):
            new_ids.append(encoder.to_graph_node(
                graph, str(recall["text"]), node_type="thought",
                topic="creative_seed",
                extras={"via": "creative_seed", "source": "spontaneous_recall"},
            ))

    thought.node_ids.extend(new_ids)
    return {
        "action": action,
        "target_node_id": target_id,
        "new_node_ids": new_ids,
    }


# ── Convergence — V1's confidence plateau ────────────────────────────────


def is_converged(thought: Thought, graph: ActionGraph) -> tuple[bool, str]:
    """V1 execute_deep convergence — confidence plateau «пока не сойдётся».

    Converged when avg confidence of thought's refinable nodes crosses
    `CONVERGENCE_THRESHOLD` (≥ `CONVERGENCE_MIN_NODES` present), OR
    `PlateauDetector` detects stall (recent avg_confidence values within
    ε = `_SATURATION_ALPHA` band). Hard max_iter cap enforced by hybrid_
    think.

    Reads `thought.history`; must already include the current iteration's
    `avg_confidence`. Returns (converged, reason).
    """
    nodes = _refinable_nodes(thought, graph)
    if len(nodes) < CONVERGENCE_MIN_NODES:
        return False, ""
    avg_conf = sum(n.confidence for n in nodes) / len(nodes)
    if avg_conf >= CONVERGENCE_THRESHOLD:
        return True, "confidence_converged"
    # Adaptive plateau check — replaces STALL_LIMIT=3 + STALL_DELTA=0.015
    # magic с structural ε derived от saturation math.
    detector = PlateauDetector(window=3)
    for h in thought.history:
        if "avg_confidence" in h:
            detector.observe(h["avg_confidence"])
    if detector.plateau():
        return True, "stall"
    return False, ""


# ── Finalize — surface the strongest idea ────────────────────────────────


def _finalize(thought: Thought, graph: ActionGraph) -> tuple[int, str]:
    """Pick the converged answer — the strongest idea the thought produced.

    Highest-confidence live node in the thought's subgraph (excluding the
    root query), with `synthesis` type as a tiebreaker (smartdc's «истина
    посередине»). Falls back к the root if nothing else exists.
    """
    best: Node | None = None
    best_key: tuple[float, int] = (-1.0, 0)
    for nid in thought.node_ids:
        if nid == thought.root_node_id:
            continue
        node = graph.get_node(nid)
        if node is None or node.scope != "graph" or not node.text:
            continue
        key = (node.confidence, 1 if node.type == "synthesis" else 0)
        if key > best_key:
            best_key = key
            best = node
    if best is None:
        root = graph.get_node(thought.root_node_id)
        return thought.root_node_id, (root.text if root else thought.query)
    return best.id, best.text


# ── The loop ─────────────────────────────────────────────────────────────


def hybrid_think(
    runtime: Any,
    query: str,
    max_iter: int = 50,
    on_iteration: Callable[[dict], Any] | None = None,
    bypass_budget: bool = False,
) -> dict:
    """Convergence orchestrator — evolve a query into a converged thought.

    Each iteration: observe the substrate (the judge) → pick the weakest
    refinable node → route к a thought_tool → execute → check convergence.
    Runs «пока не сойдётся» — avg-confidence threshold or stall — with
    `max_iter` as the hard safety cap (convergence usually stops it far
    earlier). Per V3 merger plan Phase 3b + V1 execute_deep.

    `on_iteration`, if given, is called with each iteration's history entry
    as it lands — surfaces «рождение мысли» live (Runtime.think wires it к
    the SSE bus). A callback failure never breaks the loop.

    Returns {query, final_text, final_node_id, root_node_id, node_ids,
    iterations, stop_reason, avg_confidence, history}. `stop_reason` ∈
    {confidence_converged, stall, budget, max_iter}.
    """
    graph = runtime.graph
    root_id = runtime.text_encoder.to_graph_node(
        graph, query, node_type="hypothesis", topic="think", confidence=0.5,
    )
    thought = Thought(query=query, root_node_id=root_id, node_ids=[root_id])

    for i in range(max(1, max_iter)):
        metrics = substrate_observe(runtime)
        target_id = _pick_weakest(thought, graph)
        if target_id is None:
            target_id = root_id  # defensive — the root is always refinable
        refinable_count = len(_refinable_nodes(thought, graph))
        action = decide_action(metrics, thought, refinable_count, bypass_budget=bypass_budget)
        if action == "stop":
            thought.stop_reason = "budget"
            break
        info = execute(action, thought, target_id, runtime)
        thought.avg_confidence = _avg_confidence(thought, graph)
        entry = {
            "iteration": i,
            "avg_confidence": round(thought.avg_confidence, 4),
            "sync_regime": metrics["sync_regime"],
            "pattern_health": round(metrics["pattern_health"], 3),
            **info,
        }
        thought.history.append(entry)
        if on_iteration is not None:
            try:
                on_iteration(entry)
            except Exception:
                pass  # a callback failure must not break the loop
        converged, reason = is_converged(thought, graph)
        if converged:
            thought.stop_reason = reason
            break
    else:
        thought.stop_reason = "max_iter"

    thought.final_node_id, thought.final_text = _finalize(thought, graph)
    return {
        "query": query,
        "final_text": thought.final_text,
        "final_node_id": thought.final_node_id,
        "root_node_id": thought.root_node_id,
        "node_ids": list(thought.node_ids),
        "iterations": len(thought.history),
        "stop_reason": thought.stop_reason,
        "avg_confidence": round(thought.avg_confidence, 4),
        "history": thought.history,
    }
