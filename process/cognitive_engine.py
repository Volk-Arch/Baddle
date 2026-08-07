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
    HALF_SATURATED, MOSTLY_SATURATED, _SATURATION_ALPHA,
)

from .thought_tools import elaborate, rephrase, smartdc, think
from utils.swallow import swallowed

# Node types the engine treats as refinable «open ideas» — pick_weakest and
# the convergence average operate over these. elaboration / thesis /
# antithesis / synthesis nodes are tool byproducts, not refinement targets.
REFINABLE_TYPES = ("hypothesis", "thought")

# Convergence (V1 execute_deep — confidence plateau «пока не сойдётся»).
# Structural: confidence near 2×CLT_MIN observations equivalent saturation
# = «substrate has mostly converged on this set of beliefs».
CONVERGENCE_THRESHOLD = MOSTLY_SATURATED  # ≈ 0.87 — substrate mostly converged
CONVERGENCE_MIN_NODES = 3                  # domain: need ≥ 3 thoughts

# Stall plateau — V1 execute_deep growth-counter ported. Range-based
# `PlateauDetector` killed research mode at iter 3 every time: new nodes
# default к 0.5 confidence, balanced synthesis (Qwen's typical output)
# fires no `bayes_update`, avg-confidence cluster around 0.5 → range=0
# triggers plateau. V1's growth-counter measures PROGRESS, not stability:
# any growth resets the stall, only sustained non-growth stops the loop.
# Constants:
#   STALL_EPSILON   — «one CLT-step of growth», structural floor that
#                     beats numeric noise (V1 had 0.015 magic; ours
#                     derives от saturation math).
#   STALL_LIMIT     — V1-proven 3 consecutive non-growths.
#   MIN_HISTORY     — substrate's warmup; cognitive_engine adds neutral
#                     nodes early (think/elaborate) before smartdc moves
#                     anyone's confidence. Skip plateau until enough work
#                     has happened. = CONVERGENCE_MIN_NODES × 2.
STALL_EPSILON = _SATURATION_ALPHA       # ≈ 0.033 — full CLT-step (was /2.0
                                        # = 0.017 which sat exactly at the
                                        # boundary of typical late-iter
                                        # deltas → plateau didn't fire,
                                        # substrate ran к max_iter though
                                        # clearly settled)
STALL_LIMIT = 3
MIN_HISTORY_FOR_STALL = CONVERGENCE_MIN_NODES * 2  # = 6

# Barren-generative convergence. A `think`/`deepen` that adds NO new node means the substrate
# LOOPED BACK on every angle it has — `_generate_until_dup` self-terminated on a near-dup, which
# CORROBORATES (bumps the matched node's Beta) instead of expanding. _BARREN_LIMIT such iters in a
# row = the thought is as developed as it gets, even when it sits on < CONVERGENCE_MIN_NODES nodes:
# a NARROW query corroborates a couple of nodes to confidence rather than spawning new ones, so the
# ≥3-node gate never opens and confidence creeps asymptotically below threshold → ran to max_iter
# (vector-mode did exactly this, probe s2_mode_convergence). The substrate's own «нечего добавить»
# IS convergence; the confidence/stall checks still preempt whenever they fire first.
_BARREN_LIMIT = 2

# Final-synthesis K — top nodes fed back к LLM для compiled answer (V1
# `force_synthesize_top` default = 7; ours = 2×min_nodes для structural
# scale parity). Below this size pool degrades naturally — _finalize
# uses what it has.
FINAL_SYNTHESIS_K = CONVERGENCE_MIN_NODES * 2  # = 6

# Router thresholds.
BUDGET_PRESSURE = MOSTLY_SATURATED         # pressure ≥ mostly-saturated → stop
# `pattern_health` = last `coherence_R` value. With N=6 phases mostly
# uncoupled, Kuramoto R noise floor sits around 1/√N ≈ 0.4 — a HALF_
# SATURATED threshold fires nearly every iteration on a cold-start
# substrate, killing research mode (rephrase loop). Use «near-incoherent»
# threshold: substrate judged unhealthy only когда coherence drops
# below the noise floor — true dissociation, not normal low-coupling
# baseline.
UNHEALTHY_PATTERN = 1.0 - MOSTLY_SATURATED   # ≈ 0.13 — near-incoherent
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

    # The chain's anchor — every iteration's prompt carries the ORIGINAL
    # question (Igor 2026-06-11: deep steps saw only the previous step's
    # text and free-associated away from what the think was about).
    origin = thought.query

    if action == "rephrase":
        rephrase(graph, encoder, gateway, substrate, state, target_id,
                 origin=origin)
        # rephrase mutates the node in place — no new nodes
    elif action == "think":
        new_ids = think(
            graph, encoder, gateway, substrate, state, target_id,
            origin=origin,
        )
    elif action == "deepen":
        new_ids += elaborate(
            graph, encoder, gateway, substrate, state, target_id,
            origin=origin,
        )
        dc = smartdc(graph, encoder, gateway, substrate, state, target_id,
                     origin=origin)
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
    elif action == "pairwise":
        # Tournament mode opening — pairwise LLM-judge compare of all
        # option-children, bayes_update each per win-rate. V1's
        # «execute_tournament» port — ranking signal lives on options'
        # confidence so finalize_winner picks meaningfully.
        _tournament_pairwise(thought, runtime)
    elif action == "disputes":
        # Dispute mode opening — smartdc on each position-child, so
        # each position gets its own thesis/antithesis/synthesis
        # triangle before main loop. V1's «dialectic_flow» parity.
        for nid in list(thought.node_ids):
            node = graph.get_node(nid)
            if node is None or node.extras.get("role") != "position":
                continue
            dc = smartdc(graph, encoder, gateway, substrate, state, nid,
                         origin=origin)
            if dc:
                for key in ("thesis_id", "antithesis_id", "synthesis_id"):
                    sid = dc.get(key)
                    if sid is not None:
                        new_ids.append(sid)

    thought.node_ids.extend(new_ids)
    return {
        "action": action,
        "target_node_id": target_id,
        "new_node_ids": new_ids,
    }


def _tournament_pairwise(thought: Thought, runtime: Any) -> None:
    """Pairwise option compare via LLM-judge. Updates each option's
    confidence by win-rate (bayes_update supports=True for winners,
    supports=False for losers; strength scales by win-rate). Cap N=5
    options (10 pairs) к keep cost bounded — beyond that тournament
    semantics break down anyway.
    """
    graph = runtime.graph
    gateway = runtime.llm_gateway
    substrate = runtime.substrate
    state = runtime.loop.state
    # Gather option-children
    options = []
    for nid in thought.node_ids:
        n = graph.get_node(nid)
        if n is not None and n.scope == "graph" and n.extras.get("role") == "option":
            options.append(n)
    if len(options) < 2:
        return
    options = options[:5]  # cost cap — N×(N-1)/2 LLM calls
    # Optional criteria от root context
    root = graph.get_node(thought.root_node_id)
    criteria = ""
    if root is not None:
        ctx = root.extras.get("mode_context") if isinstance(root.extras, dict) else None
        if isinstance(ctx, dict):
            criteria = str(ctx.get("criteria") or "").strip()
    # Run all pairs
    wins: dict[int, int] = {opt.id: 0 for opt in options}
    pairs = [(a, b) for i, a in enumerate(options) for b in options[i + 1:]]
    for a, b in pairs:
        prompt = f'Контекст: «{thought.query}».\n'
        if criteria:
            prompt += f'Критерии: {criteria}\n'
        prompt += (
            f'A. {a.text}\nB. {b.text}\n\n'
            'Какой вариант лучше — A или B? Ответь ОДНОЙ буквой (A или B), '
            'без пояснений и без кавычек.'
        )
        try:
            response = gateway.chat(
                user_message=prompt,
                substrate=substrate, state=state,
                graph=None, text_encoder=None,
                suppress_state_prefix=True,
                max_tokens_override=8,
            ).strip().upper()
        except Exception:
            continue
        # Take first letter (LLMs occasionally add «.», «:» or whitespace)
        first = next((c for c in response if c.isalpha()), "")
        if first == "A":
            wins[a.id] += 1
        elif first == "B":
            wins[b.id] += 1
        # else: parse failed — skip this pair
    # Apply confidence updates по win-rate. n_competitors = N − 1.
    n_competitors = len(options) - 1
    for opt in options:
        win_rate = wins[opt.id] / n_competitors
        if win_rate >= 0.5:
            # Winner — confidence boost proportional к dominance
            graph.bayes_update(
                opt.id, supports=True, strength=min(1.0, win_rate),
            )
        else:
            # Loser — confidence drag proportional к loss rate
            graph.bayes_update(
                opt.id, supports=False, strength=min(1.0, 1.0 - win_rate),
            )


# ── Convergence — V1's confidence plateau ────────────────────────────────


def is_converged(thought: Thought, graph: ActionGraph) -> tuple[bool, str]:
    """V1 execute_deep convergence — confidence plateau «пока не сойдётся».

    Two stop conditions:
      1. Avg confidence of thought's refinable nodes ≥ CONVERGENCE_THRESHOLD
         (≥ CONVERGENCE_MIN_NODES present) — substrate confident on enough
         material.
      2. Growth-counter stall — STALL_LIMIT consecutive iterations failed
         к grow avg by > STALL_EPSILON. Substrate stopped progressing.
         Skipped until history reaches MIN_HISTORY_FOR_STALL (warmup —
         early iters mostly add neutral 0.5 nodes; smartdc starts moving
         confidence только когда there's material к synthesize over).

    Reads `thought.history`; must already include the current iteration's
    `avg_confidence`. Returns (converged, reason).
    """
    nodes = _refinable_nodes(thought, graph)
    if len(nodes) < CONVERGENCE_MIN_NODES:
        return False, ""
    avg_conf = sum(n.confidence for n in nodes) / len(nodes)
    if avg_conf >= CONVERGENCE_THRESHOLD:
        return True, "confidence_converged"
    # Stall counts ONLY the main-loop history — opening_actions (which
    # may bump avg_confidence в one big step) shouldn't poison the
    # plateau detector. Filter on iteration >= 0 (opening uses -1).
    history = [
        h["avg_confidence"]
        for h in thought.history
        if "avg_confidence" in h and h.get("iteration", 0) >= 0
    ]
    if len(history) < MIN_HISTORY_FOR_STALL:
        return False, ""
    # Plateau = movement smaller than STALL_EPSILON для STALL_LIMIT
    # consecutive iters. Tracks ABSOLUTE drift, not signed growth — V1's
    # «no-growth-counter» was right for tasks where confidence is supposed
    # к monotonically grow, but research-mode substrate may LEGITIMATELY
    # explore down (smartdc finds contradicting evidence → bayes update
    # decreases confidence). Substrate's «работа» = any movement; «застрял»
    # = neither up nor down. Any change > ε resets stall.
    stall = 0
    for i in range(len(history) - 1, 0, -1):
        if abs(history[i] - history[i - 1]) <= STALL_EPSILON:
            stall += 1
            if stall >= STALL_LIMIT:
                return True, "stall"
        else:
            break  # meaningful movement (up or down) — substrate still working
    # «Going wrong» — a sustained DECLINE means smartdc keeps finding contradicting
    # evidence: the hypothesis is being REFUTED. That's a real conclusion (rejected),
    # not «still working» — stop and let _finalize mark it low. (The stall loop above
    # only catches FLAT; a steady decline resets it every step → ran to max_iter.)
    decline = 0
    for i in range(len(history) - 1, 0, -1):
        if history[i] < history[i - 1] - STALL_EPSILON:
            decline += 1
            if decline >= STALL_LIMIT:
                return True, "rejected"
        else:
            break
    return False, ""


# ── Finalize — surface the strongest idea ────────────────────────────────


def _finalize(
    thought: Thought, runtime: Any,
    finalize_strategy: str = "compile",
) -> tuple[int, str]:
    """Compile a final answer от the thought's session nodes.

    V1's `force_synthesize_top` port: substrate explored N nodes; one
    extra LLM call compiles top-K (synthesis-type preferred, then by
    confidence) into a connected final response. Cheap vs the dozens
    spent on the convergence loop, large payoff in answer quality —
    avoids the prior «pick highest-conf node» failure mode where a
    rephrased query won по confidence alone.

    `finalize_strategy` (per-mode, see `process/modes.py`):
      compile  — paragraph synthesis от top-K (default)
      ordered  — preserve list order (pipeline mode)
      ranked   — sort by importance (cascade / scales)
      winner   — pick best option, explain choice (tournament / race)

    For modes с child nodes (`extras["role"]`), child nodes get priority
    placement в the candidate list — they are the substrate's actual
    inputs к weigh, не just smartdc byproducts.

    Graceful degradation:
      - LLM call fails → return top-1 candidate (prior behavior)
      - No candidates at all → return the root query

    The compiled answer is materialised as a `synthesis` graph node
    с `topic="final_synthesis"` so future recall surfaces the answer,
    not the scratch nodes.
    """
    from process.modes import finalize_prompt

    graph = runtime.graph
    candidates: list[Node] = []
    for nid in thought.node_ids:
        if nid == thought.root_node_id:
            continue
        node = graph.get_node(nid)
        if node is None or node.scope != "graph" or not node.text:
            continue
        candidates.append(node)
    if not candidates:
        root = graph.get_node(thought.root_node_id)
        return thought.root_node_id, (root.text if root else thought.query)
    # Rank — strategy-aware:
    #   ordered:  preserve insertion order (pipeline steps respect input order)
    #   ranked:   confidence desc (cascade/scales: weight = importance)
    #   winner:   confidence desc, child nodes only (tournament/race options)
    #   compile:  synthesis-first, then confidence (default research)
    if finalize_strategy == "ordered":
        # Pipeline — children (role=step) first в insertion order, then
        # synthesis byproducts. Order matters; don't sort.
        children = [n for n in candidates if n.extras.get("role")]
        rest = [n for n in candidates if not n.extras.get("role")]
        ranked = children + sorted(
            rest, key=lambda n: (1 if n.type == "synthesis" else 0, n.confidence),
            reverse=True,
        )
    elif finalize_strategy == "winner":
        # Tournament/race — only child options compete; synthesis nodes feed
        # context but the winner must come от the input set.
        children = [n for n in candidates if n.extras.get("role")]
        if not children:  # fallback к full set if no role-tagged children
            children = candidates
        ranked = sorted(
            children, key=lambda n: n.confidence, reverse=True,
        )
    elif finalize_strategy == "ranked":
        # Cascade/scales — children ordered by confidence
        children = [n for n in candidates if n.extras.get("role")]
        rest = [n for n in candidates if not n.extras.get("role")]
        ranked = sorted(
            children, key=lambda n: n.confidence, reverse=True,
        ) + sorted(
            rest, key=lambda n: (1 if n.type == "synthesis" else 0, n.confidence),
            reverse=True,
        )
    elif finalize_strategy == "dialectic":
        # Dispute — position-children anchor the bullets (they ARE the
        # disputed positions); thesis/antithesis/synthesis byproducts от
        # smartdc-each-position feed context. Children first preserves
        # input order, byproducts ranked by confidence.
        positions = [n for n in candidates if n.extras.get("role") == "position"]
        rest = [n for n in candidates if n not in positions]
        ranked = positions + sorted(
            rest, key=lambda n: (1 if n.type == "synthesis" else 0, n.confidence),
            reverse=True,
        )
    elif finalize_strategy == "brainstorm":
        # Fan — many varied ideas. think-output thoughts are the bulk;
        # synthesis/elaboration is decoration. Prioritize по type
        # «thought» (explore breadth), then by confidence.
        ranked = sorted(
            candidates,
            key=lambda n: (1 if n.type == "thought" else 0, n.confidence),
            reverse=True,
        )
    else:  # compile
        ranked = sorted(
            candidates,
            key=lambda n: (1 if n.type == "synthesis" else 0, n.confidence),
            reverse=True,
        )
    top_k = ranked[:FINAL_SYNTHESIS_K]
    # LLM compile pass — one call, returns the structured answer. Uses
    # `suppress_state_prefix=True` so substrate's «You feel: …» preamble
    # doesn't leak into the user-facing output. Output length = the single
    # config.max_tokens (no per-strategy cap — one Settings knob, no truncation).
    try:
        bullets = "\n".join(f"{i + 1}. {n.text}" for i, n in enumerate(top_k))
        prompt = finalize_prompt(finalize_strategy, thought.query, bullets)
        response = runtime.llm_gateway.chat(
            user_message=prompt,
            substrate=runtime.substrate, state=runtime.loop.state,
            graph=None, text_encoder=None,
            suppress_state_prefix=True,
        ).strip()
    except Exception:
        response = ""
    if response:
        # Confidence value — substrate's MOST-settled belief among ALL
        # candidates (max), не avg. Avg dilutes с neutral byproducts;
        # max captures «substrate's conviction в the best idea».
        # Use candidates (all refinable + byproducts) instead of top_k —
        # top_k is sorted (is_synthesis, confidence) so synthesis nodes
        # с default 0.5 conf hide actually-bumped hypothesis nodes ниже.
        final_conf = max(n.confidence for n in candidates) if candidates else 0.5
        # Confidence = the work OUTCOME, no 0.5 floor masking failure. A resolved
        # thought (converged / settled-stall / rejected) also hands the answer its
        # EXAMINED Beta evidence (low variance = real knowledge); a thought that ran
        # out (max_iter / budget) leaves it RAW (born ~0.5/total-5) so the REM prune
        # treats it as scratch, not settled belief.
        resolved = thought.stop_reason in (
            "confidence_converged", "stall", "rejected",
        )
        final_id = runtime.text_encoder.to_graph_node(
            graph, response, node_type="synthesis",
            topic="final_synthesis",
            confidence=final_conf,
            extras={
                "source_nodes": [n.id for n in top_k],
                "query": thought.query,
                "finalize_strategy": finalize_strategy,
            },
        )
        root_node = graph.get_node(thought.root_node_id)
        if resolved and root_node is not None:
            from memory.graph import confidence_to_alpha_beta
            fn = graph.get_node(final_id)
            if fn is not None:
                tot = max(4.0, float(root_node.alpha) + float(root_node.beta))
                fn.alpha, fn.beta = confidence_to_alpha_beta(final_conf, total=tot)
                fn.confidence = round(fn.alpha / (fn.alpha + fn.beta), 3)
        thought.node_ids.append(final_id)
        return final_id, response
    # Fallback — best single candidate (prior behavior).
    best = top_k[0] if top_k else candidates[0]
    return best.id, best.text


# ── The loop ─────────────────────────────────────────────────────────────


def hybrid_think(
    runtime: Any,
    query: str,
    max_iter: int = 50,
    on_iteration: Callable[[dict], Any] | None = None,
    bypass_budget: bool = False,
    mode_id: str | None = None,
    args: dict | None = None,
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

    `mode_id` + `args` — V1-port mode dispatch (`process/modes.py`).
    When set: seed shape comes от `seed_thought(mode, args, runtime)`
    (root + child nodes per the mode's `list_field`), and `_finalize`
    uses the mode's `finalize_strategy`. When unset: legacy single-query
    seeding с default «compile» finalize.

    Returns {query, final_text, final_node_id, root_node_id, node_ids,
    iterations, stop_reason, avg_confidence, history, mode}. `stop_reason`
    ∈ {confidence_converged, stall, exhausted, budget, max_iter}.
    """
    from process.modes import get_mode, seed_thought

    graph = runtime.graph
    mode = get_mode(mode_id) if mode_id else None
    if mode is not None:
        thought = seed_thought(mode, args or {}, runtime)
    else:
        root_id = runtime.text_encoder.to_graph_node(
            graph, query, node_type="hypothesis",
            topic="think", confidence=0.5,
        )
        thought = Thought(query=query, root_node_id=root_id, node_ids=[root_id])

    # Snapshot pre-task state для multi-component reward vector
    # (Igor 2026-05-18 external LLM design): R = ΔCoherence + ΔClarity
    # − ΔEntropy. Substrate's «outcome vector», не scalar final_conf.
    pre_coherence = _snapshot_coherence(runtime)
    pre_entropy = _snapshot_posterior_entropy(runtime)
    barren = 0   # consecutive generative iters that added nothing new (looped-back → exhausted)

    # Mode opening — fixed action sequence перед plateau-driven loop.
    # Tournament's «pairwise» updates options' confidence; dispute's
    # «disputes» fires smartdc на каждой position. Other modes have
    # empty opening_actions и идут сразу в the generic loop.
    if mode is not None and mode.opening_actions:
        for opening_action in mode.opening_actions:
            try:
                info = execute(
                    opening_action, thought, thought.root_node_id, runtime,
                )
            except Exception:
                info = {"action": opening_action, "error": True}
            thought.avg_confidence = _avg_confidence(thought, graph)
            entry = {
                "iteration": -1,         # opening phase, not counted к max_iter
                "avg_confidence": round(thought.avg_confidence, 4),
                "sync_regime": "OPENING",
                "pattern_health": 1.0,
                "mode_opening": True,
                **info,
            }
            thought.history.append(entry)
            if on_iteration is not None:
                try:
                    on_iteration(entry)
                except Exception:
                    swallowed()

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
                swallowed()  # a callback failure must not break the loop
        converged, reason = is_converged(thought, graph)
        if action in ("think", "deepen"):
            # generative action: reset on real growth, else count a looped-back (corroborating) iter
            barren = 0 if info.get("new_node_ids") else barren + 1
            if not converged and barren >= _BARREN_LIMIT and i >= MIN_HISTORY_FOR_STALL:
                converged, reason = True, "exhausted"   # nothing new to add → as developed as it gets
        if converged:
            thought.stop_reason = reason
            break
    else:
        thought.stop_reason = "max_iter"

    finalize_strategy = mode.finalize_strategy if mode is not None else "compile"
    thought.final_node_id, thought.final_text = _finalize(
        thought, runtime, finalize_strategy=finalize_strategy,
    )
    # Expose the final node's confidence — for `winner` strategy this is
    # the winning option's own confidence (более meaningful header than
    # avg across all refinable nodes which dilutes with neutral think /
    # elaborate byproducts).
    final_node = runtime.graph.get_node(thought.final_node_id)
    final_confidence = (
        float(final_node.confidence)
        if final_node is not None else thought.avg_confidence
    )
    # RPE through SUBSTRATE'S BIOLOGY, без magic chem pushes.
    # Igor's paradigm correction 2026-05-18: «+0.10 это не биологически».
    # Substrate's chem dynamics уже learn через две существующие primitives:
    #   - Hebbian couplings (per-tick): successful chem co-occurrence
    #     strengthens basins → substrate naturally returns к proven state
    #     after similar query (already runs в runtime.tick).
    #   - Anti-attractor posteriors: failed state → kernel absorbed →
    #     anti-attractor pushes chem AWAY next time → substrate's drift
    #     finds different path.
    # RPE is now structural diagnostic + a switch for which mechanism to
    # invoke. No magic numbers pushing chem directly. Substrate's biology
    # IS the feedback loop.
    #
    # expected = chem[1] (5HT — substrate's current belief level)
    # RPE = final_confidence − expected + convergence_bonus (±0.05)
    #   positive → substrate exceeded its own prediction. Don't push
    #     chem — Hebbian уже укрепил the co-occurrence pattern that
    #     produced this success. Future similar query → couplings
    #     replay naturally.
    #   negative → substrate failed prediction. Absorb the chem state
    #     during failure into per-axis posteriors → anti-attractor
    #     pushes chem away from this trajectory next time. Substrate
    #     learns «эта область даёт плохой исход» структурно, не магией.
    substrate = runtime.substrate
    state = runtime.loop.state
    expected = float(state.chem[1])  # current 5HT — substrate's «belief»
    convergence_bonus = (
        0.05 if thought.stop_reason == "confidence_converged"
        else -0.05 if thought.stop_reason == "max_iter"
        else 0.0
    )
    # Multi-component reward vector — substrate's «outcome» encoded
    # как trajectory features (Igor's external LLM design):
    #   ΔClarity   = final_confidence − initial belief (5HT before task)
    #   ΔCoherence = wave_observer.coherence_R rise during task
    #   ΔEntropy   = posterior kernel entropy increase (substrate's
    #                «confusion gain» — penalty if substrate ends
    #                less concentrated than it started)
    delta_clarity = final_confidence - expected
    post_coherence = _snapshot_coherence(runtime)
    post_entropy = _snapshot_posterior_entropy(runtime)
    delta_coherence = post_coherence - pre_coherence
    delta_entropy = post_entropy - pre_entropy
    # Combine. Weights = 1 / 1 / 1 — equal priors. Substrate-tunable
    # later if data show one signal dominates.
    reward = delta_clarity + delta_coherence - delta_entropy
    rpe = reward + convergence_bonus
    # Negative RPE → anti-attractor learning. For each chem axis,
    # observe current state value — posteriors absorb it as «kernel
    # region к suppress». Anti-attractor will repel chem от this
    # trajectory next time same area of phase space is approached.
    # No magic strength — posterior's saturating kernel updates
    # (`_SATURATION_ALPHA`-derived) handle weight naturally.
    from core.state_vector import CHEM_AXES
    if rpe <= -0.05:
        for i, axis_name in enumerate(CHEM_AXES):
            post = substrate.posteriors.get(axis_name)
            if post is not None:
                try:
                    post.absorb(float(state.chem[i]))
                except Exception:
                    swallowed()
    # Behavioral-correction signal — sustained negative RPE counted.
    # Igor's anchor: «если не решил, это даёт обратную связь что нужно
    # что-то поменять». N consecutive frustrated tasks → substrate
    # emits an event for user awareness.
    if rpe <= -0.05:
        substrate.negative_rpe_streak += 1
    elif rpe > 0.05:
        substrate.negative_rpe_streak = 0
    streak = substrate.negative_rpe_streak
    if streak >= 3:
        try:
            runtime._emit_event("substrate_frustrated", {
                "streak": streak,
                "5ht": expected,
                "last_final_conf": final_confidence,
                "suggestion": (
                    "Серотонин падает — confidence ниже ожидаемого "
                    "подряд. Попробуй другой режим, уточни запрос или "
                    "дай больше контекста."
                ),
            })
        except Exception:
            swallowed()
    # Self-improvement loop — на negative RPE substrate fires one
    # introspection call asking «что бы я сделал иначе?». Reflection
    # text becomes а meta_reflection graph node; future similar queries
    # retrieve it naturally через RAG. Substrate writes its own learning
    # notes, future context gets richer без code change.
    # См. process/introspection.py для full mechanism.
    try:
        from process.introspection import maybe_reflect_on_outcome
        maybe_reflect_on_outcome(
            runtime,
            query=query,
            mode_id=mode.id if mode is not None else None,
            rpe=rpe,
            final_confidence=final_confidence,
        )
    except Exception:
        swallowed()
    return {
        "query": query,
        "mode": mode.id if mode is not None else None,
        "final_text": thought.final_text,
        "final_node_id": thought.final_node_id,
        "root_node_id": thought.root_node_id,
        "node_ids": list(thought.node_ids),
        "iterations": len(thought.history),
        "stop_reason": thought.stop_reason,
        "avg_confidence": round(thought.avg_confidence, 4),
        "final_confidence": round(final_confidence, 4),
        "rpe": round(rpe, 4),
        "expected_5ht": round(expected, 4),
        # Multi-component reward breakdown — surfaces substrate's reasoning
        # behind its «good/bad task» judgment. UI can show ΔCoherence /
        # ΔClarity / ΔEntropy separately.
        "reward_vector": {
            "delta_clarity": round(delta_clarity, 4),
            "delta_coherence": round(delta_coherence, 4),
            "delta_entropy": round(delta_entropy, 4),
            "convergence_bonus": round(convergence_bonus, 4),
        },
        "history": thought.history,
    }


def _snapshot_coherence(runtime: Any) -> float:
    """Current wave coherence (Kuramoto R on body + timewaves)."""
    try:
        hist = runtime.substrate.wave_observer._coh_history
        if hist:
            return float(hist[-1])
    except Exception:
        swallowed()
    return 0.0


def _snapshot_posterior_entropy(runtime: Any) -> float:
    """Mean inverse-confidence across chem-axis posteriors — substrate's
    «уверенность distribution». Higher value = more spread / less
    concentrated, used as ΔEntropy proxy в reward vector. Range [0, 1]."""
    try:
        from core.projections import posterior_confidence
        from core.state_vector import CHEM_AXES
        confs = [
            posterior_confidence(runtime.substrate.posteriors.get(axis))
            for axis in CHEM_AXES
        ]
        if not confs:
            return 0.0
        # Entropy proxy: 1 − mean(confidence). High concentration = low entropy.
        return float(max(0.0, min(1.0, 1.0 - (sum(confs) / len(confs)))))
    except Exception:
        return 0.0
