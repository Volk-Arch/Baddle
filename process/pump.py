"""Pump — iterative LLM elaboration через graph RAG.

V1 had pump iterative LLM elaboration over node chain. V2 mirror:
1. Take seed node (graph.get_node)
2. LLM «развей мысль» с RAG context (similar nodes)
3. Embed response → add as child node + edge 'branched_from'
4. Recurse: new node becomes seed, repeat depth times
5. Stop early на empty / too-similar response

См. ../../planning/roadmap.md § P4 Pump.
"""

from __future__ import annotations

from typing import Callable

from adapters.text import TextEncoder
from core.soul import Substrate
from core.state_vector import StateVector
from core.suppression_posterior import NEAR_SATURATED, PlateauDetector
from memory.graph import ActionGraph

from .llm_gateway import LLMGateway


def pump_node(
    graph: ActionGraph,
    encoder: TextEncoder,
    llm_gateway: LLMGateway,
    substrate: Substrate,
    state: StateVector,
    seed_node_id: int,
    depth: int | None = None,
    rag_top_k: int = 3,
    redundancy_threshold: float = NEAR_SATURATED,  # ≈ 0.95 — «near-duplicate»
    should_stop: Callable[[], bool] | None = None,
) -> list[int]:
    """Recursively elaborate seed node. Returns list of new node ids.

    `depth=None` → substrate-modulated default (high plasticity → deeper
    pump, low → shorter; per `substrate_pump_depth`). Adaptive plateau
    (PlateauDetector) + redundancy gate (NEAR_SATURATED) handle early-exit;
    `depth` is safety cap.

    `should_stop` — live LLM-budget re-check между итерациями (autonomic
    callers передают rt._llm_busy; см. scout_until_no_novelty — same
    tick-storm hole). User-initiated pump (runtime_cognition) не передаёт.
    """
    if depth is None:
        from core.projections import (
            posterior_confidence, substrate_pump_depth,
        )
        plast_conf = posterior_confidence(
            substrate.posteriors.get("plasticity"),
        )
        depth = substrate_pump_depth(plast_conf, base=15)
    current_id = seed_node_id
    new_ids: list[int] = []
    initial = graph.get_node(seed_node_id)
    if initial is None or not initial.text:
        return new_ids

    # Adaptive convergence — track novelty signal (1 − similarity к
    # graph). Plateau detector stops pump когда novelty stopped changing
    # (LLM producing nodes that cluster). `depth` retained as safety cap.
    novelty_plateau = PlateauDetector(window=3)
    for step in range(depth):
        if should_stop is not None and should_stop():
            break    # LLM-канал насытился — отдать тики физике
        current = graph.get_node(current_id)
        if current is None or not current.text:
            break

        # The chain's anchor — past the first step the prompt carried ONLY
        # the previous output, so the chain free-associated away from the
        # seed (Igor 2026-06-11: «не хватает изначального вопроса»). The
        # seed rides every iteration; «глубже» now means deeper INTO it.
        if current_id == seed_node_id:
            prompt = (
                f'Мысль: «{current.text}»\n\n'
                'Развей эту мысль глубже — одной фразой, добавь нюанс или следствие.'
            )
        else:
            prompt = (
                f'Исходная мысль: «{initial.text[:200]}»\n'
                f'Текущая ветка: «{current.text}»\n\n'
                'Развей текущую ветку глубже — одной фразой, нюанс или '
                'следствие, не теряя исходную мысль.'
            )
        try:
            response = llm_gateway.chat(
                user_message=prompt,
                substrate=substrate,
                state=state,
                graph=graph,
                text_encoder=encoder,
                rag_top_k=rag_top_k,
            )
        except Exception:
            break
        response = response.strip()
        if not response:
            break

        # Redundancy gate — stop immediately if the substrate ALREADY holds this. «Held» is a trace in
        # ANY memory organ: the store's nearest row OR belief_core recognising the elaboration as a known
        # concept — recognised if EITHER (max), so the wave can only make the gate MORE sensitive as it
        # crystallises (вес к S1). `familiarity`, not `related` (which fires on strangers).
        new_emb = encoder.encode(response)
        similar = graph.retrieve_similar(new_emb, top_k=1, min_similarity=0.0)
        recognised = similar[0][1] if similar else 0.0
        _bc = getattr(substrate, "belief_core", None)
        if _bc is not None:
            recognised = max(recognised, float(_bc.familiarity(new_emb)))
        if recognised > redundancy_threshold:
            break

        # Adaptive plateau — stop early if novelty stopped changing
        # (LLM producing predictable variation, не genuine elaboration).
        novelty = 1.0 - recognised
        novelty_plateau.observe(novelty)
        if novelty_plateau.plateau():
            break

        new_id = encoder.to_graph_node(
            graph, response,
            node_type="pump_thought",
            topic="pump",
            extras={
                "seed_node_id": seed_node_id,
                "pump_step": step,
                "parent_id": current_id,
            },
        )
        # Prompt inspector — the pump card's «промпт» button.
        llm_gateway.map_prompt_to_node(new_id)
        graph.add_edge(current_id, new_id, "branched_from")
        new_ids.append(new_id)
        current_id = new_id

    return new_ids

