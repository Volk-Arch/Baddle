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

from adapters.text import TextEncoder
from core.soul import Substrate
from core.state_vector import StateVector
from memory.graph import ActionGraph

from .llm_gateway import LLMGateway


def pump_node(
    graph: ActionGraph,
    encoder: TextEncoder,
    llm_gateway: LLMGateway,
    substrate: Substrate,
    state: StateVector,
    seed_node_id: int,
    depth: int = 15,
    rag_top_k: int = 3,
    redundancy_threshold: float = 0.95,
) -> list[int]:
    """Recursively elaborate seed node. Returns list of new node ids.

    Default depth 15 + internal redundancy gate (similarity > 0.95 → stop)
    = V1-style convergence: continues until LLM repeats itself OR hits cap.
    """
    current_id = seed_node_id
    new_ids: list[int] = []
    initial = graph.get_node(seed_node_id)
    if initial is None or not initial.text:
        return new_ids

    for step in range(depth):
        current = graph.get_node(current_id)
        if current is None or not current.text:
            break

        prompt = (
            f'Мысль: «{current.text}»\n\n'
            'Развей эту мысль глубже — одной фразой, добавь нюанс или следствие.'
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

        # Redundancy gate — stop if LLM repeats себя
        new_emb = encoder.encode(response)
        similar = graph.retrieve_similar(new_emb, top_k=1, min_similarity=0.0)
        if similar and similar[0][1] > redundancy_threshold:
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
        graph.add_edge(current_id, new_id, "branched_from")
        new_ids.append(new_id)
        current_id = new_id

    return new_ids
