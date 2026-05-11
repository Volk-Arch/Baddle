"""Scout — inverse retrieve_similar + novelty gate + LLM probe.

V1 had sample_in_embedding_space + LLM gen. V2 mirror:
1. Pick recent graph node как seed
2. LLM probe «related but different» thought
3. Encode response, check novelty (1 - cosine к closest existing)
4. Add к graph if novelty > threshold

См. ../../planning/roadmap.md § V1 features port queue P3.
"""

from __future__ import annotations

import random
from typing import Optional

from adapters.text import TextEncoder
from core.soul import Substrate
from core.state_vector import StateVector
from memory.graph import ActionGraph

from .llm_gateway import LLMGateway


def scout_until_no_novelty(
    graph: ActionGraph,
    encoder: TextEncoder,
    llm_gateway: LLMGateway,
    substrate: Substrate,
    state: StateVector,
    novelty_threshold: float = 0.4,
    max_iterations: int = 15,
    max_consecutive_fail: int = 3,
    seed_pool_size: int = 20,
    rng: random.Random | None = None,
) -> list[int]:
    """V1-style convergence: repeatedly call scout() until LLM saturates.

    Stops после `max_consecutive_fail` consecutive iterations с no novelty
    OR `max_iterations` reached. Каждый successful scout adds к pool,
    making subsequent attempts richer. Returns list of new node ids.
    """
    new_ids: list[int] = []
    consecutive_fail = 0
    for _ in range(max_iterations):
        nid = scout(
            graph, encoder, llm_gateway, substrate, state,
            novelty_threshold=novelty_threshold,
            n_attempts=1,  # single inner try per iteration
            seed_pool_size=seed_pool_size, rng=rng,
        )
        if nid is None:
            consecutive_fail += 1
            if consecutive_fail >= max_consecutive_fail:
                break
        else:
            consecutive_fail = 0
            new_ids.append(nid)
    return new_ids


def scout(
    graph: ActionGraph,
    encoder: TextEncoder,
    llm_gateway: LLMGateway,
    substrate: Substrate,
    state: StateVector,
    novelty_threshold: float = 0.4,
    n_attempts: int = 3,
    seed_pool_size: int = 20,
    rng: random.Random | None = None,
) -> Optional[int]:
    """Generate adjacent thought, add к graph if novel enough.

    Args:
        novelty_threshold: 1 - cosine к closest existing > threshold
        n_attempts: retry attempts если LLM produces non-novel
        seed_pool_size: last N nodes from which seed picked

    Returns new node_id или None.
    """
    rng = rng or random.Random()
    candidates = [
        n for n in graph.nodes
        if n.scope != "deleted" and n.embedding is not None and n.text
    ]
    if not candidates:
        return None

    pool = candidates[-seed_pool_size:]
    for _ in range(n_attempts):
        seed = rng.choice(pool)
        prompt = (
            f'Мысль связана с: «{seed.text}»\n\n'
            'Выдай другую мысль которая может возникнуть в этом контексте — '
            'связанную, но в новом направлении. Одной фразой.'
        )
        try:
            response = llm_gateway.chat(
                user_message=prompt,
                substrate=substrate,
                state=state,
                graph=None,
                text_encoder=None,
            )
        except Exception:
            continue
        response = response.strip()
        if not response:
            continue

        new_emb = encoder.encode(response)
        similar = graph.retrieve_similar(new_emb, top_k=1, min_similarity=0.0)
        closest_sim = similar[0][1] if similar else 0.0
        novelty = 1.0 - closest_sim
        if novelty >= novelty_threshold:
            return encoder.to_graph_node(
                graph, response,
                node_type="scout_seed",
                topic="scout",
                extras={
                    "seed_node_id": seed.id,
                    "novelty": round(novelty, 3),
                },
            )
    return None
