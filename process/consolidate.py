"""Collapse / consolidate — cluster similar nodes + LLM synthesize + archive.

V1 night cycle clustered similar nodes → synthetic single. V2 mirror:
1. Pairwise cosine clustering (threshold-gated)
2. LLM summarizes each cluster
3. Add synthetic node type='consolidated' с cluster extras
4. Mark cluster members scope='archived' (preserves IDs для edge integrity)

См. ../../planning/roadmap.md § P5.
"""

from __future__ import annotations

import numpy as np

from adapters.text import TextEncoder
from core.soul import Substrate
from core.state_vector import StateVector
from core.suppression_posterior import MOSTLY_SATURATED
from memory.graph import ActionGraph, cosine_similarity

from .llm_gateway import LLMGateway


def find_clusters(
    graph: ActionGraph,
    threshold: float = MOSTLY_SATURATED,  # ≈ 0.87 — «near-duplicate»
    min_cluster_size: int = 2,
) -> list[list[int]]:
    """Pairwise cosine clustering. Returns list of node_id clusters."""
    candidates = [
        n for n in graph.nodes
        if n.scope == "graph" and n.embedding is not None
    ]
    if len(candidates) < min_cluster_size:
        return []

    visited: set[int] = set()
    clusters: list[list[int]] = []
    for i, n_i in enumerate(candidates):
        if n_i.id in visited:
            continue
        emb_i = np.asarray(n_i.embedding, dtype=float)
        cluster = [n_i.id]
        for j in range(i + 1, len(candidates)):
            n_j = candidates[j]
            if n_j.id in visited:
                continue
            emb_j = np.asarray(n_j.embedding, dtype=float)
            if cosine_similarity(emb_i, emb_j) >= threshold:
                cluster.append(n_j.id)
        if len(cluster) >= min_cluster_size:
            for nid in cluster:
                visited.add(nid)
            clusters.append(cluster)
    return clusters


def collapse_until_no_more_clusters(
    graph: ActionGraph,
    encoder: TextEncoder,
    llm_gateway: LLMGateway,
    substrate: Substrate,
    state: StateVector,
    threshold: float = MOSTLY_SATURATED,  # ≈ 0.87 — «near-duplicate»
    min_cluster_size: int = 2,
    max_iterations: int = 10,
) -> list[int]:
    """V1-style convergence: iterate collapse() while clusters still form.

    Каждый pass condenses similar nodes; новые synthetic nodes могут themselves
    cluster с других существующих. Stops после max_iterations или когда
    find_clusters returns empty list. Returns all new synth ids across passes.
    """
    all_new: list[int] = []
    for _ in range(max_iterations):
        new_ids = collapse(
            graph, encoder, llm_gateway, substrate, state,
            threshold=threshold, min_cluster_size=min_cluster_size,
        )
        if not new_ids:
            break
        all_new.extend(new_ids)
    return all_new


def collapse(
    graph: ActionGraph,
    encoder: TextEncoder,
    llm_gateway: LLMGateway,
    substrate: Substrate,
    state: StateVector,
    threshold: float = MOSTLY_SATURATED,  # ≈ 0.87 — «near-duplicate»
    min_cluster_size: int = 2,
) -> list[int]:
    """Cluster similar nodes → LLM synthesize → archive cluster.

    Returns list of synthetic node ids created. Original cluster members
    marked scope='archived' (preserves indices для edge integrity).
    """
    clusters = find_clusters(graph, threshold, min_cluster_size)
    new_ids: list[int] = []
    for cluster in clusters:
        texts = [
            graph.get_node(nid).text
            for nid in cluster
            if graph.get_node(nid) and graph.get_node(nid).text
        ]
        if not texts:
            continue
        prompt = (
            "Эти мысли близки по смыслу:\n"
            + "\n".join(f"- {t}" for t in texts)
            + "\n\nСоздай одну ёмкую формулировку которая обобщает их. Одной фразой."
        )
        try:
            response = llm_gateway.chat(
                user_message=prompt,
                substrate=substrate, state=state,
                graph=None, text_encoder=None,
            )
        except Exception:
            continue
        response = response.strip()
        if not response:
            continue

        synth_id = encoder.to_graph_node(
            graph, response,
            node_type="consolidated",
            topic="consolidation",
            extras={
                "cluster_ids": list(cluster),
                "cluster_size": len(cluster),
            },
        )
        # Mark cluster members archived (preserves indices)
        for nid in cluster:
            node = graph.get_node(nid)
            if node is not None:
                node.scope = "archived"
        new_ids.append(synth_id)
    return new_ids
