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

import numpy as np

from adapters.text import TextEncoder
from core.soul import Substrate
from core.state_vector import StateVector
from core.suppression_posterior import (
    HALF_SATURATED, NEAR_SATURATED, PlateauDetector,
)
from memory.graph import ActionGraph, cosine_similarity

from .llm_gateway import LLMGateway
from .thought_tools import parse_lines, smartdc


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

        # Redundancy gate — stop immediately if LLM repeats себя.
        new_emb = encoder.encode(response)
        similar = graph.retrieve_similar(new_emb, top_k=1, min_similarity=0.0)
        if similar and similar[0][1] > redundancy_threshold:
            break

        # Adaptive plateau — stop early if novelty stopped changing
        # (LLM producing predictable variation, не genuine elaboration).
        novelty = 1.0 - (similar[0][1] if similar else 0.0)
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
        graph.add_edge(current_id, new_id, "branched_from")
        new_ids.append(new_id)
        current_id = new_id

    return new_ids


# ── Multi-node pump — hidden axis between two ideas ──────────────────────


def _expand_cloud(
    node_text: str,
    llm_gateway: LLMGateway,
    substrate: Substrate,
    state: StateVector,
    n: int = 4,
    existing: list[str] | None = None,
) -> list[str]:
    """One LLM call → up to `n` short associations around `node_text`.

    `existing` (prior associations) is fed back so a later iteration asks
    for genuinely new ones rather than re-deriving the same cloud.
    """
    avoid = ""
    if existing:
        avoid = (
            "\nУже есть (не повторяй, дай ДРУГИЕ):\n"
            + "\n".join(f"- {t}" for t in existing[-6:])
        )
    prompt = (
        f'Мысль: «{node_text}»\n\n'
        f'Дай {n} коротких ассоциаций — смежные понятия, аспекты, следствия. '
        f'Каждая с новой строки, одной фразой.{avoid}'
    )
    try:
        response = llm_gateway.chat(
            user_message=prompt, substrate=substrate, state=state,
            graph=None, text_encoder=None,
        )
    except Exception:
        return []
    return parse_lines(response, min_len=5, max_n=n)


def _discover_bridges(
    text_a: str,
    cloud_a: list[str],
    text_b: str,
    cloud_b: list[str],
    n_bridges: int,
    existing_bridges: list[str],
    llm_gateway: LLMGateway,
    substrate: Substrate,
    state: StateVector,
) -> list[str]:
    """One LLM call → up to `n_bridges` hidden axes connecting two clouds.

    `existing_bridges` is fed back so a later iteration finds DIFFERENT
    axes rather than repeating earlier ones.
    """
    cloud_a_str = "\n".join(f"- {t}" for t in cloud_a)
    cloud_b_str = "\n".join(f"- {t}" for t in cloud_b)
    avoid = ""
    if existing_bridges:
        avoid = (
            "\nУже найдены оси (НЕ повторяй, ищи ДРУГИЕ):\n"
            + "\n".join(f"- {b}" for b in existing_bridges)
        )
    prompt = (
        f'Идея A: «{text_a}»\nКонтекст A:\n{cloud_a_str}\n\n'
        f'Идея B: «{text_b}»\nКонтекст B:\n{cloud_b_str}{avoid}\n\n'
        f'Найди {n_bridges} РАЗНЫХ скрытых оси (измерения), которые связывают '
        'эти две идеи — оси, на которых ОБЕ идеи оказываются точками. '
        'Не пересказывай контексты. Каждая ось с новой строки, одной фразой.'
    )
    try:
        response = llm_gateway.chat(
            user_message=prompt, substrate=substrate, state=state,
            graph=None, text_encoder=None,
        )
    except Exception:
        return []
    return parse_lines(response, min_len=5, max_n=n_bridges)


def _bridge_quality_factors(dc: dict | None) -> tuple[float, float]:
    """V1 pump quality factors from a smartdc result → (balance, depth).

    balance — `lean` ≈ 0 means a genuine debate (→ 1.0); a one-sided bridge
              collapses к 0. depth — low thesis↔antithesis `tension` means
              the poles sit far apart = deep disagreement (→ 1.0); near-
              identical poles → 0. Per V1 _compute_bridge_quality.
    """
    if not dc:
        return 0.0, 0.0
    lean = abs(float(dc.get("lean", 0.0)))
    tension = float(dc.get("tension", 0.5))
    balance = 1.0 - min(1.0, lean * 5.0)
    depth = 1.0 - max(0.0, tension - 0.5) * 2.0
    return max(0.0, balance), max(0.0, depth)


def pump_bridge(
    graph: ActionGraph,
    encoder: TextEncoder,
    llm_gateway: LLMGateway,
    substrate: Substrate,
    state: StateVector,
    node_a_id: int,
    node_b_id: int,
    cloud_size: int = 4,
    n_bridges: int = 3,
    verify: bool = True,
    max_iterations: int = 1,
    quality_threshold: float = HALF_SATURATED,  # midpoint — «above-average quality»
    min_good_bridges: int = 3,
) -> dict:
    """Find the hidden axis (axes) between two graph nodes.

    Not embedding similarity — generative abstraction («immune system» +
    «corporate bankruptcy» → «adaptability vs rigidity under threat»).

    Per iteration: expand each node into an association cloud (one LLM call
    each, prior associations fed back), ask the LLM for `n_bridges` hidden
    axes on which BOTH ideas are points, materialise each as a `bridge`
    node linked `bridge_for` к both A and B, and score it:

      relevance = min(sim к idea A, sim к idea B) — does the bridge actually
                  connect both ORIGINAL ideas (not their averaged clouds)?
      verify=True  → run smartdc on the bridge node, then
                  quality = relevance × balance × depth — balance: a genuine
                  50/50 debate; depth: poles far apart (V1's bridge-quality
                  intent, см. _bridge_quality_factors)
      verify=False → quality = relevance (cheap, embedding-only)

    Iterations accumulate + dedup bridges and stop early once
    `min_good_bridges` exceed `quality_threshold`. Per V1 process.pump.pump
    — но lighter: batched cloud calls (1 vs V1's 5/node) and a 3-call
    smartdc (vs V1's 4-call verify). `verify=False` / `max_iterations=1`
    give a fast path for the Cognitive Engine.

    Returns {bridge_ids, bridges, cloud_a, cloud_b, iterations} — `bridges`
    sorted by quality desc, each {node_id, text, sim_to_a, sim_to_b,
    relevance, verified, quality, (+lean, tension, balance, depth, smartdc
    when verified)} — or {error: ..., cloud_a?, cloud_b?} on an invalid
    node / no bridges found.
    """
    node_a = graph.get_node(node_a_id)
    node_b = graph.get_node(node_b_id)
    if node_a is None or node_a.scope == "deleted" or not node_a.text:
        return {"error": "invalid node_a"}
    if node_b is None or node_b.scope == "deleted" or not node_b.text:
        return {"error": "invalid node_b"}

    cloud_a: list[str] = [node_a.text]
    cloud_b: list[str] = [node_b.text]
    all_bridges: list[dict] = []
    seen: set[str] = set()
    iterations = 0

    for iterations in range(1, max(1, max_iterations) + 1):
        # 1. Cloud expansion — one LLM call per node (prior cloud fed back)
        cloud_a += _expand_cloud(
            node_a.text, llm_gateway, substrate, state,
            n=cloud_size, existing=cloud_a[1:],
        )
        cloud_b += _expand_cloud(
            node_b.text, llm_gateway, substrate, state,
            n=cloud_size, existing=cloud_b[1:],
        )

        # 2. Bridge discovery — one LLM call (already-found axes fed back)
        bridge_texts = _discover_bridges(
            node_a.text, cloud_a, node_b.text, cloud_b, n_bridges,
            [b["text"] for b in all_bridges],
            llm_gateway, substrate, state,
        )
        if not bridge_texts:
            continue

        # 3. Materialise + score each new bridge.
        # Relevance against the ORIGINAL ideas A/B — not the association-cloud
        # centroid. A scattered cloud's mean is a phantom point in empty space,
        # so a bridge hugging it scored high while sitting far from every actual
        # node (probed: phantom-bridge 0.69 vs node-bridge 0.19). The bridge
        # must connect the seeds themselves — «оси, на которых ОБЕ ИДЕИ — точки».
        seed_a = (np.asarray(node_a.embedding, dtype=float)
                  if node_a.embedding is not None else None)
        seed_b = (np.asarray(node_b.embedding, dtype=float)
                  if node_b.embedding is not None else None)
        for bridge_text in bridge_texts:
            norm = bridge_text.strip().lower()
            if norm in seen:
                continue
            seen.add(norm)
            bid = encoder.to_graph_node(
                graph, bridge_text, node_type="bridge", topic="pump_bridge",
                extras={"node_a_id": node_a_id, "node_b_id": node_b_id},
            )
            graph.add_edge(bid, node_a_id, "bridge_for")
            graph.add_edge(bid, node_b_id, "bridge_for")
            b_node = graph.get_node(bid)
            sim_a = sim_b = 0.0
            if b_node is not None and b_node.embedding is not None:
                b_emb = np.asarray(b_node.embedding, dtype=float)
                if seed_a is not None:
                    sim_a = cosine_similarity(b_emb, seed_a)
                if seed_b is not None:
                    sim_b = cosine_similarity(b_emb, seed_b)
            relevance = min(sim_a, sim_b)
            entry: dict = {
                "node_id": bid,
                "text": bridge_text,
                "sim_to_a": round(sim_a, 3),
                "sim_to_b": round(sim_b, 3),
                "relevance": round(relevance, 3),
            }
            if verify:
                dc = smartdc(
                    graph, encoder, llm_gateway, substrate, state, bid,
                )
                balance, depth = _bridge_quality_factors(dc)
                entry["verified"] = True
                entry["lean"] = (dc or {}).get("lean", 0.0)
                entry["tension"] = (dc or {}).get("tension", 0.0)
                entry["balance"] = round(balance, 3)
                entry["depth"] = round(depth, 3)
                entry["quality"] = round(relevance * balance * depth, 3)
                entry["smartdc"] = dc
            else:
                entry["verified"] = False
                entry["quality"] = round(relevance, 3)
            all_bridges.append(entry)

        # 4. Stop early once enough good bridges have accumulated
        all_bridges.sort(key=lambda b: b["quality"], reverse=True)
        good = sum(
            1 for b in all_bridges if b["quality"] > quality_threshold
        )
        if good >= min_good_bridges:
            break

    if not all_bridges:
        return {"error": "no bridges found",
                "cloud_a": cloud_a, "cloud_b": cloud_b}
    return {
        "bridge_ids": [b["node_id"] for b in all_bridges],
        "bridges": all_bridges,
        "cloud_a": cloud_a,
        "cloud_b": cloud_b,
        "iterations": iterations,
    }
