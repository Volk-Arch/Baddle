"""Thought tools — LLM primitives that evolve graph nodes.

The toolbox for the Phase 3b Cognitive Engine's convergence loop. Each tool
is a single (or small fixed number of) LLM call(s) that mutates the
ActionGraph:

  - rephrase  — same meaning, different surface form (kills false proximity)
  - elaborate — deepen one node into N child sub-thoughts (nuance/следствие)
  - think     — N lateral sibling thoughts «in the spirit of» the seed
  - smartdc   — dialectic: thesis / antithesis / synthesis + Bayesian-weighted
                update of the hypothesis confidence («истина посередине»)

Ported from V1's tool suite (llm/ + process/) — см. planning/v3-merger-plan.md
§ Phase 3a item 9 and memory project_onn_llm_cognitive_engine_20260514.md.

Litmus (feedback_v2_anti_bloat): functions, not a class hierarchy. Each tool
composes existing primitives — llm_gateway.chat, encoder.to_graph_node,
graph.add_edge, graph.bayes_update. Signature order matches scout / pump:
(graph, encoder, llm_gateway, substrate, state, ...).

These are MANUAL tools — callers (Cognitive Engine, endpoints) gate on
_llm_active() explicitly. No internal autonomic gate; LLM-call failures are
swallowed so a tool degrades to a no-op rather than breaking the caller.
"""

from __future__ import annotations

import numpy as np

from adapters.text import TextEncoder
from core.soul import Substrate
from core.state_vector import StateVector
from memory.graph import ActionGraph, cosine_similarity

from .llm_gateway import LLMGateway


def _parse_lines(raw: str, min_len: int = 8, max_n: int = 5) -> list[str]:
    """Split an LLM multi-line response into clean idea strings.

    Strips list markers / numbering / surrounding quotes, drops lines
    shorter than `min_len`, returns at most `max_n`. Ported from V1
    parse_lines_clean — LLMs are inconsistent about list formatting.
    """
    out: list[str] = []
    for line in str(raw).splitlines():
        s = line.strip()
        # strip leading list markers (digits, ., ), -, *, bullets, quotes)
        s = s.lstrip("0123456789.)-*•—–• \t\"'«»")
        s = s.strip(" \t\"'«»")
        if len(s) >= min_len:
            out.append(s)
        if len(out) >= max_n:
            break
    return out


def rephrase(
    graph: ActionGraph,
    encoder: TextEncoder,
    llm_gateway: LLMGateway,
    substrate: Substrate,
    state: StateVector,
    node_id: int,
) -> int | None:
    """Rephrase a node's text — same meaning, different surface form.

    Removes false semantic proximity: when two nodes sit close in embedding
    space by accident of phrasing rather than meaning, rephrasing one
    disambiguates them. Mutates the node in place (text + embedding); the
    prior text is appended to extras['rephrase_history'].

    Returns the node id, or None if the node is missing / the LLM call fails.
    """
    node = graph.get_node(node_id)
    if node is None or node.scope == "deleted" or not node.text:
        return None
    prompt = (
        f'Мысль: «{node.text}»\n\n'
        'Перефразируй её другими словами — тот же смысл, другая формулировка. '
        'Одной фразой, без пояснений.'
    )
    try:
        response = llm_gateway.chat(
            user_message=prompt, substrate=substrate, state=state,
            graph=None, text_encoder=None,
        ).strip()
    except Exception:
        return None
    if not response:
        return None
    node.extras.setdefault("rephrase_history", []).append(node.text)
    node.text = response
    try:
        node.embedding = list(encoder.encode(response))
    except Exception:
        pass  # text updated even if re-embedding fails — caller can re-encode
    return node_id


def elaborate(
    graph: ActionGraph,
    encoder: TextEncoder,
    llm_gateway: LLMGateway,
    substrate: Substrate,
    state: StateVector,
    node_id: int,
    n: int = 2,
) -> list[int]:
    """Deepen one node into N child sub-thoughts (nuance / consequence).

    Single-step deepening — contrast with pump_node, which recurses to a
    depth. Each elaboration becomes an `elaboration` node linked
    `branched_from` the seed. Returns the new node ids (possibly empty).
    """
    node = graph.get_node(node_id)
    if node is None or node.scope == "deleted" or not node.text:
        return []
    prompt = (
        f'Мысль: «{node.text}»\n\n'
        f'Углуби её — дай {n} конкретных развития: нюанс, следствие или пример. '
        'Каждое с новой строки, одной фразой.'
    )
    try:
        response = llm_gateway.chat(
            user_message=prompt, substrate=substrate, state=state,
            graph=None, text_encoder=None,
        )
    except Exception:
        return []
    new_ids: list[int] = []
    for line in _parse_lines(response, max_n=n):
        new_id = encoder.to_graph_node(
            graph, line, node_type="elaboration",
            topic=node.topic or "elaborate",
            extras={"seed_node_id": node_id},
        )
        graph.add_edge(node_id, new_id, "branched_from")
        new_ids.append(new_id)
    return new_ids


def think(
    graph: ActionGraph,
    encoder: TextEncoder,
    llm_gateway: LLMGateway,
    substrate: Substrate,
    state: StateVector,
    node_id: int,
    n: int = 3,
) -> list[int]:
    """Generate N lateral sibling thoughts «in the spirit of» the seed node.

    Unlike scout («related but DIFFERENT», novelty-gated) and elaborate
    («deeper»), think produces several SIMILAR siblings — lateral variation
    around the same idea. Each becomes a `thought` node linked
    `branched_from` the seed. Returns the new node ids.
    """
    node = graph.get_node(node_id)
    if node is None or node.scope == "deleted" or not node.text:
        return []
    prompt = (
        f'Мысль: «{node.text}»\n\n'
        f'Сгенерируй {n} похожих мыслей в том же духе — близких, но каждая своя. '
        'Каждая с новой строки, одной короткой фразой (макс 15 слов).'
    )
    try:
        response = llm_gateway.chat(
            user_message=prompt, substrate=substrate, state=state,
            graph=None, text_encoder=None,
        )
    except Exception:
        return []
    new_ids: list[int] = []
    for line in _parse_lines(response, max_n=n):
        new_id = encoder.to_graph_node(
            graph, line, node_type="thought",
            topic=node.topic or "think",
            extras={"seed_node_id": node_id, "via": "think"},
        )
        graph.add_edge(node_id, new_id, "branched_from")
        new_ids.append(new_id)
    return new_ids


def smartdc(
    graph: ActionGraph,
    encoder: TextEncoder,
    llm_gateway: LLMGateway,
    substrate: Substrate,
    state: StateVector,
    node_id: int,
) -> dict | None:
    """Dialectic synthesis — thesis / antithesis / synthesis around a node.

    Runs three LLM calls (argument FOR, argument AGAINST, balanced SYNTHESIS
    — «истина посередине»), materialises each as a graph node (thesis
    `supports` / antithesis `contradicts` / synthesis `branched_from` the
    hypothesis), then applies a Bayesian-weighted update to the hypothesis
    confidence: whichever pole the synthesis embedding leans toward decides
    whether the hypothesis is reinforced or weakened.

    V1 used a crude response-length proxy for pole strength; V2 uses the
    substrate's own semantic space (synthesis-к-pole cosine similarity).

    Returns {thesis_id, antithesis_id, synthesis_id, leaning} — ids may be
    None if a pole's LLM call returned empty; leaning ∈ {for, against,
    neutral}. Returns None only if the node is missing or every call failed.
    """
    node = graph.get_node(node_id)
    if node is None or node.scope == "deleted" or not node.text:
        return None
    hypothesis = node.text

    def _ask(instruction: str) -> str:
        try:
            return llm_gateway.chat(
                user_message=f'Гипотеза: «{hypothesis}»\n\n{instruction}',
                substrate=substrate, state=state,
                graph=None, text_encoder=None,
            ).strip()
        except Exception:
            return ""

    thesis = _ask('Аргумент ЗА — почему гипотеза верна. Одной фразой.')
    antithesis = _ask('Аргумент ПРОТИВ — почему гипотеза неверна. Одной фразой.')
    synthesis = _ask(
        'Синтез — взвешенный вывод, истина посередине между ЗА и ПРОТИВ. '
        'Одной фразой.'
    )
    if not (thesis or antithesis or synthesis):
        return None

    result: dict = {
        "thesis_id": None, "antithesis_id": None,
        "synthesis_id": None, "leaning": "neutral",
    }
    if thesis:
        tid = encoder.to_graph_node(
            graph, thesis, node_type="thesis",
            topic=node.topic or "smartdc",
            extras={"hypothesis_id": node_id},
        )
        graph.add_edge(node_id, tid, "supports")
        result["thesis_id"] = tid
    if antithesis:
        aid = encoder.to_graph_node(
            graph, antithesis, node_type="antithesis",
            topic=node.topic or "smartdc",
            extras={"hypothesis_id": node_id},
        )
        graph.add_edge(node_id, aid, "contradicts")
        result["antithesis_id"] = aid
    if synthesis:
        sid = encoder.to_graph_node(
            graph, synthesis, node_type="synthesis",
            topic=node.topic or "smartdc",
            extras={"hypothesis_id": node_id},
        )
        graph.add_edge(node_id, sid, "branched_from")
        result["synthesis_id"] = sid

    # Bayesian-weighted update — which pole does the synthesis lean toward?
    # Embedding proximity of synthesis к thesis vs antithesis. Reuses the
    # embeddings to_graph_node already stored — no extra encode calls.
    t_node = (
        graph.get_node(result["thesis_id"])
        if result["thesis_id"] is not None else None
    )
    a_node = (
        graph.get_node(result["antithesis_id"])
        if result["antithesis_id"] is not None else None
    )
    s_node = (
        graph.get_node(result["synthesis_id"])
        if result["synthesis_id"] is not None else None
    )
    if (
        t_node is not None and a_node is not None and s_node is not None
        and t_node.embedding is not None and a_node.embedding is not None
        and s_node.embedding is not None
    ):
        s_emb = np.asarray(s_node.embedding, dtype=float)
        t_sim = cosine_similarity(s_emb, np.asarray(t_node.embedding, dtype=float))
        a_sim = cosine_similarity(s_emb, np.asarray(a_node.embedding, dtype=float))
        if t_sim > a_sim + 0.05:
            graph.bayes_update(node_id, supports=True, strength=1.0)
            result["leaning"] = "for"
        elif a_sim > t_sim + 0.05:
            graph.bayes_update(node_id, supports=False, strength=1.0)
            result["leaning"] = "against"
        # else: balanced — no update, leaning stays "neutral"
    return result
