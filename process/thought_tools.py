"""Thought tools — LLM primitives that evolve graph nodes.

The toolbox for the Phase 3b Cognitive Engine's convergence loop. Each tool
is a single (or small fixed number of) LLM call(s) that mutates the
ActionGraph:

  - rephrase  — same meaning, different surface form (kills false proximity)
  - elaborate — deepen one node into N child sub-thoughts (nuance/следствие)
  - think     — N lateral sibling thoughts «in the spirit of» the seed
  - smartdc   — dialectic: thesis / antithesis / synthesis + Bayesian-weighted
                update of the hypothesis confidence («истина посередине»)

Ported from V1's tool suite (llm/ + process/) — см. V3 merger plan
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
from core.suppression_posterior import _SATURATION_ALPHA
from memory.graph import ActionGraph, cosine_similarity

from .llm_gateway import LLMGateway


# `smartdc` Bayes-update calibration (paradigm-clean от saturation math).
# Soft scaling so balanced syntheses still nudge confidence — was hard
# `lean > 0.05 → strength = 1.0` gate that froze the cognitive_engine
# loop on Qwen-style balanced output.
_STDC_LEAN_FLOOR = _SATURATION_ALPHA / 4.0     # ≈ 0.008 — embedding noise
_STDC_LEAN_SATURATION = _SATURATION_ALPHA * 6.0  # ≈ 0.20 — clear lean

# Pole-strength calibration — DIRECTION of the belief update comes from how each
# pole resonates with the substrate's OWN belief-weighted memory (Σ sim×belief),
# not from the synthesis arbiter. A pole echoing confident knowledge is the
# stronger evidence. FLOOR — below this the substrate has no resonant prior to
# judge by (falls back to the synthesis lean). SATURATION — a clear knowledge
# differential. MIN_SIM — a neighbour must actually be on-topic to count.
_POLE_MIN_SIM = 0.5
_POLE_RESONANCE_FLOOR = 0.1
_POLE_RESONANCE_SATURATION = 1.5


def parse_lines(raw: str, min_len: int = 8, max_n: int = 5) -> list[str]:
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


def _origin_line(origin: "str | None", node_text: str) -> str:
    """«Изначальный вопрос» anchor for exploration prompts (Igor 2026-06-11:
    «в каждом запросе при исследовании не хватает изначального вопроса»).
    Deep in a chain each step saw ONLY the previous step's text and
    free-associated away from what the work was about — strange similes by
    construction. One line carries WHERE the chain started. Silent when
    absent or when the node IS the origin (no double-say)."""
    o = (origin or "").strip()
    if not o or o == (node_text or "").strip():
        return ""
    return f'Изначальный вопрос/тема: «{o[:200]}»\n'


def rephrase(
    graph: ActionGraph,
    encoder: TextEncoder,
    llm_gateway: LLMGateway,
    substrate: Substrate,
    state: StateVector,
    node_id: int,
    origin: "str | None" = None,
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
        f'{_origin_line(origin, node.text)}'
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


# Generation dup line — a candidate this close to an EXISTING node is redundant
# (re-derivation), not a distinct lateral angle. Probe (2026-06-02, 87-node graph):
# distinct sibling angles cap at sim ~0.71 (p90), true redundancy ≥0.8 — a clean valley.
# Sits ABOVE the substrate's measured distinct-angle ceiling, a structural reference like
# HALF/MOSTLY_SATURATED (not a tuned floor). _MAX_GEN_STEPS bounds LLM calls; exhaustion
# (a dup) usually stops the round well before it.
_DUP_SIM = 0.8
_MAX_GEN_STEPS = 6


def _generate_until_dup(
    graph: ActionGraph,
    encoder: TextEncoder,
    llm_gateway: LLMGateway,
    substrate: Substrate,
    state: StateVector,
    node_id: int,
    kind: str,
    instruction: str,
    origin: "str | None" = None,
) -> list[int]:
    """Spreading-activation generation — ONE association at a time. A genuinely-new
    candidate (nearest existing node < `_DUP_SIM`) becomes a node and the round continues;
    a near-dup MERGES — bumps the matched node's Beta evidence (independent re-derivation =
    corroboration → the node settles; see the graph confidence-lifecycle) — and ENDS the
    round (the thought has looped back = exhausted). Depth EMERGES (as many distinct angles
    as exist), replacing the fixed `n` / `substrate_n_variants` count and the post-hoc
    near-duplicate collapse. Returns the new node ids."""
    node = graph.get_node(node_id)
    if node is None or node.scope == "deleted" or not node.text:
        return []
    new_ids: list[int] = []
    seen: list[str] = []
    for _ in range(_MAX_GEN_STEPS):
        said = "; ".join(f"«{s}»" for s in seen) if seen else "—"
        prompt = (
            f'{_origin_line(origin, node.text)}'
            f'Мысль: «{node.text}»\nУже сказано: {said}\n\n{instruction} '
            'Одной короткой фразой. Если нового добавить нечего — повтори любую из уже сказанных.'
        )
        try:
            raw = llm_gateway.chat(
                user_message=prompt, substrate=substrate, state=state,
                graph=None, text_encoder=None,
            )
        except Exception:
            break
        lines = parse_lines(raw, max_n=1)
        if not lines:
            break
        line = lines[0]
        try:
            emb = encoder.encode(line)
        except Exception:
            break
        # Nearest EXISTING node (graph incl. this round's just-added + the seed). An
        # outlier-high match = the substrate re-derived something it already holds.
        hits = graph.retrieve_similar(emb, top_k=1, min_similarity=0.0)
        near_id, near = (int(hits[0][0]), float(hits[0][1])) if hits else (None, 0.0)
        if near_id is not None and near >= _DUP_SIM:
            graph.bayes_update(near_id, supports=True, strength=1.0)  # corroborate
            break  # looped back → exhausted
        nid = encoder.to_graph_node(
            graph, line, node_type=kind, topic=node.topic or kind,
            extras={"seed_node_id": node_id, "via": kind},
        )
        graph.add_edge(node_id, nid, "branched_from")
        new_ids.append(nid)
        seen.append(line)
    return new_ids


def elaborate(
    graph: ActionGraph,
    encoder: TextEncoder,
    llm_gateway: LLMGateway,
    substrate: Substrate,
    state: StateVector,
    node_id: int,
    n: int | None = None,
    origin: "str | None" = None,
) -> list[int]:
    """Deepen the node — one development (nuance / consequence / example) at a time,
    until the substrate runs out of NEW ones (a repeat = near-dup → merge + stop). Depth
    EMERGES; `n` is kept for call-compatibility but ignored (was the fixed
    `substrate_n_variants` count). Each kept development is an `elaboration` node
    `branched_from` the seed."""
    return _generate_until_dup(
        graph, encoder, llm_gateway, substrate, state, node_id, "elaboration",
        "Дай ещё ОДНО развитие исходной мысли — нюанс, следствие или пример — НОВОЕ, "
        "не из уже сказанных.",
        origin=origin,
    )


def think(
    graph: ActionGraph,
    encoder: TextEncoder,
    llm_gateway: LLMGateway,
    substrate: Substrate,
    state: StateVector,
    node_id: int,
    n: int | None = None,
    origin: "str | None" = None,
) -> list[int]:
    """Lateral sibling thoughts «in the spirit of» the seed — generated ONE at a time
    until the substrate runs out of distinct angles (a repeat = near-dup → merge + stop).
    Unlike scout («related but DIFFERENT») and elaborate («deeper»), think stays lateral.
    Depth EMERGES; `n` is kept for call-compatibility but ignored (was the fixed
    `substrate_n_variants` count). Each kept sibling is a `thought` node `branched_from`
    the seed."""
    return _generate_until_dup(
        graph, encoder, llm_gateway, substrate, state, node_id, "thought",
        "Дай ещё ОДНУ похожую мысль в том же духе — близкую к исходной, но НОВУЮ, "
        "не из уже сказанных.",
        origin=origin,
    )


def smartdc(
    graph: ActionGraph,
    encoder: TextEncoder,
    llm_gateway: LLMGateway,
    substrate: Substrate,
    state: StateVector,
    node_id: int,
    origin: "str | None" = None,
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

    Returns {thesis_id, antithesis_id, synthesis_id, leaning, lean, tension}
    — ids may be None if a pole's LLM call returned empty; `leaning` ∈
    {for, against, neutral}; `lean` is the numeric synthesis-к-pole
    differential (+ toward thesis, − toward antithesis); `tension` is the
    thesis↔antithesis embedding proximity (low = poles far apart). `lean`
    and `tension` feed `pump_bridge`'s quality metric. Returns None only if
    the node is missing or every LLM call failed.
    """
    node = graph.get_node(node_id)
    if node is None or node.scope == "deleted" or not node.text:
        return None
    hypothesis = node.text

    def _ask(instruction: str) -> str:
        try:
            return llm_gateway.chat(
                user_message=(
                    f'{_origin_line(origin, hypothesis)}'
                    f'Гипотеза: «{hypothesis}»\n\n{instruction}'),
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
        "lean": 0.0, "tension": 0.0, "resonance": 0.0,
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

    _apply_dialectic_belief(graph, node_id, result)
    return result


def _pole_strength(graph: ActionGraph, pole_node, exclude_ids: set[int]) -> float:
    """How strongly a dialectic pole resonates with the substrate's OWN
    belief-weighted memory — Σ (similarity × belief) over the nodes it echoes.

    A pole that finds confident support in what the substrate already knows is
    strong evidence FOR it; one that finds none is weak. This is the substrate
    judging the argument by its own knowledge — not deferring the verdict to the
    synthesis LLM call. Echoing a CONFIDENT memory counts more than echoing an
    unsettled one (the belief weight)."""
    if pole_node is None or pole_node.embedding is None:
        return 0.0
    hits = graph.retrieve_similar(
        pole_node.embedding, top_k=5, min_similarity=_POLE_MIN_SIM,
        scope="graph", exclude_ids=exclude_ids,
    )
    strength = 0.0
    for nid, sim in hits:
        n = graph.get_node(nid)
        if n is None:
            continue
        total = float(n.alpha) + float(n.beta)
        belief = (float(n.alpha) / total) if total > 0 else 0.5
        strength += float(sim) * belief
    return round(strength, 4)


def _apply_dialectic_belief(
    graph: ActionGraph, node_id: int, result: dict,
) -> None:
    """Fold the dialectic's poles into the hypothesis belief.

    EXAMINATION — each pole produced is one Beta observation (thesis supports,
    antithesis contradicts), growing evidence so the node SETTLES regardless of
    direction (variance ↓). A balanced synthesis still examines.

    DIRECTION — the substrate weighs the poles by its OWN knowledge: the pole
    that resonates more with belief-weighted memory (`_pole_strength`) is the
    stronger evidence, and the hypothesis moves toward it. The synthesis is the
    CONCLUSION, not the arbiter — its lean only decides direction when the
    substrate has no resonant prior to judge by (cold memory → trust the
    deliberation). Was «lean alone», which froze on Qwen's frequent balanced
    «истина посередине» synthesis (lean≈0 → no move even when one pole clearly
    stood on firmer ground — Igor: «если антитезис сильнее»)."""
    _W = 1.0  # one examined argument = one Beta observation (natural unit)
    if result["thesis_id"] is not None:
        graph.bayes_update(node_id, supports=True, strength=_W)
    if result["antithesis_id"] is not None:
        graph.bayes_update(node_id, supports=False, strength=_W)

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

    # lean + tension — synthesis-к-pole proximity. tension feeds pump_bridge's
    # quality metric; lean is the cold-memory fallback for direction.
    lean = 0.0
    if (
        t_node is not None and a_node is not None and s_node is not None
        and t_node.embedding is not None and a_node.embedding is not None
        and s_node.embedding is not None
    ):
        s_emb = np.asarray(s_node.embedding, dtype=float)
        t_emb = np.asarray(t_node.embedding, dtype=float)
        a_emb = np.asarray(a_node.embedding, dtype=float)
        lean = round(cosine_similarity(s_emb, t_emb) - cosine_similarity(s_emb, a_emb), 4)
        result["lean"] = lean
        result["tension"] = round(cosine_similarity(t_emb, a_emb), 4)

    # DIRECTION — the substrate's own knowledge first. Resonance differential
    # between the poles; exclude the dialectic's own four nodes so a pole can't
    # «resonate with itself».
    excl = {
        i for i in (
            node_id, result["thesis_id"], result["antithesis_id"],
            result["synthesis_id"],
        ) if i is not None
    }
    t_strength = _pole_strength(graph, t_node, excl)
    a_strength = _pole_strength(graph, a_node, excl)
    resonance = round(t_strength - a_strength, 4)
    result["resonance"] = resonance

    if abs(resonance) > _POLE_RESONANCE_FLOOR:
        for_thesis = resonance > 0
        strength = min(1.0, abs(resonance) / _POLE_RESONANCE_SATURATION)
        graph.bayes_update(node_id, supports=for_thesis, strength=strength)
        result["leaning"] = "for" if for_thesis else "against"
    elif abs(lean) > _STDC_LEAN_FLOOR:
        # Cold memory — nothing resonant to judge by; trust the synthesis verdict.
        strength = min(1.0, abs(lean) / _STDC_LEAN_SATURATION)
        graph.bayes_update(node_id, supports=(lean > 0), strength=strength)
        result["leaning"] = "for" if lean > 0 else "against"
    # else: balanced AND no resonant prior — no directional move (honest «не уверен»).


# ── Classifiers — auto-type / auto-evidence ──────────────────────────────
# Reduce UX friction: text gets a meaningful node type / a parent↔child
# relation без a manual step. Best-effort — an LLM failure degrades к a
# cheap heuristic, the classifier always returns an answer.

# Node types the auto-classifier chooses between. `thought` is the catch-all
# default when the LLM (or the heuristic fallback) is unsure.
AUTO_TYPES = ("hypothesis", "fact", "question", "observation", "thought")

# Negation cues for the auto_evidence heuristic fallback.
_NEGATION_CUES = ("не ", "нет", "но ", "однако", "напротив", "опроверг")


def auto_type(
    llm_gateway: LLMGateway,
    substrate: Substrate,
    state: StateVector,
    text: str,
) -> tuple[str, float]:
    """Classify free text → (node_type, confidence) — best-effort, never fails.

    Asks the LLM for «ТИП УВЕРЕННОСТЬ» (e.g. «hypothesis 45»); on any
    failure or unparseable reply falls back к a cheap heuristic (trailing
    «?» → question, else thought; confidence 0.5). Confidence is normalised
    к [0, 1] — the LLM is asked for 0–100.

    Per V1 graph_logic._auto_type_and_confidence.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return "thought", 0.5
    type_list = ", ".join(AUTO_TYPES)
    prompt = (
        f'Текст: «{cleaned}»\n\n'
        f'Классифицируй его одним типом из списка: {type_list}.\n'
        '(hypothesis — предположение; fact — установленный факт; '
        'question — вопрос; observation — наблюдение; thought — общая мысль)\n'
        'Уверенность — число 0-100: насколько текст уже подтверждён '
        '(hypothesis ~30-60, fact ~80-99, question ~50).\n'
        'Ответь РОВНО двумя словами: ТИП УВЕРЕННОСТЬ.'
    )
    try:
        response = llm_gateway.chat(
            user_message=prompt, substrate=substrate, state=state,
            graph=None, text_encoder=None,
        ).strip().lower()
    except Exception:
        response = ""
    parts = response.split()
    if len(parts) >= 2 and parts[0] in AUTO_TYPES:
        try:
            conf = float(parts[1].rstrip("%.,")) / 100.0
        except ValueError:
            conf = 0.5
        return parts[0], max(0.0, min(1.0, conf))
    # Heuristic fallback
    if cleaned.endswith("?"):
        return "question", 0.5
    return "thought", 0.5


def auto_evidence(
    llm_gateway: LLMGateway,
    substrate: Substrate,
    state: StateVector,
    parent_text: str,
    child_text: str,
) -> tuple[str, float]:
    """Classify a parent↔child relation → (relation, strength) — never fails.

    `relation` ∈ {supports, contradicts}; `strength` ∈ [0, 1]. Asks the LLM
    for «ПОДДЕРЖИВАЕТ/ОПРОВЕРГАЕТ СИЛА»; on failure falls back к a
    negation-cue heuristic on the child text. Feeds `graph.bump_evidence`.

    Per V1 graph_logic._auto_evidence_relation.
    """
    parent = (parent_text or "").strip()
    child = (child_text or "").strip()
    if not parent or not child:
        return "supports", 0.5
    prompt = (
        f'Гипотеза: «{parent}»\n'
        f'Свидетельство: «{child}»\n\n'
        'Свидетельство ПОДДЕРЖИВАЕТ или ОПРОВЕРГАЕТ гипотезу? '
        'Сила — число 0-100. Ответь РОВНО двумя словами: '
        '«ПОДДЕРЖИВАЕТ СИЛА» или «ОПРОВЕРГАЕТ СИЛА».'
    )
    try:
        response = llm_gateway.chat(
            user_message=prompt, substrate=substrate, state=state,
            graph=None, text_encoder=None,
        ).strip().lower()
    except Exception:
        response = ""
    parts = response.split()
    if parts:
        strength = 0.5
        if len(parts) >= 2:
            try:
                strength = float(parts[1].rstrip("%.,")) / 100.0
            except ValueError:
                strength = 0.5
        strength = max(0.0, min(1.0, strength))
        if parts[0].startswith("поддерж"):
            return "supports", strength
        if parts[0].startswith("опроверг") or parts[0].startswith("противоре"):
            return "contradicts", strength
    # Heuristic fallback — negation cues in the child text
    low = child.lower()
    if any(cue in low for cue in _NEGATION_CUES):
        return "contradicts", 0.6
    return "supports", 0.5


def add_node_classified(
    graph: ActionGraph,
    encoder: TextEncoder,
    llm_gateway: LLMGateway,
    substrate: Substrate,
    state: StateVector,
    text: str,
    topic: str = "",
    extras: dict | None = None,
) -> int:
    """Encode + add a node whose type & confidence are auto-classified.

    Integration helper — runs `auto_type` then `encoder.to_graph_node`, so
    callers get a typed, confidence-weighted node без a manual classification
    step. graph.py stays pure-no-LLM; the LLM call lives here in the
    application layer (per graph.py docstring «Auto-type — application
    layer»). Returns the new node id.
    """
    node_type, confidence = auto_type(llm_gateway, substrate, state, text)
    return encoder.to_graph_node(
        graph, text, node_type=node_type, confidence=confidence,
        topic=topic, extras=extras,
    )
