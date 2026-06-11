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
from typing import Callable, Optional

from adapters.text import TextEncoder
from core.soul import Substrate
from core.state_vector import StateVector
from core.suppression_posterior import HALF_SATURATED, PlateauDetector
from memory.graph import ActionGraph, cosine_similarity

from .llm_gateway import LLMGateway


def _node_uncertainty(n) -> float:
    """Beta-posterior variance of the node's confidence — how UNSURE the substrate
    is about it. Peaks at mid-confidence with little evidence (the learnable
    frontier), ~0 for the mastered (a sharp, evidence-rich posterior). The
    epistemic-value weight for autonomous seed selection — «go where I'd learn most»."""
    a = float(getattr(n, "alpha", 1.0))
    b = float(getattr(n, "beta", 1.0))
    t = a + b
    if t <= 0.0:
        return 0.25
    return (a * b) / (t * t * (t + 1.0))


def _pick_seed(pool, bias_embedding, rng: random.Random):
    """Choose a scout seed from `pool`. With `bias_embedding` (an active arc goal's
    topic), prefer the recent pool nodes most similar to the topic so exploration
    orbits it. Otherwise — the free autonomous case — the substrate's curiosity is
    drawn to where its OWN model is least certain: pick weighted by Beta-posterior
    uncertainty (the reducible-uncertainty frontier — active-inference epistemic
    value: «explore to reduce what's reducible»), not uniformly. The arc focus stays
    deliberate. Best-effort — any failure falls back to a uniform pick."""
    if bias_embedding is None:
        try:
            weights = [_node_uncertainty(n) for n in pool]
            total = sum(weights)
            if total > 1e-9:
                r = rng.random() * total
                acc = 0.0
                for n, w in zip(pool, weights):
                    acc += w
                    if r <= acc:
                        return n
        except Exception:
            pass
        return rng.choice(pool)
    try:
        ranked = sorted(
            pool,
            key=lambda n: cosine_similarity(n.embedding, bias_embedding),
            reverse=True,
        )
        top = ranked[: max(3, len(ranked) // 4)]
        return rng.choice(top)
    except Exception:
        return rng.choice(pool)


def scout_until_no_novelty(
    graph: ActionGraph,
    encoder: TextEncoder,
    llm_gateway: LLMGateway,
    substrate: Substrate,
    state: StateVector,
    novelty_threshold: float = HALF_SATURATED,
    max_iterations: int = 15,
    seed_pool_size: int = 20,
    rng: random.Random | None = None,
    bias_topic: str | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> list[int]:
    """V1-style convergence: repeatedly call scout() until LLM saturates.

    Stops early via `PlateauDetector` watching success/fail signal —
    plateau когда last few attempts uniformly failed (success rate
    stopped changing). `max_iterations` retained as safety cap.

    Каждый successful scout adds к pool, making subsequent attempts
    richer. `bias_topic` (an active arc goal's focus) steers seed selection
    toward that topic so the substrate "works on" its arc. Returns list of new
    node ids.

    `should_stop` — live LLM-budget re-check МЕЖДУ итерациями (autonomic
    callers передают rt._llm_busy). Converge-цикл = много медленных вызовов
    внутри ОДНОГО drive-fire; центральный гейт run_autonomic видит их spans
    только постфактум (tick-storm: 15×slow в одном тике мимо гейта). User-
    initiated path (runtime_cognition.scout) не передаёт — оплачено намерением.
    """
    new_ids: list[int] = []
    # An active arc focuses exploration: encode its topic once and steer every
    # seed pick toward it (no magic chem — just which seed we elaborate from).
    bias_emb = None
    if bias_topic:
        try:
            bias_emb = encoder.encode(bias_topic)
        except Exception:
            bias_emb = None
    # Adaptive convergence — track recent success/fail (1.0 / 0.0).
    # Plateau (window=4) detects «success rate stopped changing» — typically
    # when LLM saturates и last 4 attempts all returned None (range 0).
    plateau = PlateauDetector(window=4)
    for _ in range(max_iterations):
        if should_stop is not None and should_stop():
            break    # LLM-канал насытился — отдать тики физике, не доползать цикл
        nid = scout(
            graph, encoder, llm_gateway, substrate, state,
            novelty_threshold=novelty_threshold,
            n_attempts=1,
            seed_pool_size=seed_pool_size, rng=rng,
            bias_embedding=bias_emb,
        )
        plateau.observe(0.0 if nid is None else 1.0)
        if nid is not None:
            new_ids.append(nid)
        if plateau.plateau() and (nid is None):
            # Window of uniform results AND current is failure → saturated.
            break
    return new_ids


def scout(
    graph: ActionGraph,
    encoder: TextEncoder,
    llm_gateway: LLMGateway,
    substrate: Substrate,
    state: StateVector,
    novelty_threshold: float = HALF_SATURATED,
    n_attempts: int = 3,
    seed_pool_size: int = 20,
    rng: random.Random | None = None,
    bias_embedding=None,
) -> Optional[int]:
    """Generate adjacent thought, add к graph if novel enough.

    Args:
        novelty_threshold: 1 - cosine к closest existing > threshold
        n_attempts: retry attempts если LLM produces non-novel
        seed_pool_size: last N nodes from which seed picked
        bias_embedding: optional arc-topic embedding — biases seed selection
            toward topic-similar nodes (else uniform random)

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
        seed = _pick_seed(pool, bias_embedding, rng)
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
            nid = encoder.to_graph_node(
                graph, response,
                node_type="scout_seed",
                topic="scout",
                extras={
                    "seed_node_id": seed.id,
                    "novelty": round(novelty, 3),
                },
            )
            # Prompt inspector — the scout card's «промпт» button.
            llm_gateway.map_prompt_to_node(nid)
            return nid
    return None


def maybe_scout(rt: "Runtime") -> None:  # noqa: F821 — Runtime-typed at runtime
    """Per-tick autonomous-scout hook (autonomic Drive fire fn).

    LLM-available + System-2 budget gates centralised в process.autonomic.
    run_autonomic; chem-urge dispatch decides when scout wins. This hook
    just fires `scout_until_no_novelty` + ingests outputs к wave memory.
    Silent on failure — tick chain must not break.
    """
    from process.self_goals import behaviour_bias

    bias = behaviour_bias(rt)
    try:
        new_ids = scout_until_no_novelty(
            rt.graph, rt.text_encoder, rt.llm_gateway,
            rt.substrate, rt.loop.state,
            bias_topic=bias.get("arc_topic"),
            should_stop=rt._llm_busy,
        )
        # Tag on-topic nodes so an arc's progress counts only real work on it.
        topic = bias.get("arc_topic")
        if topic and new_ids:
            for nid in new_ids:
                node = rt.graph.get_node(nid)
                if node is not None:
                    node.extras["arc_pursuit"] = topic
        # Substrate's autonomic scout thoughts enter wave-memory too —
        # recallable by felt-context later, not only by semantic cosine.
        rt._ingest_autonomic_to_wave(new_ids, source="scout_seed")
        # Self-found INFORMATION GAIN recharges satiation too — a real discovery
        # (reducible-uncertainty novelty, not vacuous-novel) quiets the explore gate;
        # finding only the familiar OR the noise keeps it restless, so idle
        # exploration is self-limiting. Judged against the input operating point.
        from core.appraisal import information_gain
        _opt = float(getattr(rt, "_novelty_mean", 1.0))
        for _nid in (new_ids or []):
            _n = rt.graph.get_node(_nid)
            _nov = float((_n.extras or {}).get("novelty", 0.0)) if _n else 0.0
            _gain = information_gain(_nov, _opt)
            rt.substrate.novelty_satiation = max(
                float(rt.substrate.novelty_satiation), _gain)
        # NO _record_s2 — autonomic scout is substrate's internal effort,
        # не USER's cognitive task load.
    except Exception:
        pass
