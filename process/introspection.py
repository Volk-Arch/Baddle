"""Introspection — substrate writes its own meta-reflections after failure.

Igor's spec 2026-05-18: «промпты улучшаются сами теперь?». Truly
self-improving system needs а feedback loop where substrate analyses
its own failures and stores the analysis somewhere future queries
will retrieve it naturally.

Mechanism (paradigm-clean — no new machinery, uses existing RAG):

  1. hybrid_think completes с RPE ≤ −0.05 (substrate's task confidence
     significantly worse than expected — negative dopamine event).
  2. Substrate fires ONE introspection LLM call: «Ты только что
     попытался решить [query] и был менее уверен чем ожидал. Что бы
     ты сделал иначе?»
  3. The reflection text becomes а `meta_reflection` graph node — same
     surface as any other thought. Topic = original query topic OR
     mode_id, embedding from text_encoder, confidence ≈ 0.7 (substrate
     trusts its own learning).
  4. NEXT similar query: llm_gateway.chat's existing RAG retrieve_similar
     already searches the graph by embedding similarity — meta_reflection
     nodes surface naturally as «Related memory: ...» в the system
     prompt. Substrate reads its own past learning as context.

Loop is closed без separate prompt-tuning module: substrate's experience
literally becomes part of its future context. Long-run effect: persistent
patterns of failure accumulate counter-strategies; substrate's effective
behaviour drifts over time без any code change.

Cost: 1 extra LLM call per negative-RPE task. Energy depletes the same
−0.001 as any other call (Layer 2 reservoir). Gated on `_llm_active()`
+ cognition_load budget so it doesn't fire during overload.
"""

from __future__ import annotations

from typing import Any


# Trigger threshold — only reflect on meaningfully-negative RPE.
# Same band as `substrate_frustrated` streak counter (process/cognitive_
# engine.py) so the signals stay aligned.
_NEGATIVE_RPE_THRESHOLD = -0.05


def maybe_reflect_on_outcome(
    runtime: Any,
    query: str,
    mode_id: str | None,
    rpe: float,
    final_confidence: float,
) -> int | None:
    """Fire introspection LLM call when negative RPE warrants it.

    Returns the new meta_reflection node id (or None если skipped /
    LLM unavailable / call failed). Best-effort throughout — никакая
    failure cannot break hybrid_think's return path.
    """
    if rpe > _NEGATIVE_RPE_THRESHOLD:
        return None
    # LLM-active gate — same as scout / pump. Без api_key socket times
    # out 30s on every call.
    try:
        llm_active = runtime._llm_active()
    except Exception:
        llm_active = False
    if not llm_active:
        return None
    # Cognition-load + energy gate — don't pile reflective LLM calls
    # onto an already-overloaded substrate OR onto an exhausted one.
    try:
        if runtime.cognition_load.should_defer_llm(
            runtime.loop.ts, energy=runtime.substrate.energy,
        ):
            return None
    except Exception:
        pass

    label = mode_id or "free"
    prompt = (
        f'Ты только что попытался решить: «{query}»\n'
        f'Режим: {label}.\n'
        f'Финальная уверенность: {final_confidence:.2f}, '
        f'что хуже чем ты ожидал (RPE {rpe:+.2f}).\n\n'
        'Что бы ты сделал иначе в следующий раз с похожим запросом? '
        'Одна-две фразы, конкретно — что в подходе изменить. Без '
        'воды, без оговорок, без упоминания терминов вроде «LLM», '
        '«режим» или «substrate».'
    )
    try:
        response = runtime.llm_gateway.chat(
            user_message=prompt,
            substrate=runtime.substrate, state=runtime.loop.state,
            graph=None, text_encoder=None,
            suppress_state_prefix=True,
            max_tokens_override=300,
        ).strip()
    except Exception:
        return None
    if not response:
        return None
    # Materialise as graph node — topic carries query keywords for
    # natural RAG retrieval; node type «meta_reflection» so future
    # surfaces can filter / weight if needed. Confidence ≈ 0.7 —
    # substrate trusts its own learning more than а random thought.
    try:
        nid = runtime.text_encoder.to_graph_node(
            runtime.graph, response, node_type="meta_reflection",
            topic=label, confidence=0.7,
            extras={
                "via": "introspection",
                "original_query": query[:200],
                "mode_id": label,
                "rpe": float(rpe),
                "final_confidence": float(final_confidence),
            },
        )
    except Exception:
        return None
    # Emit event — UI / user sees substrate self-reflected
    try:
        runtime._emit_event("introspection", {
            "node_id": nid,
            "query": query[:200],
            "mode_id": label,
            "rpe": rpe,
            "reflection": response[:400],
        })
    except Exception:
        pass
    return nid
