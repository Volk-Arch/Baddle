"""search_memory — wave-first retrieval + LLM compile.

Igor's spec 2026-05-18: «Поиск в памяти режим запускает LLM... должны
данные из wave передаться». User asks substrate к recall — substrate's
phase_memory does the retrieval (resonance-based, not keyword search),
LLM only stitches the retrieved memories в a coherent reply.

Pipeline:
  1. Encode user's query text → 8-d phase signature через PhaseTextAdapter
     (same encoder as ingest_text_to_wave so retrieval is in same space).
  2. phase_memory.retrieve(query_phases) — top-K resonant past entries,
     V1 circular_similarity sorted desc.
  3. Build LLM prompt с retrieved texts + user's original query.
  4. Single LLM compile call — substrate's voice stitches the memories
     into а coherent answer. `suppress_state_prefix=True` so output
     stays close к memories, not coloured by substrate's mood (this
     is recall, not opinion).

Returns the compiled response text + the underlying retrieved entries
(so UI can show «substrate resonated с эти моменты»).

Anti-bloat: composes existing primitives (`PhaseTextAdapter` from
`adapters.phase_text` + `phase_memory.retrieve` + `LLMGateway.chat`).
No new state, no new store — pure pipeline.
"""

from __future__ import annotations

from typing import Any

import numpy as np


# Retrieval parameters — top-K matches that surface, similarity floor
# kept low (0.3) so user's natural-language query, which won't match
# exact past phase, still surfaces semantically close memories.
_TOP_K = 5
_MIN_SIMILARITY = 0.3


def search_memory(runtime: Any, query: str) -> dict:
    """Wave-first memory retrieval + LLM compile.

    Returns {response, retrieved} dict:
      response — substrate's compiled answer
      retrieved — list of {text, similarity, ts, source} for retrieved
                  phase-memory entries (UI can render «substrate's
                  resonance с this query»)

    Returns {response: '...', retrieved: []} when memory empty или
    nothing resonates above floor — caller surfaces «не помню»-style
    reply naturally.
    """
    memory = runtime.substrate.phase_memory
    retrieved_items: list[dict] = []

    if len(memory) == 0 or not query.strip():
        return {
            "response": "Не вспомнил ничего на этот стимул — память пока пустая или резонанса нет.",
            "retrieved": retrieved_items,
        }

    # 1. Encode query → TEXT_PHASE_DIM phase signature (same space as the
    #    text-bound phase_memory entries from ingest_text_to_wave).
    from adapters.phase_text import PhaseTextAdapter, TEXT_PHASE_DIM
    try:
        adapter = PhaseTextAdapter(n_phases=TEXT_PHASE_DIM)
        query_phases = adapter.encode(query, runtime.text_encoder)
        query_phases = np.asarray(query_phases, dtype=float) % (2 * np.pi)
    except Exception:
        return {
            "response": "Не получилось закодировать запрос для резонанса.",
            "retrieved": retrieved_items,
        }

    # 2. Phase-memory retrieve — top-K resonant entries
    try:
        hits = memory.retrieve(
            query_phases, top_k=_TOP_K, min_similarity=_MIN_SIMILARITY,
        )
    except Exception:
        hits = []

    for idx, sim, snap in hits:
        ctx = snap.context or {}
        text = str(ctx.get("text", "")).strip()
        if not text:
            continue
        retrieved_items.append({
            "text": text[:300],
            "similarity": round(float(sim), 4),
            "ts": float(snap.ts),
            "source": str(ctx.get("source", "")),
            "felt": ctx.get("felt"),   # episodic stamp — «when I felt this»
        })

    if not retrieved_items:
        return {
            "response": "В резонанс с запросом не пришло ничего — substrate's память сейчас не звучит на эту тему.",
            "retrieved": retrieved_items,
        }

    # 3. Build compile prompt — LLM stitches retrieved memories. Each carries its
    # episodic stamp («when I felt this») so the answer can reference the moment.
    def _felt_str(m):
        f = m.get("felt") or {}
        if f.get("named_state"):
            v = float(f.get("valence", 0) or 0)
            mood = "приятно" if v > 0.1 else "тяжело" if v < -0.1 else "ровно"
            return f" ⟨тогда: {f['named_state']}, {mood}⟩"
        return ""
    bullets = "\n".join(
        f"- ({m['similarity']:.2f}) {m['text']}{_felt_str(m)}"
        for m in retrieved_items
    )
    prompt = (
        f'Запрос пользователя: «{query}»\n\n'
        'Substrate резонировал с этими моментами из памяти '
        '(sim — сила резонанса 0..1):\n'
        f'{bullets}\n\n'
        'Соедини эти воспоминания в связный ответ на запрос. Если они '
        'разрозненны — отметь это явно. Не выдумывай, не упоминай '
        'служебный контекст. Один-два абзаца.'
    )

    # 4. Single LLM call — `suppress_state_prefix=True` keeps output
    #    grounded в retrieved content, не coloured substrate's mood.
    try:
        response = runtime.llm_gateway.chat(
            user_message=prompt,
            substrate=runtime.substrate,
            state=runtime.loop.state,
            graph=None, text_encoder=None,
            suppress_state_prefix=True,
        ).strip()
    except Exception as e:
        response = f"⚠ LLM compile failed: {e}. Сырые resonance entries:\n{bullets}"

    if not response:
        response = (
            "Substrate резонировал, но не сложил в связный ответ. "
            f"Сырые resonance entries:\n{bullets}"
        )

    return {
        "response": response,
        "retrieved": retrieved_items,
    }
