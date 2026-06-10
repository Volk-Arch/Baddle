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


# Retrieval batch size. Threshold substrate-relative via adaptive
# `mean + 2σ` cutoff inside memory.retrieve (5HT-modulated).
_TOP_K = 5


def parse_time_filter(query: str) -> "dict | None":
    """Light NL → time scope for memory search. Recognises Russian time-of-day
    (утро/день/вечер/ночь → hour set) + dates: сегодня / вчера / позавчера /
    этой|прошлой неделе / a weekday name (понедельник…воскресенье → its most
    recent past occurrence). Returns {hours?, since?, until?} or None — the
    precision lives in the stored felt-stamp; this just turns words into a window.
    Public — the action channel (llm_gateway._time_window) reuses it so all recall
    speaks the same time-language."""
    import datetime as _dt
    import re as _re
    q = (query or "").lower()
    tf: dict = {}
    if "утр" in q:
        tf["hours"] = set(range(5, 12))
    elif "вечер" in q:
        tf["hours"] = set(range(17, 23))
    elif "ноч" in q:
        tf["hours"] = set(list(range(23, 24)) + list(range(0, 5)))
    elif "днём" in q or "днем" in q or " день" in q:
        tf["hours"] = set(range(12, 17))
    now = _dt.datetime.now()
    midnight = _dt.datetime.combine(now.date(), _dt.time(0, 0))
    if "сегодня" in q:
        tf["since"] = midnight.timestamp()
    elif "позавчера" in q:
        tf["since"] = (midnight - _dt.timedelta(days=2)).timestamp()
        tf["until"] = (midnight - _dt.timedelta(days=1)).timestamp()
    elif "вчера" in q:
        tf["since"] = (midnight - _dt.timedelta(days=1)).timestamp()
        tf["until"] = midnight.timestamp()
    elif "прошлой недел" in q or "прошлую недел" in q or "на прошлой недел" in q:
        tf["since"] = (midnight - _dt.timedelta(days=7)).timestamp()
    elif "этой недел" in q or "на этой недел" in q:
        tf["since"] = (midnight - _dt.timedelta(days=now.weekday())).timestamp()
    elif (_m := _re.search(r"(\d+)\s*дн[еяй]\w*\s+назад", q)) is not None:
        # «N дней назад» → THAT calendar day (parity with the retired wave_proxy
        # chrono regexes, but calendar semantics — not the cyclic timewave phase).
        _n = max(1, int(_m.group(1)))
        tf["since"] = (midnight - _dt.timedelta(days=_n)).timestamp()
        tf["until"] = (midnight - _dt.timedelta(days=_n - 1)).timestamp()
    elif (_m := _re.search(r"(\d+)\s*час[ао]?в?\s+назад", q)) is not None:
        # «N часов назад» → rolling window from that moment to now.
        _n = max(1, int(_m.group(1)))
        tf["since"] = (now - _dt.timedelta(hours=_n)).timestamp()
    else:
        # a weekday name → that weekday's MOST RECENT past occurrence
        for _name, _i in (("понедельник", 0), ("вторник", 1), ("сред", 2),
                          ("четверг", 3), ("пятниц", 4), ("суббот", 5),
                          ("воскресен", 6)):
            if _name in q:
                _delta = (now.weekday() - _i) % 7 or 7
                _day = midnight - _dt.timedelta(days=_delta)
                tf["since"] = _day.timestamp()
                tf["until"] = (_day + _dt.timedelta(days=1)).timestamp()
                break
    return tf or None


def _snap_in_time(snap, tf: dict) -> bool:
    """True if a snapshot's timestamp falls в the time window. snap.ts is the
    wall clock at storage; hour derives from it. Undated snaps (no ts) excluded
    when a date/hour constraint is present."""
    import datetime as _dt
    ts = getattr(snap, "ts", None)
    if ts is None or ts <= 0:
        return "hours" not in tf and "since" not in tf and "until" not in tf
    if "hours" in tf:
        try:
            h = _dt.datetime.fromtimestamp(float(ts)).hour
        except Exception:
            return False
        if h not in tf["hours"]:
            return False
    if "since" in tf and ts < tf["since"]:
        return False
    if "until" in tf and ts >= tf["until"]:
        return False
    return True


def _felt_view(ctx: dict) -> dict:
    """Display view of a snapshot's felt moment — derived от raw stored chem
    + valence on read. Replaces the precomputed felt dict (Big Move 3 — chem
    IS the felt state, no separate abstraction)."""
    chem = ctx.get("chem")
    if not chem:
        return {}
    try:
        import numpy as _np
        from core.projections import named_state as _named_state
        v = float(ctx.get("valence") or 0.0)
        return {
            "valence": round(v, 3),
            "named_state": _named_state(_np.asarray(chem, dtype=float)),
        }
    except Exception:
        return {}


def felt_resonance_weights(n: int) -> "Any":
    """Per-channel weights for felt-moment resonance over `_state_phase_signature`
    (body[:3] ⊕ affect[3:]): the AFFECT axes (mood / arousal — «how I felt») weigh 2×
    over the body oscillator PHASE (a fast-cycle position — physiological rhythm, NOT a
    felt state). DERIVED from `n` so it can't go stale — a hardcoded 5-d array silently
    fell back to EQUAL weight once the signature grew к 7-d (phase_proximity ignores
    mismatched weights), leaving affect>body inert and the body cycle-phase dominating recall."""
    import numpy as np
    n = int(n)
    return np.array([1.0] * min(3, n) + [2.0] * max(0, n - 3), dtype=float)


def score_state_resonant(
    runtime: Any,
    query: "Any",
    weights: "Any",
    exclude_sources: "set | None" = None,
    min_age_seconds: "float | None" = None,
) -> "list[tuple[float, object]]":
    """Shared felt-moment scan: score every text + state-phase-stamped snapshot
    by `phase_proximity(query, stored state_phases)`. Returns [(proximity, snap)]
    sorted desc. Behind both the explicit pull (`state_resonant_memories`) and
    the z-score emission (`spontaneous_recall`) — same scan, different post-proc.
    `exclude_sources` / `min_age_seconds` are the spontaneous path's extra gates
    (None = no gate, the pull path's default)."""
    import numpy as np
    from core.phase_memory import phase_proximity
    memory = getattr(runtime.substrate, "phase_memory", None)
    if memory is None or len(memory) == 0:
        return []
    now = float(getattr(runtime.loop, "ts", 0.0))
    scored: list[tuple[float, object]] = []
    for snap in memory._snapshots:
        ctx = snap.context or {}
        text = str(ctx.get("text", "")).strip()
        if len(text) < 3:
            continue
        if exclude_sources and ctx.get("source") in exclude_sources:
            continue
        sig = ctx.get("state_phases")
        if not sig:
            continue
        sig_arr = np.asarray(sig, dtype=float)
        if sig_arr.shape != query.shape:
            continue
        if min_age_seconds is not None and (now - snap.ts) < min_age_seconds:
            continue
        prox = float(phase_proximity(query, sig_arr, weights=weights))
        scored.append((prox, snap))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


def state_resonant_memories(runtime: Any, top_k: int = 3) -> list[dict]:
    """«What surfaces when I feel like NOW» — rank stored DIALOGUE snapshots by NATIVE
    `phase_proximity` between the substrate's CURRENT state-phase signature (body ⊕
    affect, `_state_phase_signature`) and each snapshot's stored `state_phases`.
    Matches the felt MOMENT by RESONANCE (not a dict distance, not the topic) — the
    wave path's native, RAG-impossible job. Affect (valence/arousal) weighted above
    body rhythm. Returns [{text, resonance, felt}] best-first (higher = closer)."""
    import numpy as np
    memory = getattr(runtime.substrate, "phase_memory", None)
    if memory is None or len(memory) == 0:
        return []
    try:
        now_sig = np.asarray(runtime._state_phase_signature(), dtype=float)
    except Exception:
        return []
    weights = felt_resonance_weights(now_sig.shape[0])  # affect > body rhythm (dim-aware)
    scored = score_state_resonant(runtime, now_sig, weights)
    out: list[dict] = []
    seen: set[str] = set()
    for res, snap in scored:
        ctx = snap.context or {}
        text = str(ctx.get("text", "")).strip()
        if text.lower() in seen:
            continue
        seen.add(text.lower())
        out.append({"text": text[:200], "resonance": round(res, 3), "felt": _felt_view(ctx)})
        if len(out) >= top_k:
            break
    return out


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

    # 2. Phase-memory retrieve — top-K resonant entries. Optional time scope
    #    (date / time-of-day parsed from the query): widen the pool, filter by the
    #    stored felt-stamp's wall-clock, keep the top resonant in-window.
    time_filter = parse_time_filter(query)
    # Substrate's confidence (5HT axis, chem[1]) modulates adaptive sigma_k —
    # high 5HT → looser threshold (substrate смелее, далёкие ассоциации
    # surface); low → stricter (только очевидное). The dialog RPE loop
    # (api/runtime.py _apply_dialog_feedback) feeds 5HT, so substrate's recall
    # boldness emerges from its dialog success rate.
    try:
        confidence = float(runtime.loop.state.chem[1])
    except Exception:
        confidence = 0.5
    try:
        hits = memory.retrieve(
            query_phases,
            top_k=60 if time_filter else _TOP_K,
            confidence=confidence,
        )
    except Exception:
        hits = []
    if time_filter:
        hits = [h for h in hits if _snap_in_time(h[2], time_filter)][:_TOP_K]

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
            "felt": _felt_view(ctx),   # derived от raw chem+valence stored на snap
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
