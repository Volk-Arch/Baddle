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


# ── 4F pattern journal (Chunk 8d) ─────────────────────────────────────────

# Min new 4F events since last journal к trigger а reflection. Tight enough
# that pattern signal is real, loose enough that substrate writes regularly
# когда user actually struggling. Combined с time gate (≥6h since last
# journal) prevents bursting.
_FOURF_MIN_NEW_EVENTS = 5
_FOURF_MIN_INTERVAL_SEC = 6 * 3600


def maybe_reflect_on_habits(runtime: Any) -> int | None:
    """Substrate notices accumulated completion patterns + writes а journal
    entry (meta_reflection node, via=habit_journal). Companion paradigm:
    substrate замечает (без советов user'у — это substrate's own notebook
    that future RAG retrieves naturally).

    Pattern source: weekday × hour-of-day breakdown of completed
    goal/task nodes. Dominant slot ≥30% of completions surfaces.

    Gates:
      - ≥15 completions accumulated с last habit journal
      - ≥24h wall-clock interval (prevents daily over-journaling)
      - LLM active + cognition_load budget + energy
    """
    import datetime as _dt
    import time as _time

    last_ts = getattr(runtime, "_last_habit_journal_wall_ts", 0.0)
    now_wall = _time.time()
    if (now_wall - last_ts) < 24 * 3600:
        return None

    # Tally completions с timestamps.
    completions: list[tuple[str, str]] = []  # (text, done_ts ISO)
    seen_ids = getattr(runtime, "_habit_journal_seen_ids", set())
    new_seen = set(seen_ids)
    for n in runtime.graph.nodes:
        if n.scope != "graph":
            continue
        if n.type not in ("goal", "task"):
            continue
        if n.extras.get("status") != "done":
            continue
        if n.id in seen_ids:
            continue
        done_ts = n.extras.get("done_ts")
        if not done_ts:
            continue
        completions.append((n.text or "", str(done_ts)))
        new_seen.add(n.id)

    if len(completions) < 15:
        return None

    # Group by weekday + hour bucket (morning/afternoon/evening/night).
    weekday_counts: dict[str, int] = {}
    bucket_counts: dict[str, int] = {}
    weekday_ru = ["пн", "вт", "ср", "чт", "пт", "сб", "вс"]
    for _text, ts_iso in completions:
        try:
            dt = _dt.datetime.fromisoformat(ts_iso)
        except (TypeError, ValueError):
            continue
        wd = weekday_ru[dt.weekday()]
        weekday_counts[wd] = weekday_counts.get(wd, 0) + 1
        h = dt.hour
        if 5 <= h < 12:
            bkt = "утром"
        elif 12 <= h < 17:
            bkt = "днём"
        elif 17 <= h < 22:
            bkt = "вечером"
        else:
            bkt = "ночью"
        bucket_counts[bkt] = bucket_counts.get(bkt, 0) + 1

    total = len(completions)
    # Find dominant slot — only surface если ≥30% concentrated в one.
    top_wd, top_wd_n = max(weekday_counts.items(), key=lambda x: x[1])
    top_bk, top_bk_n = max(bucket_counts.items(), key=lambda x: x[1])
    wd_share = top_wd_n / total
    bk_share = top_bk_n / total

    if wd_share < 0.30 and bk_share < 0.35:
        # No clear pattern yet — wait for more data.
        return None

    # LLM gates.
    try:
        if not runtime._llm_active():
            return None
    except Exception:
        return None
    try:
        if runtime.cognition_load.should_defer_llm(
            runtime.loop.ts, energy=runtime.substrate.energy,
        ):
            return None
    except Exception:
        pass

    # Build dominant pattern phrase.
    pattern_parts: list[str] = []
    if wd_share >= 0.30:
        pattern_parts.append(
            f"чаще всего по {top_wd} ({top_wd_n} из {total})"
        )
    if bk_share >= 0.35:
        pattern_parts.append(
            f"в основном {top_bk} ({top_bk_n} из {total})"
        )
    pattern_str = " · ".join(pattern_parts)

    prompt = (
        f"Закрытые задачи накапливаются: {total} штук за окно наблюдения.\n"
        f"Паттерн: {pattern_str}.\n\n"
        "Что ты замечаешь в собственном ритме? 1-2 фразы от первого лица. "
        "Не давай советов user'у — это твоя заметка про себя, про то как "
        "ритм проявляется в работе. Без слов «substrate», «pattern», "
        "«habit», «cluster»."
    )
    try:
        response = runtime.llm_gateway.chat(
            user_message=prompt,
            substrate=runtime.substrate, state=runtime.loop.state,
            graph=None, text_encoder=None,
            suppress_state_prefix=True,
            max_tokens_override=350,
        ).strip()
    except Exception:
        return None
    if not response:
        return None

    try:
        nid = runtime.text_encoder.to_graph_node(
            runtime.graph, response, node_type="meta_reflection",
            topic="habit_journal", confidence=0.7,
            extras={
                "via": "habit_journal",
                "completions_total": total,
                "top_weekday": top_wd,
                "top_weekday_share": round(wd_share, 3),
                "top_bucket": top_bk,
                "top_bucket_share": round(bk_share, 3),
            },
        )
    except Exception:
        return None

    runtime._last_habit_journal_wall_ts = now_wall
    runtime._habit_journal_seen_ids = new_seen

    try:
        runtime._emit_event("habit_journal", {
            "node_id": nid,
            "completions": total,
            "top_weekday": top_wd,
            "top_bucket": top_bk,
            "reflection": response[:400],
        })
    except Exception:
        pass
    return nid


def maybe_reflect_on_4f_patterns(runtime: Any) -> int | None:
    """Substrate notices accumulated 4F attribution and writes а journal
    entry (meta_reflection node, via=4f_journal) summarizing what it
    catches itself doing.

    Companion paradigm: substrate говорит ОТ себя, без советов user'у.
    Surfaces become its self-narrative for the day. Future RAG retrieval
    pulls these entries в chat / hybrid_think context naturally.

    Gates:
      - ≥5 new 4F entries в action_log since last journal
      - ≥6h wall-clock since last journal (prevents bursting)
      - LLM active + cognition_load budget + energy

    Returns new node id or None if skipped.
    """
    import time as _time
    # Find new 4F entries since last journal marker.
    last_ts = getattr(runtime, "_last_4f_journal_wall_ts", 0.0)
    now_wall = _time.time()
    if (now_wall - last_ts) < _FOURF_MIN_INTERVAL_SEC:
        return None

    # Tally 4F events since the marker (use tick — action_log timestamps
    # use loop.ts which is per-tick; here we just take ALL action_log 4f_
    # entries и dedup by tick > _last_4f_journal_tick).
    last_tick_marker = getattr(runtime, "_last_4f_journal_tick", -1)
    new_entries: list = []
    try:
        for entry in runtime.action_log.recent(500):
            if not entry.action.startswith("4f_"):
                continue
            if entry.tick <= last_tick_marker:
                continue
            new_entries.append(entry)
    except Exception:
        return None
    if len(new_entries) < _FOURF_MIN_NEW_EVENTS:
        return None

    # LLM gates.
    try:
        if not runtime._llm_active():
            return None
    except Exception:
        return None
    try:
        if runtime.cognition_load.should_defer_llm(
            runtime.loop.ts, energy=runtime.substrate.energy,
        ):
            return None
    except Exception:
        pass

    # Build summary prompt — give substrate raw counts + recent regimes.
    counts = {"fight": 0, "flight": 0, "freeze": 0}
    regime_tally: dict[str, int] = {}
    for e in new_entries:
        label = e.action[3:]
        counts[label] = counts.get(label, 0) + 1
        regime_tally[e.sync_regime] = regime_tally.get(e.sync_regime, 0) + 1
    regimes_str = ", ".join(
        f"{r}×{n}" for r, n in sorted(
            regime_tally.items(), key=lambda kv: -kv[1],
        )
    )

    prompt = (
        f"За последние часы ты зафиксировал паттерны под нагрузкой:\n"
        f"  fight (продавил)  — {counts['fight']}\n"
        f"  flight (бросил)   — {counts['flight']}\n"
        f"  freeze (вернулся без прогресса) — {counts['freeze']}\n"
        f"Режимы во время этих моментов: {regimes_str}.\n\n"
        "Что ты замечаешь за собой? 2-3 фразы от первого лица, без "
        "советов user'у. Это твоя заметка про себя — что узнал про свою "
        "реакцию на нагрузку. Без слов «substrate», «pattern», «4F»."
    )
    try:
        response = runtime.llm_gateway.chat(
            user_message=prompt,
            substrate=runtime.substrate, state=runtime.loop.state,
            graph=None, text_encoder=None,
            suppress_state_prefix=True,
            max_tokens_override=400,
        ).strip()
    except Exception:
        return None
    if not response:
        return None

    # Materialise as meta_reflection node (tagged via=4f_journal).
    try:
        nid = runtime.text_encoder.to_graph_node(
            runtime.graph, response, node_type="meta_reflection",
            topic="4f_journal", confidence=0.7,
            extras={
                "via": "4f_journal",
                "counts": counts,
                "regime_tally": regime_tally,
                "events_n": len(new_entries),
            },
        )
    except Exception:
        return None

    # Mark progress — next call won't double-count.
    runtime._last_4f_journal_wall_ts = now_wall
    runtime._last_4f_journal_tick = max(e.tick for e in new_entries)

    try:
        runtime._emit_event("4f_journal", {
            "node_id": nid,
            "counts": counts,
            "regime_tally": regime_tally,
            "reflection": response[:400],
        })
    except Exception:
        pass
    return nid
    return nid
