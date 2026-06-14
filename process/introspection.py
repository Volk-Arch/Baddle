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
    if runtime._llm_busy():
        return None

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
        ).strip()
    except Exception:
        return None
    if not response:
        return None
    # Materialise as graph node. Confidence scales с |rpe| — the measured
    # signal that triggered the reflection (Schultz/Montague RPE magnitude:
    # stronger surprise → more trustworthy lesson). rpe ∈ [-1, 1] so
    # |rpe| ∈ [0, 1] is the per-reflection weight; downstream tournament /
    # RAG ranking weights this against other graph nodes via node.confidence.
    conf = min(1.0, abs(float(rpe)))
    try:
        nid = runtime.text_encoder.to_graph_node(
            runtime.graph, response, node_type="meta_reflection",
            topic=label, confidence=conf,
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
# Time-based cooldowns removed — autonomic urge dispatch (chem-derived) picks
# one drive per tick, so journals fire by chem-pulled urge AND substantive
# events-accumulated signal. No magic-N-hour gates.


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

    # LLM-available + System-2 budget gates centralised in
    # process.autonomic.run_autonomic (fires only when both pass).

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
        ).strip()
    except Exception:
        return None
    if not response:
        return None

    # Confidence ∝ pattern concentration — substrate trusts the journal
    # entry в proportion к how concentrated the measured pattern was. Both
    # shares ∈ [0, 1]; max is the dominant axis (day-of-week or hour-bucket).
    conf = max(wd_share, bk_share)
    try:
        nid = runtime.text_encoder.to_graph_node(
            runtime.graph, response, node_type="meta_reflection",
            topic="habit_journal", confidence=conf,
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


# ── Purposeful retrospection — a walk through one's OWN lived history ─────────
# Not a reflex on one outcome (maybe_reflect_on_outcome) nor a task-rhythm tally
# (habits) — a walk through WHAT I lived, asking what's common + how I've changed. The
# «how much changed» signal is `felt_self_distance` (the upper ladder rung); THIS is the
# narrative on top of it. Fires on low valence + a substantial lived log (the pull to
# make sense of an accumulated stretch when the mood turns one backward). Composes
# action_log + felt_self_distance + the meta_reflection node infra — find_resonant
# surfaces the self_narrative later (the self-understanding loop). NOT a new drive.
_RETROSPECT_VALENCE = -0.25       # «загрустил» — the mood that turns attention backward
_RETROSPECT_MIN_MOMENTS = 4       # enough distinct lived moments to find a thread
_RETROSPECT_COOLDOWN_S = 12 * 3600


def maybe_retrospect(runtime: Any) -> int | None:
    """On low valence + a substantial lived log, the substrate walks its own history —
    «what was common between these moments, how have I changed» — and writes a
    self_narrative (meta_reflection, via=self_narrative). Purposeful, not reactive;
    grounds narrative-identity. Surfaced later by find_resonant."""
    import time as _time
    last = getattr(runtime, "_last_retrospect_wall_ts", 0.0)
    now_wall = _time.time()
    if (now_wall - last) < _RETROSPECT_COOLDOWN_S * runtime._proactive_cooldown_factor():
        return None
    if float(getattr(runtime.substrate, "valence", 0.0)) > _RETROSPECT_VALENCE:
        return None    # only when the mood turns one backward
    log = getattr(runtime, "action_log", None)
    if log is None:
        return None
    # Walk the lived moments — the deliberate subject-naming acts (WHAT I did), newest
    # first, deduped. Bookkeeping rows (no subject) skipped, same as the recall channel.
    moments: list[str] = []
    seen: set[str] = set()
    for e in log.recent(len(log)):
        subj = (getattr(e, "subject", "") or "").strip()
        if not subj or subj in seen:
            continue
        seen.add(subj)
        moments.append(subj)
        if len(moments) >= 8:
            break
    if len(moments) < _RETROSPECT_MIN_MOMENTS:
        return None
    try:
        if not runtime._llm_active() or runtime._llm_busy():
            return None
    except Exception:
        return None
    # «How much I've changed» — the upper ladder rung over a day, if there's history.
    drift = runtime.felt_self_distance(24.0)
    drift_line = ""
    if drift is not None:
        drift_line = ("\nПо ощущению ты с того времени "
                      + ("заметно изменился." if drift > 0.5 else "почти тот же."))
    prompt = (
        "Оглянись на то, что ты проживал в последнее время:\n"
        + "\n".join(f"— {m}" for m in moments)
        + drift_line
        + "\n\nЧто общего между этими моментами? Как ты в них менялся? 1-2 фразы "
        "от первого лица, про себя — без советов, без слов «паттерн», «substrate». "
        "Это твоя заметка о том, кем ты становишься."
    )
    try:
        response = runtime.llm_gateway.chat(
            user_message=prompt, substrate=runtime.substrate,
            state=runtime.loop.state, graph=None, text_encoder=None,
            suppress_state_prefix=True,
        ).strip()
    except Exception:
        return None
    if not response:
        return None
    # Confidence ∝ how much was walked + the felt drift behind the narrative.
    conf = min(1.0, 0.4 + 0.05 * len(moments) + (drift or 0.0) * 0.2)
    try:
        nid = runtime.text_encoder.to_graph_node(
            runtime.graph, response, node_type="meta_reflection",
            topic="retrospection", confidence=conf,
            extras={"via": "self_narrative", "moments": moments, "drift": drift},
        )
    except Exception:
        return None
    runtime._last_retrospect_wall_ts = now_wall
    try:
        runtime._emit_event("self_narrative", {
            "node_id": nid, "text": response[:400],
            "moments": len(moments), "drift": drift,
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
      - LLM active + cognition_load budget + energy

    Returns new node id or None if skipped.
    """
    import time as _time
    now_wall = _time.time()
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

    # LLM-available + System-2 budget gates centralised in
    # process.autonomic.run_autonomic (fires only when both pass).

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
        ).strip()
    except Exception:
        return None
    if not response:
        return None

    # Confidence ∝ 4F concentration — share of the dominant response (fight /
    # flight / freeze). High concentration → the pattern is one thing; spread
    # ≈ 0.33 each → low confidence (no dominant response). Total counts > 0
    # guaranteed by the _FOURF_MIN_NEW_EVENTS gate above.
    _4f_total = max(1, sum(counts.values()))
    conf = max(counts.values()) / _4f_total
    try:
        nid = runtime.text_encoder.to_graph_node(
            runtime.graph, response, node_type="meta_reflection",
            topic="4f_journal", confidence=conf,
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


# ── Day journal — substrate's «дни не вышли» end-of-day reflection ─────────

# Evening window — fires once per local day. The evening briefing recaps EVERY
# day (good and bad), tone shaped by the day's mood. (The good-day mood EMERGES from
# the day's completions — felt-agency outcomes + a dropping goal_pressure — not a
# bolted-on absorb; maybe_end_of_day_satisfaction is just a once-per-day marker now.)
_EVENING_START_HOUR = 21
_EVENING_END_HOUR = 24
# valence_mean below this = the day went into the minus. Layer 3 carries a +0.1
# baseline bias, so dipping below 0 means real negative pressure built up over
# the day → the recap takes the «не вышел» tone. Domain knob — we READ mood.
_EVENING_VALENCE_LOW = 0.0
# Need a real day's worth of chem samples before the autonomic reflection.
_EVENING_MIN_SAMPLES = 30

# Named-state RU labels — mirrors the 8 in api/static/main.js. Python has no
# shared map (only partial ones), so a small local const lives here.
_NAMED_STATE_RU = {
    "flow": "поток", "stable": "ровно", "focus": "фокус", "explore": "поиск",
    "overload": "перегрузка", "apathy": "апатия", "burnout": "выгорание",
    "insight": "озарение",
}


def _energy_phrase(e: float) -> str:
    if e < 0.35:
        return "почти не осталось"
    if e < 0.55:
        return "было немного"
    return "хватало"


def _evening_recap(runtime: Any, today: dict) -> tuple[str, dict] | None:
    """Compose the day's recap text via the LLM from the lived trajectory
    (DailyChemLog `today` + event_compressor today bucket), tone shaped by the
    day's mood. Returns (response, meta) or None. No gates — caller gates."""
    import numpy as _np

    valence_mean = float(today.get("valence_mean", 0.0))
    energy_mean = float(today.get("energy_mean", 0.5))
    completed = int(today.get("completed_count", 0))
    chem_means = today.get("chem_means") or [0.0] * 5
    today_iso = today.get("date")
    # Dominant named_state от chem means — same fuzzy formulas the live state uses.
    try:
        from core.projections import _named_state_memberships
        memb = _named_state_memberships(_np.asarray(chem_means, dtype=float))
        state_label = max(memb.items(), key=lambda kv: float(kv[1]))[0]
    except Exception:
        state_label = ""
    state_ru = _NAMED_STATE_RU.get(state_label, state_label or "—")

    # Event context от today's cold bucket — best-effort (absent on quiet days).
    event_ctx = ""
    try:
        ev_days = runtime.event_compressor.recent_days(days=1)
        ev_today = next(
            (d for d in ev_days if d.get("date") == today_iso), None,
        )
        if ev_today:
            by_kind = ev_today.get("events_by_kind") or {}
            by_reason = ev_today.get("interventions_by_reason") or {}
            bits = []
            if by_kind.get("dissonance"):
                bits.append(f"несколько раз сбивался ({by_kind['dissonance']})")
            flight = (by_reason.get("4f_flight", 0)
                      + by_reason.get("task_abandon", 0))
            if flight:
                bits.append(f"бросал начатое ({flight})")
            if by_reason.get("4f_freeze"):
                bits.append(f"замирал ({by_reason['4f_freeze']})")
            if bits:
                event_ctx = "Что было по ходу: " + "; ".join(bits) + ".\n"
    except Exception:
        pass

    low = valence_mean < _EVENING_VALENCE_LOW
    done_str = ("ничего так и не закрыл" if completed == 0
                else f"закрыл задач — {completed}")
    if low:
        head = ("Подходит к концу тяжёлый день.\n"
                f"Фон весь день держался низким, сил {_energy_phrase(energy_mean)}. ")
        ask = "как он ощущался и что не сложилось"
    else:
        head = ("Подходит к концу день.\n"
                f"Фон держался ровным, сил {_energy_phrase(energy_mean)}. ")
        ask = "как он прошёл и что удалось"
    prompt = (
        f"{head}"
        f"Преобладало — {state_ru}.\n"
        f"По делам: {done_str}.\n"
        f"{event_ctx}"
        f"\nЗапиши пару строк в дневник про этот день — от первого лица, {ask}. "
        "Без советов и планов на завтра, без цифр и технических слов. Честная "
        "короткая заметка про себя."
    )
    try:
        response = runtime.llm_gateway.chat(
            user_message=prompt,
            substrate=runtime.substrate, state=runtime.loop.state,
            graph=None, text_encoder=None,
            suppress_state_prefix=True,
        ).strip()
    except Exception:
        return None
    if not response:
        return None
    meta = {
        "valence_mean": round(valence_mean, 4),
        "energy_mean": round(energy_mean, 4),
        "named_state": state_label,
        "completed_count": completed,
        "low": low,
    }
    return response, meta


def maybe_evening_briefing(runtime: Any, now: Any = None) -> int | None:
    """Substrate's end-of-day recap — EVERY day, tone by mood (generalizes the
    old low-day journal into one evening LLM call). Writes a private
    meta_reflection node (RAG retrieval pulls it into chat / hybrid_think later)
    AND posts a «briefing» into chat when the voice knob permits.

    Gates: evening window · once per local day · enough chem samples · LLM
    active + cognition budget. Returns the node id or None if skipped.
    """
    import datetime as _dt

    now = now or _dt.datetime.now()
    if not (_EVENING_START_HOUR <= now.hour < _EVENING_END_HOUR):
        return None
    today_iso = now.date().isoformat()
    if getattr(runtime, "_last_evening_briefing_date", None) == today_iso:
        return None

    # Today's lived chem trajectory (live current-day accumulator finalized).
    try:
        days = runtime.daily_chem_log.recent(days=1)
    except Exception:
        return None
    today = next((d for d in days if d.get("date") == today_iso), None)
    if today is None:
        return None
    if int(today.get("sample_count", 0)) < _EVENING_MIN_SAMPLES:
        return None

    # LLM gates.
    try:
        if not runtime._llm_active():
            return None
    except Exception:
        return None
    if runtime._llm_busy():
        return None

    recap = _evening_recap(runtime, today)
    if recap is None:
        return None
    response, meta = recap

    # Confidence ∝ emotional signal magnitude — |valence_mean| says how
    # decisively the day landed off the +0.1 baseline bias. A wobble around
    # zero gets low confidence (mixed day, the recap is tentative); a day
    # that swung strongly (positive ≥ 0.3 or negative ≤ -0.3) gets high
    # confidence в the recap's emotional truth. Cap at 1.0; valence ∈ [-1, 1].
    conf = min(1.0, abs(float(meta.get("valence_mean", 0.0))) * 2.0)
    try:
        nid = runtime.text_encoder.to_graph_node(
            runtime.graph, response, node_type="meta_reflection",
            topic="evening_briefing", confidence=conf,
            extras={"via": "evening_briefing", "date": today_iso, **meta},
        )
    except Exception:
        return None

    runtime._last_evening_briefing_date = today_iso
    # Post into chat only when the voice knob permits — silent → reflect privately
    # (the meta_reflection node is still written for RAG).
    try:
        from process.self_goals import VOICE_SILENT, voice_level
        if voice_level(
            getattr(runtime.substrate, "assertiveness", 0.5)
        ) != VOICE_SILENT:
            runtime._emit_event("briefing", {
                "when": "evening", "text": response[:600],
                "node_id": nid, "low": meta["low"],
            })
    except Exception:
        pass
    return nid


# ── Autonomous rephrase — revisit a dormant thought ────────────────────────
# Every so often baddle returns to an old node it hasn't touched in a while and
# rephrases it (same meaning, fresh surface) — keeps the graph from ossifying and
# lets a dormant thought re-enter resonance under new phrasing. Composes the
# rephrase tool + the standard autonomic gate (LLM + budget + cooldown).

_REPHRASE_COOLDOWN_SEC = 2 * 3600          # ≥2h between autonomous rephrases
_REPHRASE_NODE_COOLDOWN_SEC = 24 * 3600    # don't re-touch the same node <24h
_REPHRASE_MIN_AGE_SEC = 6 * 3600           # node must be this old = dormant
_REPHRASABLE_TYPES = frozenset({
    "scout_seed", "pump_thought", "hypothesis", "thought", "raw_idea",
})


def _node_age_sec(node: Any, now_ts: float) -> float:
    """Seconds since node creation (created_at ISO). Missing/unparseable → inf
    (treated as old → eligible)."""
    import datetime as _dt
    raw = getattr(node, "created_at", None)
    if not raw:
        return float("inf")
    try:
        ts = _dt.datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=_dt.timezone.utc)
        return max(0.0, now_ts - ts.timestamp())
    except Exception:
        return float("inf")


def maybe_rephrase_stale(runtime: Any) -> int | None:
    """Rephrase one dormant node — the oldest rephrasable node that's old enough
    and not rephrased recently. Returns the node id, or None if skipped.
    Best-effort — never breaks the tick."""
    import time as _time

    from process.thought_tools import rephrase

    try:
        if not runtime._llm_active():
            return None
    except Exception:
        return None
    now = _time.time()
    if (now - float(getattr(runtime, "_last_rephrase_ts", 0.0))
            < _REPHRASE_COOLDOWN_SEC):
        return None
    if runtime._llm_busy():
        return None

    candidate = None
    for n in runtime.graph.nodes:               # ascending id → oldest first
        if n.scope != "graph" or n.type not in _REPHRASABLE_TYPES or not n.text:
            continue
        # No absolute prune-bound gate — prune теперь relative (per-cycle
        # median, не fixed threshold). Rephrase any dormant rephrasable;
        # if it's already below median и untouched it'll go at next REM
        # regardless of whether we rephrase it.
        if _node_age_sec(n, now) < _REPHRASE_MIN_AGE_SEC:
            continue
        if (now - float(n.extras.get("rephrased_ts", 0.0) or 0.0)
                < _REPHRASE_NODE_COOLDOWN_SEC):
            continue
        candidate = n
        break
    if candidate is None:
        return None

    nid = rephrase(
        runtime.graph, runtime.text_encoder, runtime.llm_gateway,
        runtime.substrate, runtime.loop.state, candidate.id,
    )
    if nid is None:
        return None
    runtime._last_rephrase_ts = now
    node = runtime.graph.get_node(nid)
    if node is not None:
        node.extras["rephrased_ts"] = now
    try:
        runtime._emit_event("rephrase", {
            "node_id": nid, "text": (node.text if node else "")[:200],
        })
    except Exception:
        pass
    return nid
