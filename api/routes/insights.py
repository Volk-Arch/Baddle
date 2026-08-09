"""insights routes - split from api/app.py."""
from __future__ import annotations

from flask import Blueprint, Response, jsonify, render_template, request
from typing import Any

from .._core import get_runtime
from utils.swallow import swallowed

bp = Blueprint("insights", __name__)

@bp.route("/api/calibration/insights", methods=["GET"])
def api_calibration_insights():
    """Substrate's per-category learned priors + 4F daily counts (Chunk 7a).

    Surfaces what CategoryCalibration has accumulated — per-cat estimation
    ratio (Welford log-space) + contour distribution (EMA) + overrun rates
    keyed by bucket. Plus daily counts of 4F attributions (fight / flight /
    freeze) over the last N days from action_log.

    Companion paradigm: substrate notes the pattern, surfaces когда
    user looks. Не диагностика — just substrate's own learned-stats reading.
    """
    import datetime as _dt
    import time as _time
    rt = get_runtime()
    cal = rt.category_calibration

    # Per-category insights table.
    categories: dict[str, dict] = {}
    all_cats: set[str] = set()
    all_cats.update(cal.estimation_ratio.keys())
    all_cats.update(cal.contours.keys())
    for (cat, _bucket) in cal.overrun.keys():
        all_cats.add(cat)
    # Also include all canonical-readiness cats so substrate shows its
    # «work-ready / social-ready» surface даже без completion data.
    from core.category_readiness import CANONICAL_CATEGORIES
    readiness = getattr(rt, "category_readiness", None)
    if readiness is not None:
        all_cats.update(CANONICAL_CATEGORIES)
    current_chem = rt.loop.state.chem
    for cat in sorted(all_cats):
        entry: dict[str, Any] = {"category": cat}
        stats = cal.estimation_ratio_stats(cat)
        if stats is not None:
            entry["count"] = stats["count"]
            entry["ratio_mean"] = stats["mean_ratio"]
            entry["stdev_log"] = stats["stdev_log"]
        if cat in cal.contours:
            entry["contours"] = dict(cal.contours[cat])
        overrun_by_bucket: dict[str, float] = {}
        for (c, b), rate in cal.overrun.items():
            if c == cat:
                overrun_by_bucket[b] = float(rate)
        if overrun_by_bucket:
            entry["overrun_by_bucket"] = overrun_by_bucket
        # Substrate's readiness ∈ [0, 1] at current chem state (canonical
        # cats only — formula must exist).
        if readiness is not None and cat in CANONICAL_CATEGORIES:
            try:
                entry["readiness"] = readiness.readiness(cat, current_chem)
                entry["readiness_obs_count"] = readiness.observation_count(cat)
            except Exception:
                swallowed()
        categories[cat] = entry

    # 4F counts + timeline. Returns up к 50 most recent 4F entries с phase
    # signature so client can re-sort by similarity к current substrate
    # state (Chunk 8c).
    by_day: dict[str, dict[str, int]] = {}
    recent: list[dict] = []
    now_wall = _time.time()
    for entry in rt.action_log.recent(500):  # cap scan size
        action = entry.action or ""
        if not action.startswith("4f_"):
            continue
        label = action[3:]  # fight / flight / freeze
        day_key = _dt.date.today().isoformat()  # snapshot ALL (sim time)
        day_bucket = by_day.setdefault(day_key, {
            "fight": 0, "flight": 0, "freeze": 0,
        })
        day_bucket[label] = day_bucket.get(label, 0) + 1
        if len(recent) < 50:
            recent.append({
                "label": label,
                "ts": entry.ts,
                "tick": entry.tick,
                "sync_regime": entry.sync_regime,
                "pattern_health": entry.pattern_health,
                "phase_signature": entry.phase_signature,
            })
    # totals across captured entries.
    totals = {"fight": 0, "flight": 0, "freeze": 0}
    for day_counts in by_day.values():
        for lbl, n in day_counts.items():
            totals[lbl] = totals.get(lbl, 0) + n

    # Substrate's 4F narrative — recent meta_reflection nodes (via=4f_journal).
    # Companion paradigm: substrate говорит ОТ себя что замечает за собой
    # после периодического `maybe_reflect_on_4f_patterns` (process/introspection.py).
    narrative: list[dict] = []
    for n in reversed(rt.graph.nodes):  # newest-first
        if n.type != "meta_reflection" or n.scope != "graph":
            continue
        if n.extras.get("via") != "4f_journal":
            continue
        narrative.append({
            "node_id": n.id,
            "text": n.text,
            "created_at": n.created_at,
            "counts": n.extras.get("counts"),
            "regime_tally": n.extras.get("regime_tally"),
            "events_n": n.extras.get("events_n"),
        })
        if len(narrative) >= 5:
            break

    # Substrate's evening diary — meta_reflection nodes (via=evening_briefing)
    # от `maybe_evening_briefing`. The day's recap, surfaced когда user looks
    # (also posted to chat that evening). Companion paradigm: lives its life.
    day_narrative: list[dict] = []
    for n in reversed(rt.graph.nodes):  # newest-first
        if n.type != "meta_reflection" or n.scope != "graph":
            continue
        if n.extras.get("via") != "evening_briefing":
            continue
        day_narrative.append({
            "node_id": n.id,
            "text": n.text,
            "created_at": n.created_at,
            "date": n.extras.get("date"),
            "named_state": n.extras.get("named_state"),
            "valence_mean": n.extras.get("valence_mean"),
            "completed_count": n.extras.get("completed_count"),
        })
        if len(day_narrative) >= 7:
            break

    # Current substrate phase signature — client uses for similarity sort.
    current_phases: list = []
    try:
        if hasattr(rt.substrate, "timewaves"):
            tw_phases = rt.substrate.timewaves.phases()
            current_phases = list(tw_phases) if tw_phases is not None else []
    except Exception:
        swallowed()

    return jsonify({
        "categories": list(categories.values()),
        "fourf": {
            "totals": totals,
            "by_day": by_day,
            "recent": recent,
            "current_phases": current_phases,
        },
        "narrative": narrative,
        "day_narrative": day_narrative,
    })


@bp.route("/api/briefing/morning", methods=["GET"])
def api_briefing_morning():
    """Regime-driven morning briefing (Phase 3f) — which active goals to
    surface, shaped by the substrate's current state. REST → skip;
    FLOW → ambitious; PROTECT/CONFESS → gentle + decompose hints."""
    return jsonify(get_runtime().morning_briefing())


@bp.route("/api/briefing/evening", methods=["GET"])
def api_briefing_evening():
    """On-demand evening recap — composes the day's reflection via the LLM from
    today's lived trajectory. Manual call BYPASSES the autonomic time/once/
    sample gates (the hook posts it once per evening); LLM is still required.
    Returns {text, ...meta} or {skip: reason}."""
    import datetime as _dt

    from process.introspection import _evening_recap
    rt = get_runtime()
    try:
        if not rt._llm_active():
            return jsonify({"skip": "llm_inactive"})
    except Exception:
        return jsonify({"skip": "llm_inactive"})
    today_iso = _dt.datetime.now().date().isoformat()
    try:
        days = rt.daily_chem_log.recent(days=1)
    except Exception:
        return jsonify({"skip": "no_day_yet"})
    today = next((d for d in days if d.get("date") == today_iso), None)
    if today is None:
        return jsonify({"skip": "no_day_yet"})
    recap = _evening_recap(rt, today)
    if recap is None:
        return jsonify({"skip": "compose_failed"})
    text, meta = recap
    return jsonify({"text": text, **meta})


