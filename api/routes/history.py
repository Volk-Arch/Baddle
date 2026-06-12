"""history routes - split from api/app.py."""
from __future__ import annotations

from flask import Blueprint, Response, jsonify, render_template, request

from .._core import get_runtime

bp = Blueprint("history", __name__)

@bp.route("/api/substrate/search-days", methods=["GET"])
def api_substrate_search_days():
    """«Search by state» — find days matching а named_state OR chem-axis
    range filter (closes H. Daily summary). Derives each day's dominant
    named_state от DailyChemLog chem_means via the same fuzzy formulas
    used live (`core.projections._named_state_memberships`).

    Query (одно из):
      ?named_state=flow      — days где derived dominant state == flow
      ?axis=valence&min=0.3  — days где that mean ≥ min (axis ∈ valence /
                                energy / balance / da / 5ht / ne / ach / gaba)
      ?axis=balance&max=0.5  — days где that mean ≤ max
    Plus ?days=<1..60> (default 30) window.

    Returns {matches: [{date, named_state, chem_means, energy_mean,
    valence_mean, balance_mean, completed_count}], filter: {...}, scanned}.
    """
    import numpy as _np
    from core.projections import _named_state_memberships
    rt = get_runtime()
    days_raw = request.args.get("days", "30")
    try:
        days = max(1, min(60, int(days_raw)))
    except ValueError:
        days = 30
    want_state = (request.args.get("named_state") or "").strip().lower() or None
    axis = (request.args.get("axis") or "").strip().lower() or None
    min_v = request.args.get("min")
    max_v = request.args.get("max")
    try:
        min_v = float(min_v) if min_v is not None else None
    except ValueError:
        min_v = None
    try:
        max_v = float(max_v) if max_v is not None else None
    except ValueError:
        max_v = None

    # Axis name → which daily field / chem index.
    _CHEM_IDX = {"da": 0, "5ht": 1, "ne": 2, "ach": 3, "gaba": 4}

    def _derive_state(chem_means):
        try:
            memb = _named_state_memberships(_np.asarray(chem_means, dtype=float))
            return max(memb.items(), key=lambda kv: float(kv[1]))[0]
        except Exception:
            return None

    def _axis_value(entry, chem_means):
        if axis in ("valence", "energy", "balance"):
            return entry.get(f"{axis}_mean")
        if axis in _CHEM_IDX:
            idx = _CHEM_IDX[axis]
            if len(chem_means) > idx:
                return float(chem_means[idx])
        return None

    entries = rt.daily_chem_log.recent(days=days)
    matches = []
    for e in entries:
        chem_means = e.get("chem_means") or [0.0] * 5
        state = _derive_state(chem_means)
        ok = True
        if want_state is not None:
            ok = (state == want_state)
        elif axis is not None:
            val = _axis_value(e, chem_means)
            if val is None:
                ok = False
            else:
                if min_v is not None and val < min_v:
                    ok = False
                if max_v is not None and val > max_v:
                    ok = False
        if ok:
            matches.append({
                "date": e.get("date"),
                "named_state": state,
                "chem_means": chem_means,
                "energy_mean": e.get("energy_mean"),
                "valence_mean": e.get("valence_mean"),
                "balance_mean": e.get("balance_mean"),
                "completed_count": e.get("completed_count"),
            })
    return jsonify({
        "matches": matches,
        "filter": {
            "named_state": want_state, "axis": axis,
            "min": min_v, "max": max_v, "days": days,
        },
        "scanned": len(entries),
    })


@bp.route("/api/events/history", methods=["GET"])
def api_events_history():
    """Compressed daily event summaries — substrate's «week+ event history»
    (event_compressor cold tier). Hot _recent_events buffer caps ~100, this
    surfaces the folded older history.

    Query: ?days=<1..60> (default 7).
    Returns {days: <window>, entries: [{date, events_total, events_by_kind,
    coherence_mean, interventions_total, interventions_by_reason,
    notable: [...]}, ...]}.
    """
    rt = get_runtime()
    days_raw = request.args.get("days", "7")
    try:
        days = max(1, min(60, int(days_raw)))
    except ValueError:
        days = 7
    entries = rt.event_compressor.recent_days(days=days)
    return jsonify({"days": days, "entries": entries})


@bp.route("/api/goals/changelog", methods=["GET"])
def api_goals_changelog():
    """baddle's recent volitional life — own goals set/closed, plans proposed,
    actions taken in the user's world — as a read-only, newest-first change-log
    (the Goals tab's quiet record). Query: ?limit=<1..100> (default 30)."""
    rt = get_runtime()
    try:
        limit = max(1, min(100, int(request.args.get("limit", "30"))))
    except ValueError:
        limit = 30
    from process.self_goals import lifecycle_log
    return jsonify({"entries": lifecycle_log(rt, limit=limit)})


@bp.route("/api/substrate/daily-trends", methods=["GET"])
def api_substrate_daily_trends():
    """Substrate's chem-axis trajectory over days (Chunk 12). Walks
    rt.daily_chem_log finalized + live entries within window. Empty days
    NOT filled here — client renders gaps от date arithmetic.

    Query: ?days=<1..60> (default 7).
    Returns {days: <window>, entries: [{date, chem_means, energy_mean,
    valence_mean, balance_mean, sample_count, completed_count}, ...]}.
    """
    rt = get_runtime()
    days_raw = request.args.get("days", "7")
    try:
        days = max(1, min(60, int(days_raw)))
    except ValueError:
        days = 7
    entries = rt.daily_chem_log.recent(days=days)
    return jsonify({
        "days": days,
        "entries": entries,
    })


