"""planning routes - split from api/app.py."""
from __future__ import annotations

from flask import Blueprint, Response, jsonify, render_template, request

from .._core import get_runtime
from utils.swallow import swallowed

bp = Blueprint("planning", __name__)

@bp.route("/api/tasks/day-planning", methods=["GET"])
def api_tasks_day_planning():
    """Distribute today's selected tasks across утро/день/вечер blocks
    by preferred contour (Chunk 11). Substrate-aware: cogload-heavy
    tasks land morning (peak focus), phys midday, affect evening.

    Query: ?date=YYYY-MM-DD, ?origin=user|all.
    Returns {blocks: [{name, label_ru, hour_range, preferred_contour,
    tasks: [task_dict, ...], count}], total_selected, pressure, sync_regime}.
    """
    from process.capacity_policy import get_policy
    from process.tasks import ORIGIN_USER, plan_day_blocks
    from .tasks import _task_to_dict
    rt = get_runtime()
    target_date = request.args.get("date") or None
    origin = request.args.get("origin") or ORIGIN_USER
    if origin == "all":
        origin = None
    pressure = rt._smoothed_capacity_pressure()
    headroom = float(get_policy(rt.loop.state)["headroom_factor"])
    bias = rt._task_complexity_bias()
    regime = rt._current_sync_regime()
    plan = plan_day_blocks(
        rt.graph, pressure, headroom_factor=headroom,
        target_date=target_date, origin=origin,
        complexity_bias=bias,
    )
    # Convert task nodes к dicts (enriched с calibration).
    for block in plan["blocks"]:
        block["tasks"] = [_task_to_dict(t, rt) for t in block["tasks"]]
    return jsonify({
        **plan,
        "pressure": pressure,
        "sync_regime": regime,
    })


_RU_WD = ["пн", "вт", "ср", "чт", "пт", "сб", "вс"]


def _distribution_quality(rhythm: list, contours: dict) -> float:
    """One diagnostic score [0,1] — how well the planned load matches the
    substrate's rhythm AND fits capacity. NOT a planner: it reads what the
    existing planners produced and scores the fit (Igor: «формула как
    диагностика, не движок»). High = work piled on strong-drive days AND no
    contour over its headroom."""
    plans = [r["planned_minutes"] for r in rhythm]
    drives = [r["drive"] for r in rhythm]
    total = sum(plans)
    if total <= 0 or (max(drives) - min(drives)) < 1e-6:
        rhythm_match = 1.0
    else:
        median = sorted(drives)[len(drives) // 2]
        on_strong = sum(p for p, d in zip(plans, drives) if d >= median)
        rhythm_match = on_strong / total          # fraction of work on above-median days
    overload = max([0.0] + [c["load"] - c["capacity"] for c in contours.values()])
    return round(max(0.0, rhythm_match * (1.0 - min(1.0, overload))), 3)


@bp.route("/api/tasks/distribution", methods=["GET"])
def api_tasks_distribution():
    """Unified planning VIEW — rhythm (drive/day) × load (tasks placed by the
    portfolio) × capacity (per-contour) + a completion curve + one quality
    score. Reads the existing planners — no new decision logic — and feeds the
    three «Распределение» graphs (the three pieces of one whole)."""
    import datetime as _dt
    import time as _time
    from process.task_planning import forecast_day_drive, plan_portfolio
    from process.task_power import estimate_task_cost
    from process.tasks import (
        LIVE_STATUSES, ORIGIN_USER, TERMINAL_STATUSES, list_tasks,
    )
    rt = get_runtime()
    horizon = max(3, min(21, int(request.args.get("days", "10") or 10)))
    today = _dt.date.today()

    # Live tasks → portfolio (planned minutes/day) + per-contour cost load.
    ptasks: list[dict] = []
    cost_load = {"phys": 0.0, "affect": 0.0, "cogload": 0.0}
    for n in list_tasks(rt.graph, origin=ORIGIN_USER):
        if n.extras.get("status") not in LIVE_STATUSES:
            continue
        if "V" in n.extras:
            cost = estimate_task_cost(n)
            for c in cost_load:
                cost_load[c] += float(cost.get(c, 0.0))
        bm = n.extras.get("base_minutes")
        if bm:
            accum = float(n.extras.get("accumulated_seconds") or 0.0) / 60.0
            rem = max(0.0, float(bm) - accum)
            if rem > 0:
                ptasks.append({
                    "id": n.id, "text": n.text, "remaining_minutes": rem,
                    "deadline_ts": n.extras.get("deadline_ts"),
                    "interest": float(n.extras.get("interest") or 0.5),
                    "weekend_ok": bool(n.extras.get("weekend_ok")),
                })
    regime = rt._current_sync_regime()
    portfolio = plan_portfolio(ptasks, concentrate=(regime == "FLOW"))
    planned = {d["date"]: d["total"] for d in portfolio.get("schedule", [])}

    rhythm = [{
        "date": (today + _dt.timedelta(days=i)).isoformat(),
        "weekday": _RU_WD[(today + _dt.timedelta(days=i)).weekday()],
        "drive": round(forecast_day_drive(today + _dt.timedelta(days=i)), 3),
        "planned_minutes": int(planned.get((today + _dt.timedelta(days=i)).isoformat(), 0)),
    } for i in range(horizon)]

    pressure = rt._smoothed_capacity_pressure()
    contours = {
        c: {"load": round(cost_load[c], 3),
            "capacity": round(max(0.0, 1.0 - float(pressure.get(c, 0.0))), 3)}
        for c in cost_load
    }

    # Completion curve — terminal tasks grouped by their terminal date (last 7d).
    comp: dict[str, dict] = {}
    earliest = today - _dt.timedelta(days=6)
    for n in rt.graph.committed_nodes():
        if n.type != "task":
            continue
        st = n.extras.get("status")
        if st not in TERMINAL_STATUSES:
            continue
        raw = n.extras.get("done_ts") or n.extras.get("abandoned_ts")
        try:
            dd = _dt.datetime.fromisoformat(raw).date() if raw else None
        except (TypeError, ValueError):
            dd = None
        if dd is None or dd < earliest or dd > today:
            continue
        b = comp.setdefault(dd.isoformat(), {"completed": 0, "abandoned": 0, "minutes": 0.0})
        b["completed" if st == "done" else "abandoned"] += 1
        b["minutes"] += float(n.extras.get("accumulated_seconds") or 0.0) / 60.0
    completion = []
    for i in range(6, -1, -1):
        d = (today - _dt.timedelta(days=i))
        c = comp.get(d.isoformat(), {"completed": 0, "abandoned": 0, "minutes": 0.0})
        completion.append({
            "date": d.isoformat(), "weekday": _RU_WD[d.weekday()],
            "completed": c["completed"], "abandoned": c["abandoned"],
            "minutes": round(c["minutes"], 1),
        })

    # Adherence — following the recurring habits + holding the constraints
    # (the restored V1 weekly-review piece). Reads the instance/violation logs.
    import time as _time
    from process.goals import list_goals
    _now = _time.time()
    _w1, _w2 = _now - 7 * 86400, _now - 14 * 86400
    habits_adh = [{
        "text": (g.text or "")[:48],
        "this_week": sum(1 for ts in (g.extras.get("instance_log") or []) if ts >= _w1),
        "prev_week": sum(1 for ts in (g.extras.get("instance_log") or []) if _w2 <= ts < _w1),
        "schedule": g.extras.get("schedule") or "",
    } for g in list_goals(rt.graph, status="active", kind="recurring")]
    constraints_adh = [{
        "text": (g.text or "")[:48],
        "violations_week": sum(1 for ts in (g.extras.get("violation_log") or []) if ts >= _w1),
        "polarity": g.extras.get("polarity") or "avoid",
    } for g in list_goals(rt.graph, status="active", kind="constraint")]

    return jsonify({
        "rhythm": rhythm, "contours": contours, "completion": completion,
        "adherence": {"habits": habits_adh, "constraints": constraints_adh},
        "quality": _distribution_quality(rhythm, contours),
        "sync_regime": regime, "task_count": len(ptasks),
    })


@bp.route("/api/tasks/timeline", methods=["GET"])
def api_tasks_timeline():
    """Daily activity timeline — что делал вечером / за неделю (Chunk 9a).

    Walks completed / abandoned / touched / still-in-progress tasks within
    the lookback window, groups by local date, computes day-level totals
    (completed_count · abandoned_count · total_minutes · category breakdown).

    Query: ?days=<int> — lookback window in days (default 7, max 30).
           ?origin=user (default) | substrate | all.

    Returns {days: [{date, events: [...], totals: {...}}, ...]}.
    """
    import datetime as _dt
    from process.tasks import ORIGIN_USER
    rt = get_runtime()
    days_raw = request.args.get("days", "7")
    try:
        days = max(1, min(30, int(days_raw)))
    except ValueError:
        days = 7
    origin = request.args.get("origin") or ORIGIN_USER
    if origin == "all":
        origin = None

    today = _dt.date.today()
    earliest = today - _dt.timedelta(days=days - 1)

    def _parse_iso(s):
        if not s:
            return None
        try:
            return _dt.datetime.fromisoformat(s)
        except (TypeError, ValueError):
            return None

    def _local_date(dt):
        if dt is None:
            return None
        if dt.tzinfo is not None:
            dt = dt.astimezone().replace(tzinfo=None)
        return dt.date()

    # Collect events per-task. One task can contribute multiple events
    # (created, touched, completed) but most relevant is the terminal one.
    by_day: dict[str, dict] = {}

    def _day_bucket(date_obj):
        key = date_obj.isoformat()
        b = by_day.setdefault(key, {
            "date": key,
            "events": [],
            "totals": {
                "completed_count": 0, "abandoned_count": 0,
                "deferred_count": 0, "touched_count": 0,
                "in_progress_count": 0,
                "total_minutes": 0.0,
                "by_category": {},
            },
        })
        return b

    for n in rt.graph.committed_nodes():
        if n.type != "task":
            continue
        if origin is not None and n.extras.get("origin", ORIGIN_USER) != origin:
            continue

        status = n.extras.get("status")
        cat = n.extras.get("category") or "_none"
        accum_min = float(n.extras.get("accumulated_seconds") or 0.0) / 60.0

        # Pick the event timestamp by status (terminal preferred).
        event_dt = None
        event_kind = None
        if status == "done":
            event_dt = _parse_iso(n.extras.get("done_ts"))
            event_kind = "completed"
        elif status == "abandoned":
            event_dt = _parse_iso(n.extras.get("abandoned_ts"))
            event_kind = "abandoned"
        elif status == "deferred":
            event_dt = _parse_iso(n.extras.get("deferred_ts"))
            event_kind = "deferred"
        elif status == "in_progress":
            ls = n.extras.get("last_start_ts")
            if ls is not None:
                try:
                    event_dt = _dt.datetime.fromtimestamp(float(ls))
                except (TypeError, ValueError, OSError):
                    event_dt = None
            event_kind = "in_progress"
        else:
            # backlog / scheduled — surface если touched_today fired.
            tt = n.extras.get("last_touched_ts")
            if tt:
                event_dt = _parse_iso(tt)
                event_kind = "touched"

        d = _local_date(event_dt)
        if d is None or d < earliest or d > today:
            continue

        bucket = _day_bucket(d)
        bucket["events"].append({
            "task_id": n.id,
            "text": n.text,
            "category": n.extras.get("category"),
            "kind": event_kind,
            "ts": event_dt.isoformat() if event_dt else None,
            "minutes": round(accum_min, 1),
            "base_minutes": n.extras.get("base_minutes"),
            "abandon_reason": n.extras.get("abandon_reason"),
        })

        t = bucket["totals"]
        if event_kind == "completed":
            t["completed_count"] += 1
        elif event_kind == "abandoned":
            t["abandoned_count"] += 1
        elif event_kind == "deferred":
            t["deferred_count"] += 1
        elif event_kind == "touched":
            t["touched_count"] += 1
        elif event_kind == "in_progress":
            t["in_progress_count"] += 1
        t["total_minutes"] += accum_min
        cat_bucket = t["by_category"].setdefault(cat, {
            "count": 0, "minutes": 0.0,
        })
        cat_bucket["count"] += 1
        cat_bucket["minutes"] += accum_min

    # Build response — descending by date, gaps included as empty days.
    days_list = []
    for i in range(days):
        d = today - _dt.timedelta(days=i)
        key = d.isoformat()
        bucket = by_day.get(key)
        if bucket is None:
            days_list.append({
                "date": key,
                "events": [],
                "totals": {
                    "completed_count": 0, "abandoned_count": 0,
                    "deferred_count": 0, "touched_count": 0,
                    "in_progress_count": 0,
                    "total_minutes": 0.0,
                    "by_category": {},
                },
            })
        else:
            # Sort events within day by timestamp (most recent first).
            bucket["events"].sort(
                key=lambda e: e.get("ts") or "", reverse=True,
            )
            bucket["totals"]["total_minutes"] = round(
                bucket["totals"]["total_minutes"], 1,
            )
            for cat_b in bucket["totals"]["by_category"].values():
                cat_b["minutes"] = round(cat_b["minutes"], 1)
            days_list.append(bucket)

    return jsonify({"days": days_list, "window_days": days})


@bp.route("/api/activity", methods=["POST"])
def api_activity():
    """Activity intent router — free-form text «делаю X / закончил X / пауза»
    → task lifecycle action. Auto-creates new task if no fuzzy match on start.

    Body: {text, intent?, category?, base_minutes?}.
      intent ∈ {"start", "pause", "done"} — auto-detected if omitted.

    Returns {ok, action, task_id, matched, created, task_text}.
    """
    from process.activity import route_activity
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "text required"}), 400
    rt = get_runtime()
    result = route_activity(
        rt, text,
        intent=data.get("intent"),
        category=data.get("category"),
        base_minutes=data.get("base_minutes"),
    )
    try:
        rt._mark_user_activity()
    except Exception:
        swallowed()
    return jsonify(result)


