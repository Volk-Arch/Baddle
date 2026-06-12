"""planning routes - split from api/app.py."""
from __future__ import annotations

from flask import Blueprint, Response, jsonify, render_template, request

from .._core import get_runtime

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

    for n in rt.graph.nodes:
        if n.type != "task" or n.scope != "graph":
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
        pass
    return jsonify(result)


