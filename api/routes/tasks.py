"""tasks routes - split from api/app.py."""
from __future__ import annotations

from flask import Blueprint, Response, jsonify, render_template, request
from typing import Any

from .._core import get_runtime
from utils.swallow import swallowed

bp = Blueprint("tasks", __name__)

def _task_to_dict(t, rt: Any | None = None) -> dict:
    import time as _time
    from process.task_power import estimate_task_cost
    from process.tasks import task_pull
    out = {
        "id": t.id,
        "text": t.text,
        "type": t.type,
        "created_at": t.created_at,
        **t.extras,
    }
    # Pull — the task's claim on attention, ONE formula over its own data
    # (Zeigarnik openness × deadline/interest/volume/started). The UI's glowing
    # ember + sort-by-pull ride this number; a terminal task fades to its
    # settled charge. See process/tasks.task_pull.
    out["charge"] = task_pull(t, _time.time())
    # Static cost present once Power inputs estimated (V present).
    if "V" in t.extras:
        out["cost"] = estimate_task_cost(t)
    # Per-category calibration hint (Chunk 7b) — surface ratio_mean +
    # effective_minutes when the category has enough completions. Cheap
    # dict lookup — caller passes rt; without it, skip enrichment.
    if rt is not None:
        cat = t.extras.get("category")
        cal = getattr(rt, "category_calibration", None)
        if cal is not None and cat is not None:
            stats = cal.estimation_ratio_stats(cat)
            if stats is not None and stats["count"] > 0:
                ratio = float(stats["mean_ratio"])
                out["category_ratio_mean"] = ratio
                out["category_ratio_count"] = stats["count"]
                base_min = t.extras.get("base_minutes")
                if base_min is not None:
                    try:
                        out["effective_minutes_est"] = int(
                            round(float(base_min) * ratio)
                        )
                    except (TypeError, ValueError):
                        swallowed()
        # Per-category readiness chip (decision #4) — substrate's «am I
        # в right chem state для this cat?». Canonical-cats only.
        readiness_obj = getattr(rt, "category_readiness", None)
        if readiness_obj is not None and cat is not None:
            try:
                from core.category_readiness import CANONICAL_CATEGORIES
                if cat in CANONICAL_CATEGORIES:
                    out["category_readiness"] = readiness_obj.readiness(
                        cat, rt.loop.state.chem,
                    )
            except Exception:
                swallowed()
        # Historical 4F tag (Chunk 8e) — if а 4f_* action_log entry has
        # similar phase signature к this task's phases_at_creation, surface
        # «substrate помнит freeze в похожем состоянии». Circular similarity
        # over phase signatures — paradigm-pure (already the universal
        # address space).
        phases = t.extras.get("phases_at_creation")
        if phases:
            try:
                results = rt.action_log.query_similar(
                    phases, k=10, metric="circular", exclude_action="drive",
                )   # drive entries key on perception (same 5-d shape) AND flood the log at frame rate —
                #     they'd crowd the k=10 so a 4f_* match never surfaces
            except Exception:
                results = []
            # Filter only к 4f_* entries; pick best.
            for _idx, sim, entry in results:
                if entry.action.startswith("4f_"):
                    out["historical_4f"] = {
                        "label": entry.action[3:],
                        "similarity": round(float(sim), 3),
                        "tick": entry.tick,
                    }
                    break
    return out


@bp.route("/api/tasks", methods=["GET"])
def api_tasks_list():
    """Query: status, category, origin (default user), deadline_before_ts,
    limit. Returns {tasks: [...]}."""
    from process.tasks import ORIGIN_USER, list_tasks
    rt = get_runtime()
    status = request.args.get("status") or None
    category = request.args.get("category") or None
    origin = request.args.get("origin") or ORIGIN_USER
    if origin == "all":
        origin = None
    dl_raw = request.args.get("deadline_before_ts")
    deadline_before_ts = float(dl_raw) if dl_raw else None
    limit_raw = request.args.get("limit")
    limit = int(limit_raw) if limit_raw else None
    items = list_tasks(
        rt.graph, status=status, category=category, origin=origin,
        deadline_before_ts=deadline_before_ts, limit=limit,
    )
    return jsonify({"tasks": [_task_to_dict(t, rt) for t in items]})


def _maybe_plan_task(rt, tid: int) -> dict | None:
    """Auto day-plan a freshly-added task if it's too big for one peak day —
    baddle proposes a multi-day split (the debut behaviour of its voice).
    Stores the plan in extras["day_plan"]; announces it at a volume gated by
    substrate.assertiveness. Returns the plan (or None if no split needed)."""
    from process import task_planning
    from process.self_goals import VOICE_SILENT, voice_level
    node = rt.graph.get_node(tid)
    if node is None:
        return None
    bm = node.extras.get("base_minutes")
    try:
        bm = float(bm) if bm is not None else None
    except (TypeError, ValueError):
        bm = None
    if not bm or bm <= task_planning.PEAK_DAY_FOCUS_MIN:
        return None  # fits in a single peak day — no split needed
    plan = task_planning.plan_task_across_days(
        bm, deadline_ts=node.extras.get("deadline_ts"),
        weekend_ok=bool(node.extras.get("weekend_ok")),
    )
    node.extras["day_plan"] = plan
    lvl = voice_level(getattr(rt.substrate, "assertiveness", 0.5))
    if lvl != VOICE_SILENT:
        first = plan["sessions"][0] if plan["sessions"] else None
        today_part = f"сегодня {first['minutes']}м" if first else ""
        head = ("за день не закрыть и к сроку не успеть даже разбив"
                if not plan["fits"] else "за день не закрыть")
        try:
            rt._emit_event("plan_proposed", {
                "task_id": tid, "days": plan["days"], "fits": plan["fits"],
                "level": lvl,
                "text": f"{head} — раскидал на {plan['days']} дн ({today_part}).",
            })
        except Exception:
            swallowed()
    return plan


@bp.route("/api/tasks", methods=["POST"])
def api_tasks_add():
    """Body: {text, category?, complexity?, base_minutes?, deadline_ts?,
    parent_goal_ids?, v?, u?, interest?, contours?, origin?}."""
    from process.tasks import ORIGIN_USER, add_task
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "text required"}), 400
    rt = get_runtime()
    try:
        tid = add_task(
            rt.graph, text,
            category=data.get("category"),
            complexity=data.get("complexity"),
            base_minutes=data.get("base_minutes"),
            deadline_ts=data.get("deadline_ts"),
            parent_goal_ids=data.get("parent_goal_ids"),
            v=data.get("v") if data.get("v") is not None else data.get("V"),
            u=data.get("u") if data.get("u") is not None else data.get("U"),
            interest=data.get("interest"),
            contours=data.get("contours"),
            origin=data.get("origin") or ORIGIN_USER,
            weekend_ok=bool(data.get("weekend_ok")),
        )
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    day_plan = _maybe_plan_task(rt, tid)
    return jsonify({"ok": True, "task_id": tid, "day_plan": day_plan})


@bp.route("/api/tasks/active", methods=["GET"])
def api_tasks_active():
    """Current in_progress task + server-computed elapsed_seconds — powers
    the task-runner live timer без client clock skew. Returns {task: null}
    when nothing running, else {task: {...}, elapsed_seconds}.

    elapsed = accumulated_seconds + (now − last_start_ts). If multiple
    in_progress (shouldn't happen), returns the most recently started.
    """
    import time as _time
    from process.tasks import ORIGIN_USER, STATUS_IN_PROGRESS, list_tasks
    rt = get_runtime()
    running = list_tasks(rt.graph, status=STATUS_IN_PROGRESS, origin=ORIGIN_USER)
    if not running:
        return jsonify({"task": None})
    # Most recently started wins.
    running.sort(
        key=lambda n: float(n.extras.get("last_start_ts") or 0.0), reverse=True,
    )
    node = running[0]
    accum = float(node.extras.get("accumulated_seconds") or 0.0)
    last_start = node.extras.get("last_start_ts")
    elapsed = accum
    if last_start is not None:
        try:
            elapsed = accum + max(0.0, _time.time() - float(last_start))
        except (TypeError, ValueError):
            elapsed = accum
    return jsonify({
        "task": _task_to_dict(node, rt),
        "elapsed_seconds": round(elapsed, 1),
    })


@bp.route("/api/tasks/stats", methods=["GET"])
def api_tasks_stats():
    from process.tasks import task_stats
    rt = get_runtime()
    origin = request.args.get("origin")
    if origin == "all":
        origin = None
    return jsonify(task_stats(rt.graph, origin=origin))


@bp.route("/api/tasks/backlog-for-day", methods=["GET"])
def api_tasks_backlog():
    """Query: date (YYYY-MM-DD), origin. Returns priority-sorted backlog."""
    from process.tasks import ORIGIN_USER, list_backlog_for_day
    rt = get_runtime()
    target_date = request.args.get("date") or None
    origin = request.args.get("origin") or ORIGIN_USER
    if origin == "all":
        origin = None
    items = list_backlog_for_day(
        rt.graph, target_date=target_date, origin=origin,
    )
    return jsonify({"tasks": [_task_to_dict(t, rt) for t in items]})


@bp.route("/api/tasks/select-for-day", methods=["GET"])
def api_tasks_select_for_day():
    """Capacity-aware daily pick. Query: date, max_count, origin."""
    from process.capacity_policy import get_policy
    from process.tasks import ORIGIN_USER, select_tasks_for_day
    rt = get_runtime()
    target_date = request.args.get("date") or None
    origin = request.args.get("origin") or ORIGIN_USER
    if origin == "all":
        origin = None
    max_count_raw = request.args.get("max_count")
    max_count = int(max_count_raw) if max_count_raw else None
    pressure = rt._smoothed_capacity_pressure()
    headroom = float(get_policy(rt.loop.state)["headroom_factor"])
    bias = rt._task_complexity_bias()
    items = select_tasks_for_day(
        rt.graph, pressure, headroom_factor=headroom,
        max_count=max_count, target_date=target_date, origin=origin,
        complexity_bias=bias,
    )
    return jsonify({
        "tasks": [_task_to_dict(t, rt) for t in items],
        "pressure": pressure,
        "sync_regime": rt._current_sync_regime(),
        "complexity_bias": bias,
    })


@bp.route("/api/tasks/portfolio", methods=["GET"])
def api_tasks_portfolio():
    """Multi-day schedule across ALL active user tasks — a rhythm-shaped daily
    focus budget allocated across competing tasks. Concentrate-vs-spread comes
    от the substrate regime (FLOW → deep-focus one; else spread)."""
    from process.task_planning import plan_portfolio
    from process.tasks import LIVE_STATUSES, ORIGIN_USER, list_tasks
    rt = get_runtime()
    regime = rt._current_sync_regime()
    concentrate = (regime == "FLOW")
    tasks = []
    for n in list_tasks(rt.graph, origin=ORIGIN_USER):
        if n.extras.get("status") not in LIVE_STATUSES:
            continue
        bm = n.extras.get("base_minutes")
        if not bm:
            continue
        accum_min = float(n.extras.get("accumulated_seconds") or 0.0) / 60.0
        remaining = max(0.0, float(bm) - accum_min)
        if remaining <= 0:
            continue
        tasks.append({
            "id": n.id, "text": n.text, "remaining_minutes": remaining,
            "deadline_ts": n.extras.get("deadline_ts"),
            "interest": float(n.extras.get("interest") or 0.5),
            "weekend_ok": bool(n.extras.get("weekend_ok")),
        })
    plan = plan_portfolio(tasks, concentrate=concentrate)
    plan["sync_regime"] = regime
    plan["concentrate_reason"] = (
        "FLOW → глубокий фокус на одной задаче" if concentrate
        else f"{regime} → распределяю по нескольким"
    )
    plan["task_count"] = len(tasks)
    return jsonify(plan)


@bp.route("/api/tasks/<int:tid>/plan", methods=["POST"])
def api_task_plan_edit(tid: int):
    """Edit or regenerate a task's day_plan. Body:
    {action:"set", sessions:[{date, minutes}]} → user-adjusted plan
    (adjust / remove / move days); {action:"replan"} → fresh auto plan."""
    from process import task_planning
    rt = get_runtime()
    node = rt.graph.get_node(tid)
    if node is None or node.type != "task":
        return jsonify({"error": "task not found"}), 404
    data = request.get_json(silent=True) or {}
    if data.get("action") == "replan":
        bm = node.extras.get("base_minutes")
        plan = None
        if bm:
            plan = task_planning.plan_task_across_days(
                float(bm), deadline_ts=node.extras.get("deadline_ts"),
                weekend_ok=bool(node.extras.get("weekend_ok")),
            )
        node.extras["day_plan"] = plan
        node.extras.pop("plan_user_adjusted", None)
        return jsonify({"ok": True, "day_plan": plan})
    plan = task_planning.rebuild_plan(
        data.get("sessions") or [],
        total_minutes=node.extras.get("base_minutes") or 0,
    )
    node.extras["day_plan"] = plan
    node.extras["plan_user_adjusted"] = True
    return jsonify({"ok": True, "day_plan": plan})


@bp.route("/api/tasks/suggest-power", methods=["POST"])
def api_tasks_suggest_power():
    """Body: {text, category?}. LLM-classified V/U + goal coverage."""
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "text required"}), 400
    rt = get_runtime()
    return jsonify(rt.suggest_task_power(text, category=data.get("category")))


@bp.route("/api/tasks/reset-touched", methods=["POST"])
def api_tasks_reset_touched():
    """Clear touched_today flag on all live tasks. Manual / cron trigger."""
    from process.tasks import reset_touched_flags
    rt = get_runtime()
    return jsonify({"ok": True, "cleared": reset_touched_flags(rt.graph)})


@bp.route("/api/tasks/<int:task_id>", methods=["GET"])
def api_tasks_get(task_id: int):
    from process.tasks import get_task
    rt = get_runtime()
    t = get_task(rt.graph, task_id)
    if t is None:
        return jsonify({"error": "task not found"}), 404
    return jsonify({"task": _task_to_dict(t, rt)})


@bp.route("/api/tasks/<int:task_id>/schedule", methods=["POST"])
def api_tasks_schedule(task_id: int):
    """Body: {for_date?: 'YYYY-MM-DD'} (default today)."""
    from process.tasks import schedule_task
    data = request.get_json(silent=True) or {}
    rt = get_runtime()
    if not schedule_task(rt.graph, task_id, for_date=data.get("for_date")):
        return jsonify({"error": "task not found or terminal"}), 404
    return jsonify({"ok": True})


@bp.route("/api/tasks/<int:task_id>/start", methods=["POST"])
def api_tasks_start(task_id: int):
    from process.tasks import start_task
    rt = get_runtime()
    if not start_task(rt.graph, task_id):
        return jsonify({"error": "task not found or terminal"}), 404
    return jsonify({"ok": True})


@bp.route("/api/tasks/<int:task_id>/stop", methods=["POST"])
def api_tasks_stop(task_id: int):
    from process.tasks import stop_task
    rt = get_runtime()
    if not stop_task(rt.graph, task_id):
        return jsonify({"error": "task not in_progress"}), 409
    return jsonify({"ok": True})


@bp.route("/api/tasks/<int:task_id>/touch", methods=["POST"])
def api_tasks_touch(task_id: int):
    """Pause without finishing (V1 «switch» semantics) — sets touched_today.
    Second touch без progress + substrate stress → 4F freeze attribution."""
    rt = get_runtime()
    if not rt.touch_task(task_id):
        return jsonify({"error": "task not in_progress"}), 409
    return jsonify({"ok": True})


@bp.route("/api/tasks/<int:task_id>/complete", methods=["POST"])
def api_tasks_complete(task_id: int):
    rt = get_runtime()
    if not rt.complete_task(task_id):
        return jsonify({"error": "task not found or terminal"}), 404
    return jsonify({"ok": True})


@bp.route("/api/tasks/<int:task_id>/defer", methods=["POST"])
def api_tasks_defer(task_id: int):
    """Body: {new_deadline_ts?: float}."""
    from process.tasks import defer_task
    data = request.get_json(silent=True) or {}
    new_dl = data.get("new_deadline_ts")
    rt = get_runtime()
    if not defer_task(
        rt.graph, task_id,
        new_deadline_ts=float(new_dl) if new_dl is not None else None,
    ):
        return jsonify({"error": "task not found or terminal"}), 404
    return jsonify({"ok": True})


@bp.route("/api/tasks/<int:task_id>/abandon", methods=["POST"])
def api_tasks_abandon(task_id: int):
    """Body: {reason?: str}."""
    data = request.get_json(silent=True) or {}
    rt = get_runtime()
    if not rt.abandon_task(task_id, reason=data.get("reason")):
        return jsonify({"error": "task not found or terminal"}), 404
    return jsonify({"ok": True})


@bp.route("/api/tasks/<int:task_id>/goals", methods=["POST"])
def api_tasks_set_goals(task_id: int):
    """Body: {goal_ids: list[int]}. Replace parent_goal_ids."""
    from process.tasks import set_task_goals
    data = request.get_json(silent=True) or {}
    rt = get_runtime()
    if not set_task_goals(rt.graph, task_id, data.get("goal_ids") or []):
        return jsonify({"error": "task not found"}), 404
    return jsonify({"ok": True})


@bp.route("/api/tasks/<int:task_id>/estimates", methods=["POST"])
def api_tasks_estimates(task_id: int):
    """Body: {v?, u?, interest?, complexity?, contours?, base_minutes?}."""
    from process.tasks import update_task_estimates
    data = request.get_json(silent=True) or {}
    rt = get_runtime()
    if not update_task_estimates(
        rt.graph, task_id,
        v=data.get("v") if data.get("v") is not None else data.get("V"),
        u=data.get("u") if data.get("u") is not None else data.get("U"),
        interest=data.get("interest"),
        complexity=data.get("complexity"),
        contours=data.get("contours"),
        base_minutes=data.get("base_minutes"),
    ):
        return jsonify({"error": "task not found or no valid fields"}), 400
    return jsonify({"ok": True})


@bp.route("/api/tasks/<int:task_id>/edit", methods=["POST"])
def api_tasks_edit(task_id: int):
    """Inline edit from the task list. Body: {text?, category?, base_minutes?}.
    On text change the task is re-embedded so it keeps its semantic address
    (scout pool + RAG gate on the embedding)."""
    from process.tasks import get_task
    data = request.get_json(silent=True) or {}
    rt = get_runtime()
    t = get_task(rt.graph, task_id)
    if t is None:
        return jsonify({"error": "task not found"}), 404
    text = (data.get("text") or "").strip()
    if text and text != t.text:
        t.text = text
        if rt.graph.embedder is not None:
            try:
                emb = rt.graph.embedder(text)
                if emb:
                    t.embedding = emb
            except Exception:
                swallowed()
    if "category" in data:
        t.extras["category"] = data.get("category") or None
    if "deadline_ts" in data:
        dl = data.get("deadline_ts")
        try:
            t.extras["deadline_ts"] = float(dl) if dl else None
        except (TypeError, ValueError):
            t.extras["deadline_ts"] = None
    # Minutes + Power inputs via the canonical updater (defaults / normalization).
    from process.tasks import update_task_estimates
    est = {k: data[k] for k in ("v", "u", "interest", "complexity", "base_minutes")
           if k in data and data[k] is not None}
    if est:
        update_task_estimates(rt.graph, task_id, **est)
    return jsonify({"ok": True})


@bp.route("/api/tasks/<int:task_id>/capacity", methods=["GET"])
def api_tasks_capacity(task_id: int):
    """Capacity verdict for a task — Phase 3e gate, task version."""
    rt = get_runtime()
    return jsonify(rt.task_capacity_check_for_task(task_id))


