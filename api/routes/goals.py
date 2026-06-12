"""goals routes - split from api/app.py."""
from __future__ import annotations

from flask import Blueprint, Response, jsonify, render_template, request

from .._core import get_runtime

bp = Blueprint("goals", __name__)

def _goal_to_dict(g) -> dict:
    from process.goals import goal_belief
    from process.task_power import estimate_task_cost
    return {
        "id": g.id, "text": g.text, "type": g.type,
        "created_at": g.created_at,
        "belief": goal_belief(g),
        # Static per-contour Power cost (Phase 3e). V/U/interest/contours +
        # realized_cost ride along via **g.extras.
        "cost": estimate_task_cost(g),
        **g.extras,
    }


@bp.route("/api/goals", methods=["GET"])
def api_goals_list():
    from process.goals import list_goals
    rt = get_runtime()
    status = request.args.get("status")
    kind = request.args.get("kind")
    limit_raw = request.args.get("limit")
    limit = int(limit_raw) if limit_raw else None
    goals = list_goals(rt.graph, status=status, limit=limit, kind=kind)
    out = []
    for g in goals:
        d = _goal_to_dict(g)
        # Active goals carry a live capacity verdict (Phase 3e) — the
        # static cost gated against current per-contour pressure + regime.
        if g.extras.get("status") == "active":
            d["capacity"] = rt.task_capacity_check(g.id)
        out.append(d)
    return jsonify({"goals": out})


@bp.route("/api/goals", methods=["POST"])
def api_goals_add():
    from process.goals import add_goal
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "text required"}), 400
    rt = get_runtime()
    deadline_ts = data.get("deadline_ts")
    if deadline_ts is not None:
        deadline_ts = float(deadline_ts)
    completion_delta = data.get("completion_delta")
    # Power vector (Phase 3e) — optional; add_goal seeds defaults.
    power_kw: dict = {}
    for key in ("v", "u", "interest"):
        if data.get(key) is not None:
            power_kw[key] = float(data[key])
    if data.get("contours") is not None:
        power_kw["contours"] = data["contours"]
    gid = add_goal(
        rt.graph, text,
        deadline_ts=deadline_ts,
        completion_delta=completion_delta,
        kind=data.get("kind", "oneshot"),
        schedule=data.get("schedule"),
        polarity=data.get("polarity"),
        category=data.get("category"),
        **power_kw,
    )
    return jsonify({"ok": True, "goal_id": gid})


@bp.route("/api/goals/<int:goal_id>/instance", methods=["POST"])
def api_goals_instance(goal_id: int):
    """Recurring goal — record one kept instance («сделал привычку»)."""
    return jsonify({"ok": get_runtime().record_goal_instance(goal_id)})


@bp.route("/api/goals/<int:goal_id>/violation", methods=["POST"])
def api_goals_violation(goal_id: int):
    """Constraint goal — record one violation («нарушил границу»)."""
    return jsonify({"ok": get_runtime().record_goal_violation(goal_id)})


@bp.route("/api/goals/stats", methods=["GET"])
def api_goals_stats():
    from process.goals import goal_stats
    return jsonify(goal_stats(get_runtime().graph))


@bp.route("/api/goals/<int:goal_id>/complete", methods=["POST"])
def api_goals_complete(goal_id: int):
    # Layer 4 wrapper: outcome Hebbian + SSE emit
    return jsonify({"ok": get_runtime().complete_goal(goal_id)})


@bp.route("/api/goals/<int:goal_id>/miss", methods=["POST"])
def api_goals_miss(goal_id: int):
    """Manual miss trigger (auto-miss fires from tick check_deadlines)."""
    # Layer 4 wrapper: force-disrupt + SSE emit
    return jsonify({"ok": get_runtime().miss_goal(goal_id)})


# ── Tasks (V1 goal/task port — Chunk 3) ───────────────────────────────────


