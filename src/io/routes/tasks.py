"""Task endpoints — /tasks/* (W12 part А Phase 2).

POST /tasks/add                      создать
POST /tasks/<id>/schedule            на день
POST /tasks/<id>/start               запустить через activity_log
POST /tasks/<id>/done                закрыть
POST /tasks/<id>/defer               перенести
POST /tasks/<id>/abandon             отменить
GET  /tasks                          list с фильтрами
GET  /tasks/backlog-for-day          candidates для briefing

Spec: docs/task-tracker-design.md §Endpoints.
"""
import logging

from flask import request, jsonify

from . import assistant_bp
from ...storage import tasks as tasks_module

log = logging.getLogger(__name__)


@assistant_bp.route("/tasks/add", methods=["POST"])
def tasks_add():
    """Body: {text, category?, estimated_complexity?, estimated_duration_min?,
    deadline?, parent_goal_id?, volume?, uncertainty?, interest?, contours?}.

    Power inputs (volume / uncertainty / interest / contours) — optional;
    None → derive in Slice 5 от substrate / category. См. docs/power.md.

    Returns: {ok, id} on success; 400 если text пустой.
    """
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"ok": False, "error": "text required"}), 400

    try:
        tid = tasks_module.add_task(
            text=text,
            category=data.get("category"),
            estimated_complexity=data.get("estimated_complexity"),
            estimated_duration_min=data.get("estimated_duration_min"),
            deadline=data.get("deadline"),
            parent_goal_id=data.get("parent_goal_id"),
            volume=data.get("volume"),
            uncertainty=data.get("uncertainty"),
            interest=data.get("interest"),
            contours=data.get("contours"),
        )
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    return jsonify({"ok": True, "id": tid})


@assistant_bp.route("/tasks/<tid>/schedule", methods=["POST"])
def tasks_schedule(tid: str):
    """Body: {for_date: 'YYYY-MM-DD'?} — default сегодня."""
    data = request.get_json(silent=True) or {}
    for_date = data.get("for_date")
    if not tasks_module.get_task(tid):
        return jsonify({"ok": False, "error": "task not found"}), 404
    tasks_module.schedule_task(tid, for_date=for_date)
    return jsonify({"ok": True, "task": tasks_module.get_task(tid)})


@assistant_bp.route("/tasks/<tid>/start", methods=["POST"])
def tasks_start(tid: str):
    """Запустить через activity_log. Returns {ok, activity_id}."""
    if not tasks_module.get_task(tid):
        return jsonify({"ok": False, "error": "task not found"}), 404
    aid = tasks_module.start_task(tid)
    if aid is None:
        return jsonify({"ok": False, "error": "task already done/abandoned"}), 409
    return jsonify({
        "ok": True,
        "activity_id": aid,
        "task": tasks_module.get_task(tid),
    })


@assistant_bp.route("/tasks/<tid>/done", methods=["POST"])
def tasks_done(tid: str):
    if not tasks_module.get_task(tid):
        return jsonify({"ok": False, "error": "task not found"}), 404
    tasks_module.complete_task(tid)
    return jsonify({"ok": True, "task": tasks_module.get_task(tid)})


@assistant_bp.route("/tasks/<tid>/defer", methods=["POST"])
def tasks_defer(tid: str):
    """Body: {new_deadline?: float (unix ts)}."""
    if not tasks_module.get_task(tid):
        return jsonify({"ok": False, "error": "task not found"}), 404
    data = request.get_json(silent=True) or {}
    tasks_module.defer_task(tid, new_deadline=data.get("new_deadline"))
    return jsonify({"ok": True, "task": tasks_module.get_task(tid)})


@assistant_bp.route("/tasks/<tid>/abandon", methods=["POST"])
def tasks_abandon(tid: str):
    """Body: {reason?: str}."""
    if not tasks_module.get_task(tid):
        return jsonify({"ok": False, "error": "task not found"}), 404
    data = request.get_json(silent=True) or {}
    tasks_module.abandon_task(tid, reason=data.get("reason"))
    return jsonify({"ok": True, "task": tasks_module.get_task(tid)})


@assistant_bp.route("/tasks/<tid>/complexity", methods=["POST"])
def tasks_complexity(tid: str):
    """Body: {value: float [0..1]}. Post-factum estimate (evening retro)."""
    data = request.get_json(silent=True) or {}
    value = data.get("value")
    if value is None:
        return jsonify({"ok": False, "error": "value required"}), 400
    try:
        value = float(value)
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "value must be float"}), 400
    if not tasks_module.update_task_complexity(tid, value):
        return jsonify({"ok": False, "error": "task not found"}), 404
    return jsonify({"ok": True, "task": tasks_module.get_task(tid)})


@assistant_bp.route("/tasks/<tid>/estimates", methods=["POST"])
def tasks_estimates(tid: str):
    """Body: {volume?, uncertainty?, interest?, estimated_complexity?,
    contours?}. Post-factum revision Power inputs (data layer).

    Все fields опциональные; None → не трогаем. Любое валидное обновление
    возвращает 200; если ни одно field не применилось — 400.
    """
    if not tasks_module.get_task(tid):
        return jsonify({"ok": False, "error": "task not found"}), 404
    data = request.get_json(silent=True) or {}
    applied = tasks_module.update_task_estimates(
        tid,
        volume=data.get("volume"),
        uncertainty=data.get("uncertainty"),
        interest=data.get("interest"),
        estimated_complexity=data.get("estimated_complexity"),
        contours=data.get("contours"),
    )
    if not applied:
        return jsonify({"ok": False,
                        "error": "no valid fields to update"}), 400
    return jsonify({"ok": True, "task": tasks_module.get_task(tid)})


@assistant_bp.route("/tasks", methods=["GET"])
def tasks_list():
    """Query params: status, category, deadline_before (unix ts), limit (≤500)."""
    status = request.args.get("status") or None
    category = request.args.get("category") or None
    deadline_before = request.args.get("deadline_before")
    if deadline_before:
        try:
            deadline_before = float(deadline_before)
        except ValueError:
            deadline_before = None
    limit = min(500, max(1, int(request.args.get("limit") or 100)))
    items = tasks_module.list_tasks(
        status=status, category=category,
        deadline_before=deadline_before, limit=limit,
    )
    return jsonify({"ok": True, "tasks": items, "count": len(items)})


@assistant_bp.route("/tasks/backlog-for-day", methods=["GET"])
def tasks_backlog_for_day():
    """Query: date (YYYY-MM-DD?). Returns candidate'ы для briefing."""
    target_date = request.args.get("date") or None
    items = tasks_module.list_backlog_for_day(target_date=target_date)
    return jsonify({"ok": True, "tasks": items, "count": len(items)})


# ── W16.3 — Few-shot bias calibration ─────────────────────────────────────

@assistant_bp.route("/tasks/calibrate/reference/<category>", methods=["GET"])
def tasks_calibrate_reference(category: str):
    """Reference tasks для UI калибровки. Returns 3-5 anchored tasks по category.

    Каждая task: {text, anchor}. Anchor — наша baseline сложность, юзер
    свою estimate ставит → сравниваем → bias coefficient.
    """
    from ...storage.calibration import list_reference_tasks, has_calibration
    items = list_reference_tasks(category)
    return jsonify({
        "ok": True,
        "category": category,
        "items": items,
        "count": len(items),
        "already_calibrated": has_calibration(category),
    })


@assistant_bp.route("/tasks/calibrate", methods=["POST"])
def tasks_calibrate():
    """W16.3 — принять few-shot samples → linear fit → save bias.

    Request: {category: str, samples: [{anchor: 0..1, estimate: 0..1}, ...]}
    Response: {ok, bias, samples_count} или 400 на invalid input.

    samples 3-5, anchor из REFERENCE_TASKS, estimate юзера 0..1. Bias =
    mean(anchor / estimate) clamp [0.5, 2.0]. Записывается в
    data/calibration.json для применения в select_tasks_for_briefing.
    """
    d = request.get_json(force=True, silent=True) or {}
    category = (d.get("category") or "").strip()
    raw_samples = d.get("samples") or []
    if not category:
        return jsonify({"ok": False, "error": "missing category"}), 400
    if not isinstance(raw_samples, list) or len(raw_samples) < 3:
        return jsonify({"ok": False, "error": "need ≥3 samples"}), 400

    pairs: list[tuple[float, float]] = []
    for s in raw_samples:
        if not isinstance(s, dict):
            continue
        try:
            anchor = float(s.get("anchor"))
            estimate = float(s.get("estimate"))
        except (TypeError, ValueError):
            continue
        if not (0.0 <= anchor <= 1.0 and 0.0 <= estimate <= 1.0):
            continue
        pairs.append((anchor, estimate))

    if len(pairs) < 3:
        return jsonify({"ok": False, "error": "need ≥3 valid samples"}), 400

    from ...storage.calibration import set_initial_bias
    bias = set_initial_bias(category, pairs)
    if bias is None:
        return jsonify({"ok": False,
                        "error": "fit failed (estimates too small or invalid)"}), 400
    return jsonify({
        "ok": True,
        "bias": round(bias, 3),
        "category": category,
        "samples_count": len(pairs),
    })
