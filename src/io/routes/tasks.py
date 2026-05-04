"""Task endpoints — /tasks/* (W12 part А Phase 2).

POST /tasks/add                      создать
POST /tasks/<id>/schedule            на день
POST /tasks/<id>/start               запустить через activity_log
POST /tasks/<id>/done                закрыть
POST /tasks/<id>/defer               перенести
POST /tasks/<id>/abandon             отменить
POST /tasks/<id>/goals               replace parent_goal_ids list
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
    deadline?, parent_goal_ids?: list[str], volume?, uncertainty?, interest?,
    contours?}.

    Power inputs (volume / uncertainty / interest / contours) — optional;
    None → derive in Slice 5 от substrate / category. См. docs/power.md.

    Multi-goal: `parent_goal_ids: list[str]` — задача может одновременно
    закрывать несколько целей (recurring + constraint и т.д.). Empty list /
    missing = no goal links.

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
            parent_goal_ids=data.get("parent_goal_ids"),
            volume=data.get("volume"),
            uncertainty=data.get("uncertainty"),
            interest=data.get("interest"),
            contours=data.get("contours"),
        )
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    return jsonify({"ok": True, "id": tid})


@assistant_bp.route("/tasks/<tid>/goals", methods=["POST"])
def tasks_set_goals(tid: str):
    """Body: {goal_ids: list[str]}. Replace task's parent_goal_ids list.

    Empty list = unlink all goals. Used UI per-task editor + post-factum
    re-link при изменении понимания «что это покрывает».

    Returns: {ok, task} on success; 404 если task not found.
    """
    if not tasks_module.get_task(tid):
        return jsonify({"ok": False, "error": "task not found"}), 404
    data = request.get_json(silent=True) or {}
    goal_ids = data.get("goal_ids") or []
    tasks_module.set_task_goals(tid, goal_ids)
    return jsonify({"ok": True, "task": tasks_module.get_task(tid)})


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


@assistant_bp.route("/tasks/suggest-power", methods=["POST"])
def tasks_suggest_power():
    """Body: {text, category?}. Returns suggested Power inputs + goal coverage
    для add_task UI.

    - V, U, reason: LLM-classification по тексту.
    - covers: list[goal_id] — какие open recurring/oneshot цели задача
              продвигает. Pre-fills multi-select.
    - violates: list[goal_id] — какие open constraints задача нарушает.
                Frontend показывает warning chip.
    - interest: `rgk.category_interest_estimate(category)` — per-category
                complete/abandon ratio. Identity 0.5 до min_samples.
    - contours: `_default_contours_for_category(category, rgk=...)`.

    Goal coverage — это **suggestion для declared intent** (`task.parent_goal_ids`).
    Goal progress всё равно идёт через activity_log layer — см.
    [docs/three-levels.md].

    Не пишет в storage. Caller fills UI из response, user может modify перед
    /tasks/add. Explicit user input всегда wins.

    Returns: {ok, V?, U?, interest, contours, covers?, violates?,
              reason?, llm_ok}.
    """
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"ok": False, "error": "text required"}), 400
    category = data.get("category") or None

    # Pull open goals для LLM goal coverage classification.
    open_goals: list = []
    try:
        from ...storage import goals_store
        all_goals = goals_store.list_goals(status="open", limit=50)
        # Slim — только нужные fields LLM'у.
        open_goals = [
            {"id": g.get("id"), "text": g.get("text"),
             "kind": g.get("kind") or "oneshot"}
            for g in all_goals if g.get("id")
        ]
    except Exception as e:
        log.debug(f"suggest-power: open goals fetch failed: {e}")

    # LLM V/U + covers/violates classification (best-effort).
    from ...llm.task_power import classify_power_inputs
    vu = classify_power_inputs(text, category=category,
                                 goals=open_goals or None)
    llm_ok = vu is not None

    # interest + contours from РГК substrate (no LLM).
    interest_val = 0.5
    contours = None
    try:
        from src.substrate import get_global_rgk
        rgk = get_global_rgk()
        interest_val = float(rgk.category_interest_estimate(
            category or "", prior=0.5))
        contours = tasks_module._default_contours_for_category(
            category, rgk=rgk)
    except Exception as e:
        log.debug(f"suggest-power substrate fetch failed: {e}")
        contours = tasks_module._default_contours_for_category(category)

    out = {
        "ok": True,
        "interest": interest_val,
        "contours": contours,
        "llm_ok": llm_ok,
    }
    if vu is not None:
        out["V"] = vu["V"]
        out["U"] = vu["U"]
        if vu.get("reason"):
            out["reason"] = vu["reason"]
        if "covers" in vu:
            out["covers"] = vu["covers"]
        if "violates" in vu:
            out["violates"] = vu["violates"]
    return jsonify(out)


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


# Few-shot calibration endpoints (W16.3 demo seeding) удалены 2026-05-01:
# bias теперь живёт в РГК.personal_categories posterior, заполняется
# automatically через complete_task / abandon_task / update_task_complexity
# (Slice 0e). Onboarding seed flow не нужен — posterior сходится с реальных
# data за ~5-10 completed tasks per category.
