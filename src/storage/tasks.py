"""Tasks — задачный слой между goals и activity_log (W12 part А).

Spec: [docs/task-tracker-design.md](../docs/task-tracker-design.md).

Задачный слой — **промежуточное звено** между целью («изучить React») и
трекером («сейчас пишу тест компонента»). Один конкретный work-item с
оцениваемой сложностью + явное состояние backlog/scheduled/in_progress/
done/deferred/abandoned + флаг touched_today.

Storage: `data/tasks.jsonl` append-only через `JsonlStore`.

**Power inputs (data layer, 2026-05-01):** task несёт V/U/interest/contours
как observable inputs от user/LLM. Activation (cost projection vs personal
capacity, loop engine) — Slice 5 continuous-substrate refactor; здесь только
data. См. [docs/power.md § Two-layer split](../docs/power.md).

Events:
    {action:"create",  id, text, category?, estimated_complexity?,
     estimated_duration_min?, deadline?, parent_goal_id?,
     volume?, uncertainty?, interest?, contours?, ts}
    {action:"schedule", id, for_date: "YYYY-MM-DD", ts}
    {action:"start",    id, activity_id, ts}        # ссылка в activity_log
    {action:"done",     id, ts}
    {action:"defer",    id, new_deadline?, ts}
    {action:"abandon",  id, reason?, ts}
    {action:"touch_reset", ts}                       # midnight cron — global
                                                      # event без id
    {action:"touch",    id, ts}                      # set touched_today=True
                                                      # (called by activity_log
                                                      # на switch/day_end)
    {action:"update",   id, fields: {...}, ts}       # post-factum revision
                                                      # (включая V/U/interest)

Связь с activity_log: `start_task(id)` → `activity_log.start_activity(...)`,
возвращает activity_id, на task event пишется ссылка. На stop с reason
'switch' / 'day_end' — `touch_task(id)` для флага touched_today.

Power input fields:
    volume (V):       float [0, 1] — объём шагов / переключений / контента.
                      Отдельно от estimated_duration_min: V — масштаб задачи,
                      duration — конкретные минуты.
    uncertainty (U):  float [0, 1] — сколько неизвестных требует prediction.
    interest:         float [0, 1] — мотивация / engagement. 0.0 — резкое
                      сопротивление; 0.5 — нейтрально; 1.0 — высокий drive.
    contours:         {phys, affect, cogload}, sum=1.0 — куда задача бьёт.
                      Если не задано — derived от category в Slice 5
                      (Power activation), не здесь.

P (time pressure) — derived от `deadline + estimated_duration_min` в момент
projection (Slice 5), не хранится отдельно.

Все V/U/interest hold scalar observations. Personal posteriors (Rule 9) —
substrate level (см. [planning/continuous-substrate.md § Slice 0]),
не на task fields.
"""
from __future__ import annotations
import logging
import time
import uuid
from datetime import date
from typing import Optional

log = logging.getLogger(__name__)

from ..paths import TASKS_FILE as _TASKS_FILE
from .jsonl_store import JsonlStore

_store = JsonlStore(_TASKS_FILE, log_prefix="tasks")


# ── Statuses ──────────────────────────────────────────────────────────────

STATUS_BACKLOG = "backlog"
STATUS_SCHEDULED = "scheduled"
STATUS_IN_PROGRESS = "in_progress"
STATUS_DONE = "done"
STATUS_DEFERRED = "deferred"
STATUS_ABANDONED = "abandoned"


def _today_iso() -> str:
    """Локальная дата YYYY-MM-DD (сегодня)."""
    return date.today().isoformat()


def _append(entry: dict):
    _store.append(entry)


def _read_all() -> list[dict]:
    return _store.read_all()


# ── Replay ────────────────────────────────────────────────────────────────

def _fold_task_event(state: dict, e: dict) -> None:
    """Per-event fold для replay.

    state shape: {
        "tasks": dict[id, task],
        "last_touch_reset_ts": float | None,
    }
    """
    tasks = state.setdefault("tasks", {})
    action = e.get("action")

    if action == "touch_reset":
        # Global event — clear touched_today на всех живых тасках.
        state["last_touch_reset_ts"] = float(e.get("ts") or time.time())
        for t in tasks.values():
            t["touched_today"] = False
        return

    tid = e.get("id")
    if not tid:
        return

    if action == "create":
        tasks[tid] = {
            "id": tid,
            "text": e.get("text", ""),
            "category": e.get("category"),
            "estimated_complexity": (
                _clamp_unit(e.get("estimated_complexity"))
                if e.get("estimated_complexity") is not None
                else None
            ),
            "estimated_duration_min": e.get("estimated_duration_min"),
            "deadline": e.get("deadline"),
            "parent_goal_id": e.get("parent_goal_id"),
            # Power inputs (data layer; activation = Slice 5)
            "volume": (
                _clamp_unit(e.get("volume"))
                if e.get("volume") is not None else None
            ),
            "uncertainty": (
                _clamp_unit(e.get("uncertainty"))
                if e.get("uncertainty") is not None else None
            ),
            "interest": (
                _clamp_unit(e.get("interest"))
                if e.get("interest") is not None else None
            ),
            "contours": _clamp_contours(e.get("contours")),
            # State
            "status": STATUS_BACKLOG,
            "scheduled_for": None,
            "activity_id": None,
            "touched_today": False,
            "created_at": e.get("ts"),
            "completed_at": None,
            "deferred_at": None,
            "abandoned_at": None,
        }
        return

    if tid not in tasks:
        return

    t = tasks[tid]

    if action == "schedule":
        t["status"] = STATUS_SCHEDULED
        t["scheduled_for"] = e.get("for_date")
    elif action == "start":
        t["status"] = STATUS_IN_PROGRESS
        t["activity_id"] = e.get("activity_id")
    elif action == "done":
        t["status"] = STATUS_DONE
        t["completed_at"] = e.get("ts")
    elif action == "defer":
        t["status"] = STATUS_DEFERRED
        t["deferred_at"] = e.get("ts")
        new_dl = e.get("new_deadline")
        if new_dl is not None:
            t["deadline"] = new_dl
    elif action == "abandon":
        t["status"] = STATUS_ABANDONED
        t["abandoned_at"] = e.get("ts")
        t["abandon_reason"] = e.get("reason")
    elif action == "touch":
        # Возврат из in_progress в backlog с флагом touched_today
        if t["status"] == STATUS_IN_PROGRESS:
            t["status"] = STATUS_BACKLOG
        t["touched_today"] = True
    elif action == "update":
        # Generic update event — fields dict mutation. Используется для
        # пост-фактум estimate (вечернее ретро) и future field tweaks.
        for k, v in (e.get("fields") or {}).items():
            if k in {"estimated_complexity", "volume", "uncertainty",
                     "interest"}:
                t[k] = _clamp_unit(v)
            elif k == "contours":
                t[k] = _clamp_contours(v)
            elif k in {"text", "category", "estimated_duration_min",
                       "deadline", "parent_goal_id"}:
                t[k] = v


def _replay() -> dict:
    """Текущий state. Returns {tasks: {id: task}, last_touch_reset_ts}."""
    return _store.replay(_fold_task_event,
                          state_factory=lambda: {"tasks": {}, "last_touch_reset_ts": None})


def _clamp_unit(value) -> Optional[float]:
    """Clamp scalar ∈ [0.0, 1.0]. Universal physical normalization для всех
    Power input fields (volume / uncertainty / interest / estimated_complexity).
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, min(1.0, v))


_CONTOUR_KEYS = ("phys", "affect", "cogload")


def _clamp_contours(value) -> Optional[dict]:
    """Validate + normalize contours dict {phys, affect, cogload}, sum=1.0.

    None / invalid → None (means «derive от category in Slice 5»).
    Partial dict (missing keys) → None.
    Non-dict → None.
    Negative / NaN values → None.
    Valid dict → normalized to sum=1.0 (within tolerance 0.05; иначе None).
    """
    if not isinstance(value, dict):
        return None
    out = {}
    total = 0.0
    for k in _CONTOUR_KEYS:
        if k not in value:
            return None
        try:
            v = float(value[k])
        except (TypeError, ValueError):
            return None
        if v < 0 or v != v:  # negative or NaN
            return None
        out[k] = v
        total += v
    if total <= 0:
        return None
    # Strict normalization: пользователь даёт нормированную распределяющую
    # массу, но допускается небольшая численная погрешность.
    if abs(total - 1.0) > 0.05:
        # Off — try renormalize. Если изначально был грубо «не distribution»
        # (e.g. {1, 1, 1}), всё равно нормализуем — пользователь дал ratio.
        pass
    return {k: out[k] / total for k in _CONTOUR_KEYS}


# ── Public API ────────────────────────────────────────────────────────────

def add_task(text: str,
             category: Optional[str] = None,
             estimated_complexity: Optional[float] = None,
             estimated_duration_min: Optional[int] = None,
             deadline: Optional[float] = None,
             parent_goal_id: Optional[str] = None,
             volume: Optional[float] = None,
             uncertainty: Optional[float] = None,
             interest: Optional[float] = None,
             contours: Optional[dict] = None) -> str:
    """Создать задачу. Returns task id (12 char hex).

    Args:
        text: Что сделать (required, non-empty).
        category: «work» / «health» / «social» / «learning» / «food» (5
                  user_profile categories), либо custom string.
        estimated_complexity: subjective tempo [0, 1]. 0.2 ~ routine,
                               0.5 ~ обычная работа, 0.8 ~ концентрация.
        estimated_duration_min: int минут (опц).
        deadline: unix ts deadline (опц).
        parent_goal_id: link на goal из goals_store (опц).
        volume: Power V — масштаб задачи [0, 1]. Сколько шагов / контента.
        uncertainty: Power U — сколько неизвестных [0, 1].
        interest: Power interest — мотивация [0, 1].
        contours: {phys, affect, cogload}, sum=1.0 — куда задача бьёт.
                  None → derive от category в Slice 5.
    """
    if not text or not text.strip():
        raise ValueError("text required")
    tid = uuid.uuid4().hex[:12]
    entry = {
        "action": "create",
        "id": tid,
        "text": text.strip(),
    }
    if category:
        entry["category"] = category
    if estimated_complexity is not None:
        entry["estimated_complexity"] = _clamp_unit(estimated_complexity)
    if estimated_duration_min is not None:
        try:
            entry["estimated_duration_min"] = int(estimated_duration_min)
        except (TypeError, ValueError):
            pass
    if deadline is not None:
        try:
            entry["deadline"] = float(deadline)
        except (TypeError, ValueError):
            pass
    if parent_goal_id:
        entry["parent_goal_id"] = parent_goal_id
    # Power inputs (data layer)
    if volume is not None:
        entry["volume"] = _clamp_unit(volume)
    if uncertainty is not None:
        entry["uncertainty"] = _clamp_unit(uncertainty)
    if interest is not None:
        entry["interest"] = _clamp_unit(interest)
    if contours is not None:
        normalized = _clamp_contours(contours)
        if normalized is not None:
            entry["contours"] = normalized
    _append(entry)
    return tid


def _emit_personal_observations(observations: dict, category: Optional[str] = None) -> None:
    """Slice 0e: feed task lifecycle events into PersonalState posteriors.

    Best-effort — не должен ломать core task lifecycle если RGK недоступен
    (например в isolated tests без singleton).
    """
    if not observations:
        return
    try:
        from src.substrate import get_global_rgk
        rgk = get_global_rgk()
        rgk.update_personal(observations)
        if category:
            rgk.update_personal_category(category, observations)
    except Exception as e:
        log.debug(f"_emit_personal_observations failed: {e}")


def _resolve_actual_duration_min(task: dict) -> Optional[float]:
    """Lookup actual duration через activity_log link.

    Returns minutes (float) либо None если activity не linked / не stopped.
    """
    activity_id = task.get("activity_id")
    if not activity_id:
        return None
    try:
        from .activity_log import _replay as _act_replay
        acts = _act_replay()
        act = acts.get(activity_id)
        if not act:
            return None
        started = act.get("started_at")
        stopped = act.get("stopped_at")
        if started is None or stopped is None:
            return None
        seconds = float(stopped) - float(started)
        if seconds <= 0:
            return None
        return seconds / 60.0
    except Exception:
        return None


def _task_completion_observations(task: dict) -> dict:
    """Compute observations dict для completed task.

    Always emits `task_completion_event = 1.0`. Если есть estimated_duration_min
    + actual из activity_log, добавляет:
      - `task_estimation_accuracy` ∈ [0, 1]: 1.0 = идеальная calibration
        (feeds plasticity / gain — learning need).
      - `task_estimation_ratio` ∈ [0, 1]: 0.5 = perfect, 1.0 = 2× under-est,
        0.0 = 2× over-est (feeds category_default — directional bias).
    """
    obs = {"task_completion_event": 1.0}
    estimated = task.get("estimated_duration_min")
    if estimated is None:
        return obs
    try:
        estimated = float(estimated)
        if estimated <= 0:
            return obs
    except (TypeError, ValueError):
        return obs
    actual = _resolve_actual_duration_min(task)
    if actual is None:
        return obs
    ratio = actual / estimated
    # Symmetric accuracy bounded [0, 1]
    dev = abs(ratio - 1.0)
    obs["task_estimation_accuracy"] = max(0.0, 1.0 - min(1.0, dev))
    # Directional ratio normalized: 0.5 = perfect, 1.0 = 2× under (or more).
    obs["task_estimation_ratio"] = max(0.0, min(1.0, ratio / 2.0))
    return obs


def schedule_task(task_id: str, for_date: Optional[str] = None) -> None:
    """Постановить задачу на день. Default: сегодня."""
    _append({
        "action": "schedule",
        "id": task_id,
        "for_date": for_date or _today_iso(),
    })


def start_task(task_id: str) -> Optional[str]:
    """Запустить задачу через activity_log. Returns activity_id или None
    если task не найдена / уже done/abandoned.

    Side effects:
        - activity_log.start_activity(text, category, _task_id=id)
        - Task event 'start' с активити_id ссылкой.
    """
    state = _replay()
    t = state["tasks"].get(task_id)
    if not t:
        return None
    if t["status"] in (STATUS_DONE, STATUS_ABANDONED):
        return None

    # activity_log integration
    from .activity_log import start_activity
    activity_id = start_activity(
        name=t["text"],
        category=t.get("category"),
        _task_id=task_id,
    )
    _append({
        "action": "start",
        "id": task_id,
        "activity_id": activity_id,
    })
    return activity_id


def complete_task(task_id: str) -> None:
    """Mark task done. Slice 0e: emits task_completion_event +
    task_estimation_accuracy (если есть actual duration) → personal posteriors,
    включая per-category."""
    task = get_task(task_id)
    _append({"action": "done", "id": task_id})
    if task is not None:
        obs = _task_completion_observations(task)
        _emit_personal_observations(obs, category=task.get("category"))


def defer_task(task_id: str, new_deadline: Optional[float] = None) -> None:
    entry = {"action": "defer", "id": task_id}
    if new_deadline is not None:
        try:
            entry["new_deadline"] = float(new_deadline)
        except (TypeError, ValueError):
            pass
    _append(entry)


def abandon_task(task_id: str, reason: Optional[str] = None) -> None:
    """Slice 0e: abandon emits task_abandon_event → burnout / gain / category posteriors."""
    task = get_task(task_id)
    entry = {"action": "abandon", "id": task_id}
    if reason:
        entry["reason"] = reason
    _append(entry)
    if task is not None:
        _emit_personal_observations(
            {"task_abandon_event": 1.0},
            category=task.get("category"),
        )


def touch_task(task_id: str) -> None:
    """Set touched_today flag. Called by activity_log.stop_activity на
    reason='switch' или 'day_end' если task ещё не done."""
    _append({"action": "touch", "id": task_id})


def reset_touched_flags() -> None:
    """Полуночный cron — сбрасывает touched_today на всех тасках через
    global touch_reset event."""
    _append({"action": "touch_reset"})


# ── Queries ───────────────────────────────────────────────────────────────

def list_tasks(status: Optional[str] = None,
               category: Optional[str] = None,
               deadline_before: Optional[float] = None,
               limit: int = 100) -> list[dict]:
    """Filtered list. Default sort: created_at desc."""
    state = _replay()
    items = list(state["tasks"].values())
    items.sort(key=lambda t: t.get("created_at") or 0, reverse=True)
    if status:
        items = [t for t in items if t.get("status") == status]
    if category:
        items = [t for t in items if t.get("category") == category]
    if deadline_before is not None:
        items = [
            t for t in items
            if t.get("deadline") and float(t["deadline"]) < deadline_before
        ]
    return items[:limit]


def get_task(task_id: str) -> Optional[dict]:
    return _replay()["tasks"].get(task_id)


def list_backlog_for_day(target_date: Optional[str] = None) -> list[dict]:
    """Candidates для auto-scheduling утреннего briefing'а.

    Returns: live tasks (statuses backlog / scheduled / deferred) с
    приоритизацией: deadline в 48h → touched_today → deferred → backlog.
    Sorted by приоритет desc, затем deadline asc, затем created_at asc.

    Args:
        target_date: YYYY-MM-DD (default — сегодня). Tasks scheduled на
                     другую дату исключаются.
    """
    target_date = target_date or _today_iso()
    state = _replay()
    now = time.time()
    live_statuses = {STATUS_BACKLOG, STATUS_SCHEDULED, STATUS_DEFERRED}

    candidates: list[dict] = []
    for t in state["tasks"].values():
        if t.get("status") not in live_statuses:
            continue
        # Scheduled на другой день — exclude (unless touched_today, видимо
        # вернулось через touch).
        sf = t.get("scheduled_for")
        if sf and sf != target_date and not t.get("touched_today"):
            continue
        candidates.append(t)

    def _priority(t: dict) -> int:
        # Higher priority returned first (sort reverse=True).
        # 4 = deadline urgent (< 48h)
        # 3 = touched_today (continued from prev day)
        # 2 = deferred (was paused, now eligible)
        # 1 = scheduled (для today)
        # 0 = plain backlog
        deadline = t.get("deadline")
        if deadline and float(deadline) - now < 48 * 3600:
            return 4
        if t.get("touched_today"):
            return 3
        if t.get("status") == STATUS_DEFERRED:
            return 2
        if t.get("status") == STATUS_SCHEDULED:
            return 1
        return 0

    candidates.sort(
        key=lambda t: (
            -_priority(t),
            float(t.get("deadline") or 1e18),
            float(t.get("created_at") or 0),
        ),
    )
    return candidates


def get_touched_today() -> list[dict]:
    """Tasks с флагом touched_today=True (для evening retro)."""
    state = _replay()
    return [t for t in state["tasks"].values() if t.get("touched_today")]


def find_active_task_by_text(text: str) -> Optional[str]:
    """Exact match (case-insensitive, trimmed) на text среди live tasks
    {backlog, scheduled, deferred, in_progress}. Returns task_id или None.

    Используется auto-link при manual /activity/start: если юзер пишет
    активность с тем же названием что и существующая задача — линкуем.
    """
    if not text:
        return None
    needle = text.strip().lower()
    if not needle:
        return None
    live = {STATUS_BACKLOG, STATUS_SCHEDULED, STATUS_DEFERRED, STATUS_IN_PROGRESS}
    state = _replay()
    for t in state["tasks"].values():
        if t.get("status") not in live:
            continue
        if (t.get("text") or "").strip().lower() == needle:
            return t["id"]
    return None


def update_task_complexity(task_id: str,
                            estimated_complexity: float) -> bool:
    """Обновить estimated_complexity post-factum (вечернее ретро prompt).

    Returns True если applied. Slice 0e: revision = explicit user evidence —
    delta vs old value feeds task_complexity_revision sensor (per-category +
    plasticity/gain).
    """
    task = get_task(task_id)
    if task is None:
        return False
    clamped = _clamp_unit(estimated_complexity)
    if clamped is None:
        return False
    old_value = task.get("estimated_complexity")
    _append({
        "action": "update",
        "id": task_id,
        "fields": {"estimated_complexity": clamped},
    })
    # Revision strength: |new - old|; max 1.0 mismatch = strong evidence.
    if old_value is not None:
        try:
            delta = abs(float(clamped) - float(old_value))
            # accuracy = 1 - delta (perfect calibration if no revision needed)
            obs = {"task_complexity_revision": max(0.0, 1.0 - delta)}
            _emit_personal_observations(obs, category=task.get("category"))
        except (TypeError, ValueError):
            pass
    return True


def update_task_estimates(task_id: str,
                           volume: Optional[float] = None,
                           uncertainty: Optional[float] = None,
                           interest: Optional[float] = None,
                           estimated_complexity: Optional[float] = None,
                           contours: Optional[dict] = None) -> bool:
    """Generic post-factum revision Power inputs.

    Returns True если хотя бы одно field применено. Используется evening
    retro / cleanup UI для дополнения estimates созданных без них (LLM
    не знала, юзер leniva заполнить при create).

    Все fields опциональные; None → не трогаем. Невалидный clamp (None
    после `_clamp_unit`) → пропускаем silently. Контуры invalid → пропуск.
    """
    if get_task(task_id) is None:
        return False
    fields: dict = {}
    if volume is not None:
        c = _clamp_unit(volume)
        if c is not None:
            fields["volume"] = c
    if uncertainty is not None:
        c = _clamp_unit(uncertainty)
        if c is not None:
            fields["uncertainty"] = c
    if interest is not None:
        c = _clamp_unit(interest)
        if c is not None:
            fields["interest"] = c
    if estimated_complexity is not None:
        c = _clamp_unit(estimated_complexity)
        if c is not None:
            fields["estimated_complexity"] = c
    if contours is not None:
        normalized = _clamp_contours(contours)
        if normalized is not None:
            fields["contours"] = normalized
    if not fields:
        return False
    _append({
        "action": "update",
        "id": task_id,
        "fields": fields,
    })
    return True


_POWER_INPUT_FIELDS = ("estimated_complexity", "volume", "uncertainty", "interest")


def list_needing_estimate(target_date: Optional[str] = None,
                           field: str = "estimated_complexity") -> list[dict]:
    """Tasks с missing указанным power input field, созданные в указанную
    дату (default сегодня). Используется evening retro для prompt-section.

    Args:
        target_date: YYYY-MM-DD (default — сегодня).
        field: какое поле missing считать. Default `estimated_complexity`
               для backward-compat (evening retro flow); значения V/U/
               interest принимаются для targeted retro по другим осям.

    Filter: created_at в указанную дату AND <field> is None AND status в
    active set (не done/abandoned).
    """
    if field not in _POWER_INPUT_FIELDS:
        raise ValueError(f"field must be one of {_POWER_INPUT_FIELDS}")
    target_date = target_date or _today_iso()
    state = _replay()
    live = {STATUS_BACKLOG, STATUS_SCHEDULED, STATUS_DEFERRED,
            STATUS_IN_PROGRESS}
    out = []
    for t in state["tasks"].values():
        if t.get("status") not in live:
            continue
        if t.get(field) is not None:
            continue
        ca = t.get("created_at")
        if ca is None:
            continue
        try:
            from datetime import datetime as _dt
            created_iso = _dt.fromtimestamp(float(ca)).strftime("%Y-%m-%d")
        except Exception:
            continue
        if created_iso != target_date:
            continue
        out.append(t)
    return out


def list_missing_power_inputs(target_date: Optional[str] = None) -> list[dict]:
    """Tasks с любым missing Power input (V/U/interest/complexity), созданные
    в указанную дату. Returns каждой записью: task dict + поле `_missing`
    (list названий отсутствующих полей).

    Используется UI для targeted retro prompts: «у этой task нет V и interest,
    можешь поставить?».
    """
    target_date = target_date or _today_iso()
    state = _replay()
    live = {STATUS_BACKLOG, STATUS_SCHEDULED, STATUS_DEFERRED,
            STATUS_IN_PROGRESS}
    out = []
    for t in state["tasks"].values():
        if t.get("status") not in live:
            continue
        ca = t.get("created_at")
        if ca is None:
            continue
        try:
            from datetime import datetime as _dt
            created_iso = _dt.fromtimestamp(float(ca)).strftime("%Y-%m-%d")
        except Exception:
            continue
        if created_iso != target_date:
            continue
        missing = [f for f in _POWER_INPUT_FIELDS if t.get(f) is None]
        if missing:
            entry = dict(t)
            entry["_missing"] = missing
            out.append(entry)
    return out


# ── Auto-scheduling matching algorithm ────────────────────────────────────

def select_tasks_for_briefing(capacity_zone: str = "green",
                                max_count: Optional[int] = None,
                                target_date: Optional[str] = None,
                                ) -> list[dict]:
    """Phase 2 capacity-aware matching для morning briefing.

    Args:
        capacity_zone: green / yellow / red.
        max_count: override default per zone.
        target_date: YYYY-MM-DD (default — сегодня).

    Returns: 0..max_count tasks отфильтрованных + diversified by category.

    Algorithm (per task-tracker-design.md §Auto-scheduling):
    - red: 0 tasks (только рекомендация отдохнуть).
    - yellow: ≤ 2 tasks с complexity ≤ 0.5.
    - green: ≤ 4 tasks любой complexity.
    - Diversify by category — не more 1 на category если есть выбор.
    """
    if capacity_zone == "red":
        return []

    zone_caps = {
        "green":  {"max_count": 4, "max_complexity": 1.0},
        "yellow": {"max_count": 2, "max_complexity": 0.5},
    }
    cfg = zone_caps.get(capacity_zone, zone_caps["green"])
    cap = max_count if max_count is not None else cfg["max_count"]
    cap = max(0, min(cap, 10))   # safety clamp

    candidates = list_backlog_for_day(target_date)
    # Filter by complexity. W16.3: per-category bias correction —
    # estimated × bias_coefficient (если калиброван для category). Без
    # calibration bias=1.0 (no correction). None complexity → assume 0.5.
    from .calibration import adjusted_complexity
    filtered = [
        t for t in candidates
        if adjusted_complexity(t.get("estimated_complexity"),
                                 t.get("category")) <= cfg["max_complexity"]
    ]

    # Diversify by category — first pass: один из каждой категории, далее
    # дозабиваем оставшимися отсортированными по приоритету.
    seen_categories: set = set()
    diversified: list[dict] = []
    leftovers: list[dict] = []
    for t in filtered:
        cat = t.get("category") or "_none"
        if cat not in seen_categories:
            diversified.append(t)
            seen_categories.add(cat)
        else:
            leftovers.append(t)
    selected = diversified + leftovers
    return selected[:cap]
