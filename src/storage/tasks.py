"""Tasks — задачный слой между goals и activity_log (W12 part А).

Spec: [docs/task-tracker-design.md](../docs/task-tracker-design.md).

Задачный слой — **промежуточное звено** между целью («изучить React») и
трекером («сейчас пишу тест компонента»). Один конкретный work-item с
оцениваемой сложностью + явное состояние backlog/scheduled/in_progress/
done/deferred/abandoned + флаг touched_today.

Storage: `data/tasks.jsonl` append-only через `JsonlStore`.

Events:
    {action:"create",  id, text, category?, estimated_complexity?,
     estimated_duration_min?, deadline?, parent_goal_id?, ts}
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

Связь с activity_log: `start_task(id)` → `activity_log.start_activity(...)`,
возвращает activity_id, на task event пишется ссылка. На stop с reason
'switch' / 'day_end' — `touch_task(id)` для флага touched_today.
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
                _clamp_complexity(e.get("estimated_complexity"))
                if e.get("estimated_complexity") is not None
                else None
            ),
            "estimated_duration_min": e.get("estimated_duration_min"),
            "deadline": e.get("deadline"),
            "parent_goal_id": e.get("parent_goal_id"),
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
            if k == "estimated_complexity":
                t[k] = _clamp_complexity(v)
            elif k in {"text", "category", "estimated_duration_min",
                       "deadline", "parent_goal_id"}:
                t[k] = v


def _replay() -> dict:
    """Текущий state. Returns {tasks: {id: task}, last_touch_reset_ts}."""
    return _store.replay(_fold_task_event,
                          state_factory=lambda: {"tasks": {}, "last_touch_reset_ts": None})


def _clamp_complexity(value) -> Optional[float]:
    """Clamp estimated_complexity ∈ [0.0, 1.0]."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, min(1.0, v))


# ── Public API ────────────────────────────────────────────────────────────

def add_task(text: str,
             category: Optional[str] = None,
             estimated_complexity: Optional[float] = None,
             estimated_duration_min: Optional[int] = None,
             deadline: Optional[float] = None,
             parent_goal_id: Optional[str] = None) -> str:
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
        entry["estimated_complexity"] = _clamp_complexity(estimated_complexity)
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
    _append(entry)
    return tid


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
    _append({"action": "done", "id": task_id})


def defer_task(task_id: str, new_deadline: Optional[float] = None) -> None:
    entry = {"action": "defer", "id": task_id}
    if new_deadline is not None:
        try:
            entry["new_deadline"] = float(new_deadline)
        except (TypeError, ValueError):
            pass
    _append(entry)


def abandon_task(task_id: str, reason: Optional[str] = None) -> None:
    entry = {"action": "abandon", "id": task_id}
    if reason:
        entry["reason"] = reason
    _append(entry)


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

    Returns True если applied. Spec phase 3 calibration: оценка сложности
    при создании vs surprise_at_start (фактическая PE) → bias correction
    через месяц. Без estimate'ов calibration loop не запустится.
    """
    if get_task(task_id) is None:
        return False
    clamped = _clamp_complexity(estimated_complexity)
    if clamped is None:
        return False
    _append({
        "action": "update",
        "id": task_id,
        "fields": {"estimated_complexity": clamped},
    })
    return True


def list_needing_estimate(target_date: Optional[str] = None) -> list[dict]:
    """Tasks без `estimated_complexity` создан в указанную дату (default
    сегодня). Используется evening retro для prompt-section.

    Filter: created_at в указанную дату AND estimated_complexity is None
    AND status в active set (не done/abandoned).
    """
    target_date = target_date or _today_iso()
    state = _replay()
    live = {STATUS_BACKLOG, STATUS_SCHEDULED, STATUS_DEFERRED,
            STATUS_IN_PROGRESS}
    out = []
    for t in state["tasks"].values():
        if t.get("status") not in live:
            continue
        if t.get("estimated_complexity") is not None:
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
