"""Tasks — задачный слой между goals и activity_log (W12 part А).

Spec: [docs/task-tracker-design.md](../docs/task-tracker-design.md).

Задачный слой — **промежуточное звено** между целью («изучить React») и
трекером («сейчас пишу тест компонента»). Один конкретный work-item с
оцениваемой сложностью + явное состояние backlog/scheduled/in_progress/
done/deferred/abandoned + флаг touched_today.

Storage: `data/tasks.jsonl` append-only через `JsonlStore`.

**Power inputs (data layer, 2026-05-01):** task несёт V/U/interest/contours
как observable inputs от user/LLM. Activation (cost projection vs personal
capacity, loop engine) — Slice 5 в docs/continuous-substrate.md; здесь только
data. См. [docs/power.md § Two-layer split](../docs/power.md).

Events:
    {action:"create",  id, text, category?, estimated_complexity?,
     estimated_duration_min?, deadline?, parent_goal_ids?,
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
substrate level (см. [docs/continuous-substrate.md § Personal substrate layer]),
не на task fields.
"""
from __future__ import annotations
import logging
import time
import uuid
from datetime import date
from typing import Optional

log = logging.getLogger(__name__)

from ..storage.paths import TASKS_FILE as _TASKS_FILE
from ..utils import clamp01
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
            "parent_goal_ids": _normalize_goal_ids(e),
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
        ss = e.get("state_snapshot")
        if isinstance(ss, dict):
            t["state_snapshot_at_start"] = ss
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
            elif k == "parent_goal_ids":
                t["parent_goal_ids"] = _clamp_goal_ids(v)
            elif k == "parent_goal_id":
                # Old single-field update event (existing jsonl history) —
                # tolerant read, normalize в list. Новые update events
                # пишут только parent_goal_ids.
                t["parent_goal_ids"] = _clamp_goal_ids([v] if v else [])
            elif k in {"text", "category", "estimated_duration_min",
                       "deadline"}:
                t[k] = v


def _replay() -> dict:
    """Текущий state. Returns {tasks: {id: task}, last_touch_reset_ts}."""
    return _store.replay(_fold_task_event,
                          state_factory=lambda: {"tasks": {}, "last_touch_reset_ts": None})


def _clamp_unit(value) -> Optional[float]:
    """Clamp scalar ∈ [0.0, 1.0] с None-tolerant float cast. Universal
    physical normalization для всех Power input fields (volume / uncertainty
    / interest / estimated_complexity). Wraps `clamp01` с try/except для
    invalid inputs (None / non-numeric → None passthrough)."""
    try:
        return clamp01(float(value))
    except (TypeError, ValueError):
        return None


def _clamp_goal_ids(value) -> list:
    """Validate parent_goal_ids → unique non-empty list[str]. Empty list = no
    links (replaces None). Invalid input → empty list."""
    if not value:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return []
    out: list = []
    seen: set = set()
    for x in value:
        if not isinstance(x, str):
            continue
        s = x.strip()
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def _normalize_goal_ids(e: dict) -> list:
    """Read parent_goal_ids (new) или parent_goal_id (old single) из event,
    return clean list. Tolerant к existing jsonl history."""
    if "parent_goal_ids" in e:
        return _clamp_goal_ids(e.get("parent_goal_ids"))
    legacy = e.get("parent_goal_id")
    return _clamp_goal_ids([legacy] if legacy else [])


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
             parent_goal_ids: Optional[list] = None,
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
        parent_goal_ids: list of goal ids из goals_store (опц). Use case —
                          задача может закрывать одновременно recurring
                          («кушать 3 раза в день») и constraint («здоровое
                          питание»).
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
    cleaned_goals = _clamp_goal_ids(parent_goal_ids)
    if cleaned_goals:
        entry["parent_goal_ids"] = cleaned_goals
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
    """Slice 0e: feed task lifecycle events into BaddleAxisPosterior posteriors.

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
    obs["task_estimation_ratio"] = clamp01(ratio / 2.0)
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
        - Task event 'start' с активити_id ссылкой + state_snapshot
          (substrate state в момент start, для post-completion overrun
          analysis).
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
    entry = {
        "action": "start",
        "id": task_id,
        "activity_id": activity_id,
    }
    # Snapshot substrate state — used при complete для overrun calibration.
    try:
        from src.substrate import get_global_rgk
        from src.process.task_state_match import state_snapshot
        entry["state_snapshot"] = state_snapshot(get_global_rgk())
    except Exception as e:
        log.debug(f"start_task: state_snapshot failed: {e}")
    _append(entry)
    return activity_id


def complete_task(task_id: str) -> None:
    """Mark task done. Slice 0e: emits task_completion_event +
    task_estimation_accuracy (если есть actual duration) → personal posteriors,
    включая per-category. Slice 5d: hooks per-category recovery tracker.
    Slice 5f: hooks per-category contour distribution posterior."""
    task = get_task(task_id)
    _append({"action": "done", "id": task_id})
    if task is not None:
        obs = _task_completion_observations(task)
        category = task.get("category")
        _emit_personal_observations(obs, category=category)
        if category:
            try:
                from src.substrate import get_global_rgk
                rgk = get_global_rgk()
                # Slice 5d: per-category recovery tracking
                rgk.emit_task_completion(category)
                # Slice 5f: per-category contour distribution posterior.
                # Только если task имел explicit contours field — observation
                # на user-stated distribution для этой category.
                contours = task.get("contours")
                if contours:
                    rgk.emit_task_completion_contours(category, contours)
                # Slice 5g: per-category estimation ratio stats (log-space
                # Welford). Только если task имел estimated + actual duration.
                estimated = task.get("estimated_duration_min")
                actual = _resolve_actual_duration_min(task)
                if estimated and actual and float(estimated) > 0 and float(actual) > 0:
                    rgk.emit_estimation_ratio(category,
                                                float(actual) / float(estimated))
                # Power inputs auto-inference: per-category outcome counts.
                rgk.emit_task_outcome(category, "complete")
                # Task × state overrun calibration (todo-20). Если task имел
                # estimated + actual + state_snapshot_at_start с bucket —
                # пишем completion + overrun flag в per-(category, bucket).
                if estimated and actual and float(estimated) > 0 and float(actual) > 0:
                    from src.process.task_state_match import (
                        is_overrun, state_bucket,
                    )
                    snap = task.get("state_snapshot_at_start") or {}
                    bucket = snap.get("bucket") or state_bucket(rgk)
                    overrun = is_overrun(float(estimated), float(actual))
                    rgk.emit_task_overrun(category, bucket, overrun)
                # 4F stress response attribution (todo-20 Friston frame).
                # Complete под R2_Stress dominant = "fight" (push through).
                from src.process.task_state_match import attribute_stress_response
                attribute_stress_response(rgk, "complete")
            except Exception as e:
                log.debug(f"complete_task hooks failed: {e}")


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
        category = task.get("category")
        _emit_personal_observations(
            {"task_abandon_event": 1.0},
            category=category,
        )
        # Power inputs auto-inference + 4F stress response.
        if category:
            try:
                from src.substrate import get_global_rgk
                rgk = get_global_rgk()
                rgk.emit_task_outcome(category, "abandon")
                # 4F: abandon под R2_Stress dominant = "flight" (escape).
                from src.process.task_state_match import attribute_stress_response
                attribute_stress_response(rgk, "abandon")
            except Exception as e:
                log.debug(f"abandon_task hooks failed: {e}")


def touch_task(task_id: str) -> None:
    """Set touched_today flag. Called by activity_log.stop_activity на
    reason='switch' или 'day_end' если task ещё не done.

    4F: если task уже была touched_today AND R2_Stress dominant сейчас →
    repeated return без progress = «freeze» pattern.
    """
    task = get_task(task_id)
    already_touched = bool(task and task.get("touched_today"))
    _append({"action": "touch", "id": task_id})
    if already_touched:
        try:
            from src.substrate import get_global_rgk
            from src.process.task_state_match import attribute_stress_response
            attribute_stress_response(get_global_rgk(), "touch_no_progress")
        except Exception as e:
            log.debug(f"touch_task 4f hook failed: {e}")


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


def find_active_task_fuzzy(text: str,
                              threshold: float = 0.6) -> Optional[str]:
    """Fuzzy match со substring shortcut + difflib ratio fallback. Returns
    task_id of best match, либо None.

    Used after exact match miss в `/activity/start` — «приготовил ужин с
    семьёй сегодня» → match существующую task «ужин с семьёй».

    Algorithm:
      1. Если task_text — substring activity_text (или наоборот, при условии
         min length) → score = 1.0 (instant match).
      2. Иначе `SequenceMatcher.ratio()` на normalized strings.
      3. Best score >= threshold → match. Threshold 0.6 балансирует между
         «приготовил ужин» / «ужин» (high) и «позвонить маме» / «позвонить
         врачу» (~0.55, ниже threshold → no match).
    """
    if not text:
        return None
    needle = text.strip().lower()
    if not needle:
        return None
    from difflib import SequenceMatcher
    live = {STATUS_BACKLOG, STATUS_SCHEDULED, STATUS_DEFERRED, STATUS_IN_PROGRESS}
    best_id, best_score = None, threshold
    for t in _replay()["tasks"].values():
        if t.get("status") not in live:
            continue
        candidate = (t.get("text") or "").strip().lower()
        if not candidate:
            continue
        # Substring shortcut: task text целиком содержится в activity name
        # (или наоборот при достаточной length).
        if len(candidate) >= 4 and candidate in needle:
            return t["id"]
        if len(needle) >= 4 and needle in candidate:
            return t["id"]
        score = SequenceMatcher(None, needle, candidate).ratio()
        if score >= best_score:
            best_score = score
            best_id = t["id"]
    return best_id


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


def set_task_goals(task_id: str, goal_ids: list) -> bool:
    """Replace parent_goal_ids на task. Empty list = unlink all goals.

    Используется UI re-link (per-task editor). Возвращает True если task
    found, False иначе. Не валидирует существование goal_ids в goals_store
    (caller-responsible если нужно).
    """
    if get_task(task_id) is None:
        return False
    cleaned = _clamp_goal_ids(goal_ids)
    _append({
        "action": "update",
        "id": task_id,
        "fields": {"parent_goal_ids": cleaned},
    })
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
               (исторически evening retro смотрел только эту ось); значения
               V/U/interest принимаются для targeted retro по другим осям.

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

# ── Power inputs cost projection (Slice 5 Phase D) ─────────────────────────


_DEFAULT_CONTOURS_PER_CATEGORY: dict = {
    "work":     {"phys": 0.05, "affect": 0.15, "cogload": 0.80},
    "health":   {"phys": 0.70, "affect": 0.10, "cogload": 0.20},
    "food":     {"phys": 0.60, "affect": 0.10, "cogload": 0.30},
    "social":   {"phys": 0.10, "affect": 0.70, "cogload": 0.20},
    "learning": {"phys": 0.00, "affect": 0.20, "cogload": 0.80},
}
_FALLBACK_CONTOURS = {"phys": 0.20, "affect": 0.30, "cogload": 0.50}


def _default_contours_for_category(category: Optional[str], rgk=None) -> dict:
    """Per-category contour distribution. Slice 5f: posterior-aware.

    Cold start: hardcoded prior из `_DEFAULT_CONTOURS_PER_CATEGORY`
    (median-person — marathon/health=phys, chat/social=affect, work=cogload).
    После accumulation (≥`_DISTRIBUTION_MIN_SAMPLES` completed tasks с
    explicit contours для этой category) — read posterior estimate.

    Args:
        category: task category или None → fallback distribution.
        rgk: optional РГК — если задан, читает per-category posterior через
             `category_contour_estimate`. None → defensive resilience для
             substrate-unavailable case (e.g. io/routes/tasks.py:237 except
             branch когда `get_global_rgk()` fails) → только hardcoded prior,
             identity behavior.

    Returns: normalized {phys, affect, cogload}.
    """
    prior = (dict(_FALLBACK_CONTOURS) if category is None else
             dict(_DEFAULT_CONTOURS_PER_CATEGORY.get(category, _FALLBACK_CONTOURS)))
    if rgk is None or category is None:
        return prior
    try:
        return rgk.category_contour_estimate(category, prior)
    except Exception:
        return prior


def _project_task_cost(task: dict, rgk=None) -> tuple[float, float, float]:
    """Power inputs (V/U/interest/contours) → vector cost per контур.

    V (volume) — объём шагов; U (uncertainty) — сколько неизвестных;
    interest — мотивация (low interest усиливает «трату» при той же V/U).

    Math:
        base = V × (0.5 + 0.5×U) × (2 - interest), clamp [0, 1]
        cost_phys    = base × contours.phys
        cost_affect  = base × contours.affect
        cost_cogload = base × contours.cogload

    None-defaults: V=0.5, U=0.3, interest=0.5 (median-person prior).

    Args:
        task: task dict (см. `add_task`); читает volume/uncertainty/interest/
              contours/category.

    Returns:
        (phys_cost, affect_cost, cogload_cost) ∈ [0, 1] each.
    """
    V = task.get("volume")
    if V is None:
        V = 0.5
    U = task.get("uncertainty")
    if U is None:
        U = 0.3
    interest = task.get("interest")
    if interest is None:
        interest = 0.5
    V = clamp01(float(V))
    U = clamp01(float(U))
    interest = clamp01(float(interest))

    base = V * (0.5 + 0.5 * U) * (2.0 - interest)
    base = clamp01(base)

    contours = task.get("contours") or _default_contours_for_category(
        task.get("category"), rgk=rgk)
    return (
        base * float(contours.get("phys", 0.2)),
        base * float(contours.get("affect", 0.3)),
        base * float(contours.get("cogload", 0.5)),
    )


def can_take_task(task: dict, rgk) -> tuple[bool, Optional[str]]:
    """Vector capacity check — выдержит ли user эту task сейчас.

    Каждый контур имеет headroom = 1 - pressure_per_contour. Cost > headroom
    на любом контуре → блокируем + возвращаем blocking contour name.

    Args:
        task: task dict с Power inputs (или их default).
        rgk: РГК instance — `rgk.project("capacity")` даёт per-contour pressure.

    Returns:
        (ok: bool, blocking_contour: str | None). Когда ok=False — second
        element name of overloaded contour ("phys" / "affect" / "cogload").
    """
    cost = _project_task_cost(task, rgk=rgk)
    cap = rgk.project("capacity")
    pressure_per_contour = (
        float(cap.get("phys_pressure", 0.0)),
        float(cap.get("affect_pressure", 0.0)),
        float(cap.get("cogload_pressure", 0.0)),
    )
    contour_names = ("phys", "affect", "cogload")
    for name, c, p in zip(contour_names, cost, pressure_per_contour):
        if c > (1.0 - p):
            return False, name
    return True, None


def select_tasks_for_briefing(pressure: float = 0.0,
                                max_count: Optional[int] = None,
                                target_date: Optional[str] = None,
                                rgk=None,
                                ) -> list[dict]:
    """Slice 1 (Rule 8): continuous capacity-aware matching + Slice 5 Phase D
    vector cost projection.

    Args:
        pressure: capacity pressure ∈ [0, 1] (см. РГК.project("capacity")
                  ["pressure"]). 0 = green/no load, 1 = red/full overload.
        max_count: override default count.
        target_date: YYYY-MM-DD (default — сегодня).
        rgk: optional РГК instance для per-contour vector cost filter (Slice 5
             Phase D). None → только complexity filter (caller сам выбирает
             включать vector cost — explicit optional configuration).

    Returns: 0..max_count tasks отфильтрованных + diversified by category.

    Algorithm:
      1. Smooth gradient bucket replacement (Slice 1):
         - max_complexity = 1.0 - 0.7 × pressure   (0.0 → 1.0; 1.0 → 0.3)
         - max_count       = round(4 × (1 - pressure))   (0.0 → 4; 1.0 → 0)
      2. Bias-adjusted complexity filter (Slice 0e per-category posteriors).
      3. Vector cost filter (Slice 5 Phase D) — если rgk задан, отбрасываем
         tasks где `can_take_task` = False (cost > headroom на любом контуре).
      4. Diversify by category — не более 1 на category если есть выбор.
    """
    pressure = clamp01(float(pressure))
    derived_max_complexity = max(0.0, 1.0 - 0.7 * pressure)
    derived_max_count = max(0, int(round(4.0 * (1.0 - pressure))))
    cap = max_count if max_count is not None else derived_max_count
    cap = max(0, min(cap, 10))
    if cap == 0:
        return []

    candidates = list_backlog_for_day(target_date)
    # Bias-adjusted complexity (Slice 0e posterior). Without per-category
    # evidence bias=1.0 (no correction). None complexity → 0.5 default.
    from .calibration import adjusted_complexity
    filtered = [
        t for t in candidates
        if adjusted_complexity(t.get("estimated_complexity"),
                                 t.get("category")) <= derived_max_complexity
    ]

    # Slice 5 Phase D: vector cost filter. Skip tasks которые перегрузят
    # любой контур поверх текущего pressure.
    if rgk is not None:
        filtered = [t for t in filtered if can_take_task(t, rgk)[0]]

    # Slice 5d: per-category recovery bias. Sort filtered tasks так чтобы
    # categories с low recovery factor (recently completed) ушли в конец.
    # Identity behavior до accumulation (factor=1.0 для всех → preserves
    # original order через stable sort).
    if rgk is not None:
        filtered.sort(
            key=lambda t: -float(rgk.category_recovery_factor(t.get("category") or "")),
        )

    # Diversify by category — one of each first, then fill by priority.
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
