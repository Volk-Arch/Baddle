"""Yesterday stats aggregator — для morning briefing card.

Pulls structural stats (activity hours / tasks closed / goal events) за
прошлые локальные сутки. NO LLM call here — это быстрый aggregator.
LLM summary живёт отдельно в `src/llm/yesterday_summary.py` и вызывается
через `/briefings/yesterday-summary` endpoint on demand.

Single source: один pass по каждому event log с date-window filter.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Optional

log = logging.getLogger(__name__)


def _yesterday_local_bounds(ref_ts: Optional[float] = None) -> tuple[float, float]:
    """Local-day bounds для «вчера». Returns (start_ts, end_ts) — start
    inclusive, end exclusive."""
    ref_dt = datetime.fromtimestamp(ref_ts) if ref_ts else datetime.now()
    today_start = datetime.combine(ref_dt.date(), datetime.min.time())
    yesterday_start = today_start - timedelta(days=1)
    return yesterday_start.timestamp(), today_start.timestamp()


def _ymd(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d")


def collect_yesterday_stats(ref_ts: Optional[float] = None) -> dict:
    """Aggregate stats за вчера. Pure data — no LLM, no formatting.

    Args:
        ref_ts: optional reference timestamp (default = now). Yesterday =
                ref_ts.local_date - 1 day.

    Returns:
        {
          "date": "YYYY-MM-DD",
          "activity": {total_h, switches, by_category_h, top_names},
          "tasks":    {done: [...], abandoned: [...], deferred: [...]},
          "goals":    {recurring_instances: {goal_id: count},
                        violations: {goal_id: count},
                        details: [{goal_id, goal_text, kind, count, role}]},
        }
    """
    start_ts, end_ts = _yesterday_local_bounds(ref_ts)
    ymd = _ymd(start_ts)

    # Activity stats — reuse existing day_summary (его _day_bounds расходится
    # на ts вместо date, но он clip'ает activities по day boundaries; pass
    # mid-of-yesterday чтобы попасть в правильный день).
    mid_ts = (start_ts + end_ts) / 2
    activity_summary = _safe_activity_summary(mid_ts)

    # Tasks closed yesterday — _read_all() и filter по completed_at /
    # abandoned_at / deferred_at в yesterday window.
    tasks_done, tasks_abandoned, tasks_deferred = _collect_task_closures(
        start_ts, end_ts)

    # Goal events — instance + violation events с ts в window.
    goal_stats = _collect_goal_events(start_ts, end_ts)

    return {
        "date": ymd,
        "activity": {
            "total_h":        activity_summary.get("total_tracked_h", 0.0),
            "switches":       activity_summary.get("switches", 0),
            "by_category_h":  activity_summary.get("by_category_h", {}),
            "top_names":      activity_summary.get("top_names", []),
            "activity_count": activity_summary.get("activity_count", 0),
        },
        "tasks": {
            "done":      tasks_done,
            "abandoned": tasks_abandoned,
            "deferred":  tasks_deferred,
        },
        "goals": goal_stats,
    }


def _safe_activity_summary(ts: float) -> dict:
    try:
        from ..storage.activity_log import day_summary
        return day_summary(ts=ts) or {}
    except Exception as e:
        log.debug(f"yesterday_stats: activity_summary failed: {e}")
        return {}


def _collect_task_closures(start_ts: float, end_ts: float
                            ) -> tuple[list, list, list]:
    """Walk task events за окно — собираем close events.

    Returns (done, abandoned, deferred), each list of {id, text, category}.
    """
    done, abandoned, deferred = [], [], []
    try:
        from ..storage import tasks as tasks_module
        # Replay чтобы получить text/category для closed task ids.
        all_tasks = tasks_module._replay().get("tasks", {})
        for t in all_tasks.values():
            entry = {"id": t.get("id"), "text": t.get("text"),
                     "category": t.get("category")}
            ca = t.get("completed_at")
            if ca and start_ts <= float(ca) < end_ts:
                done.append(entry)
                continue
            ab = t.get("abandoned_at")
            if ab and start_ts <= float(ab) < end_ts:
                ent = dict(entry)
                ent["reason"] = t.get("abandon_reason")
                abandoned.append(ent)
                continue
            df = t.get("deferred_at")
            if df and start_ts <= float(df) < end_ts:
                deferred.append(entry)
    except Exception as e:
        log.debug(f"yesterday_stats: task closures failed: {e}")
    return done, abandoned, deferred


def _collect_goal_events(start_ts: float, end_ts: float) -> dict:
    """Walk goals.jsonl events за окно. Aggregate по goal_id.

    Returns {
      recurring_instances: {goal_id: count},
      violations: {goal_id: count},
      details: [{goal_id, goal_text, kind, count, role}],
    }
    """
    instances: dict = {}
    violations: dict = {}
    try:
        from ..storage import goals_store
        events = goals_store._read_all()
        for e in events:
            ts = float(e.get("ts") or 0)
            if not (start_ts <= ts < end_ts):
                continue
            action = e.get("action")
            gid = e.get("id")
            if not gid:
                continue
            if action == "instance":
                instances[gid] = instances.get(gid, 0) + 1
            elif action == "violation":
                violations[gid] = violations.get(gid, 0) + 1
        # Build details
        details = []
        all_goals = {}
        try:
            for g in goals_store.list_goals(limit=200):
                all_goals[g.get("id")] = g
        except Exception:
            pass
        for gid, cnt in instances.items():
            g = all_goals.get(gid, {})
            details.append({
                "goal_id": gid, "goal_text": g.get("text") or gid,
                "kind": g.get("kind") or "recurring",
                "count": cnt, "role": "covered",
            })
        for gid, cnt in violations.items():
            g = all_goals.get(gid, {})
            details.append({
                "goal_id": gid, "goal_text": g.get("text") or gid,
                "kind": g.get("kind") or "constraint",
                "count": cnt, "role": "violated",
            })
    except Exception as e:
        log.debug(f"yesterday_stats: goal events failed: {e}")
    return {
        "recurring_instances": instances,
        "violations":          violations,
        "details":             details,
    }


def has_meaningful_data(stats: dict) -> bool:
    """True если есть что показать (хотя бы activity hours или task closure
    или goal event). Используется builder'ом briefing — empty stats =
    пропустить section."""
    if not stats:
        return False
    act = stats.get("activity") or {}
    if (act.get("total_h") or 0) > 0:
        return True
    tasks = stats.get("tasks") or {}
    if any(tasks.get(k) for k in ("done", "abandoned", "deferred")):
        return True
    goals = stats.get("goals") or {}
    if goals.get("recurring_instances") or goals.get("violations"):
        return True
    return False
