"""Activity intent router — auto-task creation от free-form activity text.

V1 had separate activity_log layer with start/stop events that auto-linked
or auto-created tasks. V2 паттерн simpler — tasks already carry their own
activity state (last_start_ts / accumulated_seconds). This module bridges
free-form user text («делаю код-ревью», «закончил с дизайном») к the task
lifecycle without forcing the user к click buttons.

Three actions:
  - start  — find_active_task_fuzzy matches OR auto-create новую task,
             then start_task
  - pause  — find in_progress task, touch_task (preserves task с
             touched_today flag — V1 «switch» semantic)
  - done   — find in_progress task, complete_task

Intent detection — rule-based (Russian + English keyword anchors). LLM
fallback не нужен: user activity announcements are short и formulaic.
If no intent matched и task already in_progress, default к pause;
otherwise default к start.

Companion paradigm: user can просто пишет «приступил к презентации», и
substrate auto-creates a task + starts tracking. No friction. Substrate
learns category prior через subsequent completions.
"""

from __future__ import annotations

import re
from typing import Any

from memory.graph import ActionGraph
from process.tasks import (
    LIVE_STATUSES,
    STATUS_IN_PROGRESS,
    add_task,
    find_active_task_fuzzy,
    get_task,
    list_tasks,
    start_task as _start_task,
)
from utils.swallow import swallowed


# Intent keywords — Russian first (target audience), English as fallback.
# Match on the WHOLE phrase так что «закончил с задачей» triggers done
# regardless of object. Order matters in detect_activity_intent — first
# match wins (done > start > pause).
_DONE_KEYWORDS = (
    "закончил", "закончила", "закончили",
    "доделал", "доделала",
    "сделал", "сделала",
    "готово", "готов",
    "done", "finished",
)
_PAUSE_KEYWORDS = (
    "пауза", "отвлёкся", "отвлекся", "отвлеклась",
    "переключаюсь", "позже", "потом",
    "перерыв",
    "paused", "switching",
)
_START_KEYWORDS = (
    "делаю", "начал", "начала", "приступил", "приступила",
    "займусь", "беру", "взялся",
    "started", "starting", "doing",
)


def detect_activity_intent(text: str) -> str | None:
    """Returns "start" | "pause" | "done" | None. Lowercase substring match
    on Russian + English anchors. None when no keyword found — caller picks
    default based on whether а task is already in_progress."""
    if not text:
        return None
    s = str(text).lower()
    # Order: done first (some phrases like «сделал» can clash с start).
    for kw in _DONE_KEYWORDS:
        if kw in s:
            return "done"
    for kw in _PAUSE_KEYWORDS:
        if kw in s:
            return "pause"
    for kw in _START_KEYWORDS:
        if kw in s:
            return "start"
    return None


_FILLER_PATTERNS = [
    # Leading verbs / pronouns — drop so the task text reads cleanly.
    # Preposition match requires whitespace на обе стороны so single-letter
    # «к» / «с» в начале word don't get consumed (e.g. «код-ревью»).
    re.compile(
        r"^(я\s+|сейчас\s+|тут\s+|вот\s+|так\s+)?"
        r"(начал[аи]?|приступил[аи]?|делаю|займусь|беру|взялся|"
        r"закончил[аи]?|доделал[аи]?|сделал[аи]?|готов[оа]?|"
        r"перерыв|пауза|отвлёкся|отвлекся|переключаюсь|позже|потом)"
        r"(\s+(к|с|на|над)\s+|\s+)",
        re.IGNORECASE,
    ),
    # Trailing keyword («дизайн готово»).
    re.compile(
        r"\s*(готов[оа]?|сделан[оа]?|закончен[оа]?|done|finished)\s*$",
        re.IGNORECASE,
    ),
]


def extract_task_text(activity_text: str) -> str:
    """Strip leading intent verb so the task text reads cleanly.

      «приступил к презентации» → «презентации»
      «закончил код-ревью» → «код-ревью»
      «делаю отчёт по продажам» → «отчёт по продажам»

    Falls back к the original text if stripping leaves nothing.
    """
    s = str(activity_text or "").strip()
    if not s:
        return s
    cleaned = s
    for pat in _FILLER_PATTERNS:
        cleaned = pat.sub("", cleaned).strip()
    return cleaned or s


def _find_in_progress(graph: ActionGraph, text: str | None) -> int | None:
    """Find currently in_progress task. If text given, prefer fuzzy match;
    fallback к the single in_progress task if there's exactly one."""
    if text:
        candidates = [
            n for n in graph.committed_nodes()
            if n.type == "task"
            and n.extras.get("status") == STATUS_IN_PROGRESS
        ]
        # Restrict fuzzy match к in_progress task texts.
        needle = text.strip().lower()
        if needle:
            from difflib import SequenceMatcher
            best_id, best_score = None, 0.5  # lower threshold for in-progress
            for n in candidates:
                cand = (n.text or "").strip().lower()
                if not cand:
                    continue
                if cand in needle or needle in cand:
                    return n.id
                score = SequenceMatcher(None, needle, cand).ratio()
                if score >= best_score:
                    best_score = score
                    best_id = n.id
            if best_id is not None:
                return best_id
    # No text or no fuzzy hit — return single in_progress если ровно один.
    in_prog = [
        n for n in graph.committed_nodes()
        if n.type == "task"
        and n.extras.get("status") == STATUS_IN_PROGRESS
    ]
    if len(in_prog) == 1:
        return in_prog[0].id
    return None


def route_activity(
    runtime: Any,
    text: str,
    intent: str | None = None,
    category: str | None = None,
    base_minutes: int | None = None,
) -> dict[str, Any]:
    """Top-level dispatch — connects activity text → task lifecycle action.

    Args:
        runtime: Runtime instance — uses runtime.graph + Runtime.complete_task
            / touch_task / start_task для lifecycle. Runtime wrappers fire
            calibration absorb + 4F attribution.
        text: free-form user input («делаю код-ревью»).
        intent: optional override; если None, detect_activity_intent infers.
        category: optional category для auto-created task.
        base_minutes: optional duration estimate для auto-created task.

    Returns:
        {
            "ok": bool,
            "action": "start" | "pause" | "done" | "noop",
            "task_id": int | None,
            "matched": bool — fuzzy-matched existing task vs created новый,
            "created": bool — auto-created новую task,
            "task_text": str — final task text used,
        }
    """
    graph = runtime.graph
    raw = str(text or "").strip()
    if not raw:
        return {"ok": False, "action": "noop", "error": "empty text"}

    # Detect intent если не передан.
    if intent is None:
        intent = detect_activity_intent(raw)
    # Default intent: pause if а task already in_progress (user likely
    # signaling «switching»); start otherwise.
    if intent is None:
        intent = "pause" if _find_in_progress(graph, None) is not None else "start"

    # Goal proposal (LLM, by meaning) — «пообедал» → habit «Питание 3×» (instance),
    # «съел фастфуд» → constraint «Не есть нездоровое» (violation). Only a PROPOSAL:
    # the user confirms before it counts; never auto-creates a task or auto-records.
    # Skipped for explicit pause (that's task-flow).
    if intent != "pause":
        try:
            from process.goals import list_goals
            from process.llm_task_power import classify_activity_goal_match
            cands = (list_goals(graph, status="active", kind="recurring")
                     + list_goals(graph, status="active", kind="constraint"))
            if cands:
                m = classify_activity_goal_match(runtime, raw, [
                    {"id": g.id, "text": g.text, "kind": g.extras.get("kind"),
                     "polarity": g.extras.get("polarity"),
                     "schedule": g.extras.get("schedule")} for g in cands])
                if m:
                    hg = next((g for g in cands if str(g.id) == str(m["goal_id"])), None)
                    if hg is not None:
                        return {
                            "ok": True, "action": "propose_goal",
                            "proposed_goal": {
                                "goal_id": hg.id, "text": hg.text,
                                "kind": m["action"],   # "instance" | "violation"
                                "reason": m.get("reason", ""),
                            },
                            "matched": False, "created": False, "task_text": raw,
                        }
        except Exception:
            swallowed()

    task_text = extract_task_text(raw)

    if intent == "done":
        tid = _find_in_progress(graph, task_text)
        if tid is None:
            # Fallback к live (non-terminal) fuzzy match.
            tid = find_active_task_fuzzy(graph, task_text)
        if tid is None:
            return {
                "ok": False, "action": "done", "task_id": None,
                "matched": False, "created": False,
                "task_text": task_text,
                "error": "no live task to complete",
            }
        runtime.complete_task(tid)
        return {
            "ok": True, "action": "done", "task_id": tid,
            "matched": True, "created": False,
            "task_text": get_task(graph, tid).text if get_task(graph, tid) else task_text,
        }

    if intent == "pause":
        tid = _find_in_progress(graph, task_text)
        if tid is None:
            return {
                "ok": False, "action": "pause", "task_id": None,
                "matched": False, "created": False,
                "task_text": task_text,
                "error": "no in-progress task to pause",
            }
        runtime.touch_task(tid)
        return {
            "ok": True, "action": "pause", "task_id": tid,
            "matched": True, "created": False,
            "task_text": get_task(graph, tid).text if get_task(graph, tid) else task_text,
        }

    # intent == "start" (or fallback).
    # Try fuzzy match first; create new если no hit.
    tid = find_active_task_fuzzy(graph, task_text)
    created = False
    if tid is None:
        try:
            tid = add_task(
                graph, task_text,
                category=category,
                base_minutes=base_minutes,
            )
            created = True
        except ValueError as e:
            return {
                "ok": False, "action": "start", "task_id": None,
                "matched": False, "created": False,
                "task_text": task_text,
                "error": str(e),
            }
    _start_task(graph, tid)
    return {
        "ok": True, "action": "start", "task_id": tid,
        "matched": not created, "created": created,
        "task_text": get_task(graph, tid).text if get_task(graph, tid) else task_text,
    }
