"""Morning briefing — substrate-state-driven task selection + RU template.

Forward-looking, NOT V1's backward yesterday-recap (`yesterday_summary.py`):
the briefing reads the substrate's *current* state and shapes which active
goals to surface. Composes on Phase 3e — `estimate_task_cost` +
`can_take_task` give the per-goal capacity verdict; substrate's continuous
policy (от `capacity_policy.get_policy(state)`) shapes the posture:

  policy.tone == "focused" → ambitious — heaviest first
  policy.tone == "gentle"  → gentle — fitting first, lightest within
  policy.budget_iter << 10 → skip — substrate too quiet к push tasks

Substrate's «defending» chem state tightens `headroom_factor` so the gate
naturally drops over-budget tasks. UI opener label still uses sync_regime()
projection (UI labels OK — Rule 8 exception).
"""

from __future__ import annotations

from typing import Any

from core.projections import sync_regime
from core.state_vector import StateVector
from memory.graph import Node
from process.capacity_policy import get_policy
from process.task_power import can_take_task, estimate_task_cost
from utils.swallow import swallowed


# UI opener — keyed by `sync_regime()` projection (UI label). Display only.
_REGIME_OPENER = {
    "FLOW": "Ресурс есть — можно браться за крупное.",
    "PROTECT": "Субстрат бережётся — только то, что точно по силам.",
    "CONFESS": "Тихий день — мягкие шаги, без перегруза.",
    "REST": "Отдых. Сегодня без задач.",
}

# Below this LLM-iteration budget the substrate is too quiet к push tasks.
# Derived от continuous policy.budget_iter (chem-state blend; defensive
# anchors carry 8, engaged 50). 10 captures «mostly defensive» regions.
_QUIET_BUDGET = 10


def select_tasks_for_briefing(
    goals: list[Node],
    state: StateVector,
    capacity_pressure: dict[str, float],
) -> dict[str, Any]:
    """Pick + shape active goals for а briefing — substrate-state-driven.

    Returns `{regime, skip, tasks}` где `regime` = `sync_regime()` UI label
    (display only). `skip` true когда substrate's continuous policy budget
    is below the quiet threshold; `tasks` ordered ambitious vs gentle by
    policy tone (focused vs gentle).
    """
    policy = get_policy(state)
    regime_label = sync_regime(state)

    if policy["budget_iter"] < _QUIET_BUDGET:
        return {"regime": regime_label, "skip": True, "tasks": []}

    headroom = float(policy["headroom_factor"])
    gentle = policy["tone"] == "gentle"

    items: list[dict] = []
    for g in goals:
        cost = estimate_task_cost(g)
        ok, blocking = can_take_task(cost, capacity_pressure, headroom)
        items.append({
            "goal_id": g.id,
            "text": g.text,
            "cost": cost,
            "fits": ok,
            "blocking_contour": blocking,
            "decompose": (not ok) and gentle,
        })

    if not gentle:
        items.sort(key=lambda it: -sum(it["cost"].values()))  # ambitious
    else:
        # gentle — fitting tasks first, lightest within each group
        items.sort(key=lambda it: (not it["fits"], sum(it["cost"].values())))

    return {"regime": regime_label, "skip": False, "tasks": items}


def render_briefing(selection: dict[str, Any]) -> str:
    """Assemble the RU briefing text from a `select_tasks_for_briefing`
    result. Pure template — sections, no LLM (the endpoint may polish)."""
    regime = selection.get("regime", "FLOW")
    opener = _REGIME_OPENER.get(regime, _REGIME_OPENER["FLOW"])
    if selection.get("skip"):
        return opener
    tasks = selection.get("tasks", [])
    if not tasks:
        return f"{opener}\n\nАктивных целей нет."
    lines = [opener, ""]
    for it in tasks:
        if it.get("decompose"):
            mark, suffix = "⚠", (
                f" — разбей на шаги (перегруз: {it['blocking_contour']})"
            )
        elif not it.get("fits"):
            mark, suffix = "•", (
                f" — впритык по контуру «{it['blocking_contour']}»"
            )
        else:
            mark, suffix = "•", ""
        lines.append(f"  {mark} {it['text']}{suffix}")
    return "\n".join(lines)


# ── Autonomous morning post — once per morning, into the chat feed ──────────
# The briefing is forward-looking and rules-based (no LLM). Posted proactively
# as a substrate message so the day opens with baddle's read of where things
# stand — gated by the morning window + once/day + the assertiveness voice knob
# (silent → no proactive post; the Goals tab still shows it on demand).

_MORNING_START_HOUR = 6
_MORNING_END_HOUR = 11


def maybe_morning_briefing(rt: Any, now=None) -> str | None:
    """Post the morning briefing into the chat feed once per morning. Returns
    the posted text, or None if skipped. Best-effort — never breaks the tick."""
    import datetime as _dt
    now = now or _dt.datetime.now()
    if not (_MORNING_START_HOUR <= now.hour < _MORNING_END_HOUR):
        return None
    today_iso = now.date().isoformat()
    if getattr(rt, "_last_morning_briefing_date", None) == today_iso:
        return None
    # Respect the voice knob — silent → baddle doesn't open the day unprompted.
    try:
        from process.self_goals import VOICE_SILENT, voice_level
        if voice_level(getattr(rt.substrate, "assertiveness", 0.5)) == VOICE_SILENT:
            return None
    except Exception:
        swallowed()
    try:
        b = rt.morning_briefing()
    except Exception:
        return None
    if not b or b.get("skip"):
        return None                  # REST day — don't mark, posture may lift later
    text = (b.get("text") or "").strip()
    if not text:
        return None
    rt._last_morning_briefing_date = today_iso
    try:
        rt._emit_event("briefing", {
            "when": "morning", "text": text[:600], "regime": b.get("regime"),
        })
    except Exception:
        swallowed()
    return text
