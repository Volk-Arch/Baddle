"""Morning briefing — regime-driven task selection + RU template.

Forward-looking, NOT V1's backward yesterday-recap (`yesterday_summary.py`):
the briefing reads the substrate's *current* state and shapes which active
goals to surface. Composes on Phase 3e — `estimate_task_cost` +
`can_take_task` give the per-goal capacity verdict; the regime decides the
overall posture:

  REST            → skip — don't push tasks when the substrate is resting
  FLOW            → ambitious — surface all active goals, heaviest first
  PROTECT/CONFESS → gentle — fitting tasks first; tasks that fail the gate
                    are flagged `decompose` (break into micro-steps)

`dominant_loop` refines the regime through `capacity_policy.get_policy`
(FLOW under an R2_Stress loop → PROTECT) so the briefing posture matches
the LLM-budget posture. Pure functions — the Runtime gathers the live
state + active goals.
"""

from __future__ import annotations

from typing import Any

from memory.graph import Node
from process.capacity_policy import get_policy
from process.task_power import can_take_task, estimate_task_cost


# Regime → briefing opener (RU). Projection-derived tone — NOT a hardcoded
# recovery-% threshold (V1 io/routes/briefings.py baked «if recovery >= 80%
# …» into the template; that is the debt the V3 plan flags).
_REGIME_OPENER = {
    "FLOW": "Ресурс есть — можно браться за крупное.",
    "PROTECT": "Субстрат бережётся — только то, что точно по силам.",
    "CONFESS": "Тихий день — мягкие шаги, без перегруза.",
    "REST": "Отдых. Сегодня без задач.",
}


def select_tasks_for_briefing(
    goals: list[Node],
    sync_regime: str,
    dominant_loop: str | None,
    capacity_pressure: dict[str, float],
) -> dict[str, Any]:
    """Pick + shape active goals for a briefing, regime-driven.

    `dominant_loop` refines the regime via `capacity_policy.get_policy`
    (FLOW + R2_Stress → PROTECT). Returns `{regime, skip, tasks}` — `skip`
    (REST) means no briefing. Each task: `{goal_id, text, cost, fits,
    blocking_contour, decompose}`, ordered FLOW-ambitious (heaviest first)
    or gently (fitting tasks first, lightest within each group).
    """
    policy = get_policy(sync_regime, dominant_loop)
    regime = "PROTECT" if policy.get("refined_from") else sync_regime

    if regime == "REST":
        return {"regime": regime, "skip": True, "tasks": []}

    items: list[dict] = []
    for g in goals:
        cost = estimate_task_cost(g)
        ok, blocking = can_take_task(cost, capacity_pressure, regime)
        items.append({
            "goal_id": g.id,
            "text": g.text,
            "cost": cost,
            "fits": ok,
            "blocking_contour": blocking,
            "decompose": (not ok) and regime in ("PROTECT", "CONFESS"),
        })

    if regime == "FLOW":
        items.sort(key=lambda it: -sum(it["cost"].values()))  # ambitious
    else:
        # PROTECT / CONFESS — fitting tasks first, lightest within each group
        items.sort(key=lambda it: (not it["fits"], sum(it["cost"].values())))

    return {"regime": regime, "skip": False, "tasks": items}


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
        pass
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
        pass
    return text
