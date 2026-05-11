"""Briefings — TimeWaves circadian-triggered LLM summaries.

V1 had morning/evening briefing cards. V2 mirror: scheduled LLM call с
substrate context + recent activity (tasks closed, goals progressed,
autonomous thoughts, chat counts) → adds graph node type='briefing'.

Auto-trigger: circadian phase enters morning (~7am) or evening (~22pm)
window + cooldown >18h since last same-kind briefing.

См. ../../planning/roadmap.md § P8.
"""

from __future__ import annotations

import datetime as _dt
import math
from typing import Any, Optional

from core.soul import Substrate
from core.state_vector import StateVector
from core.timewaves import TimeWaves
from memory.graph import ActionGraph

from .llm_gateway import LLMGateway


# Circadian phase targets. circadian period = 86400s; phase ∈ [0, 2π].
# Phase 0 = midnight, π = noon. Morning ≈ 7am (phase ≈ 1.83), evening ≈ 22pm (phase ≈ 5.76).
MORNING_PHASE = math.pi * 2 * 7 / 24
EVENING_PHASE = math.pi * 2 * 22 / 24
TRIGGER_PHASE_WINDOW = 0.25  # ~57 minutes of circadian phase tolerance


def phase_in_window(
    current_phase: float, target_phase: float,
    window: float = TRIGGER_PHASE_WINDOW,
) -> bool:
    """Wraparound-aware: distance к target along unit circle ≤ window."""
    diff = (current_phase - target_phase + math.pi) % (2 * math.pi) - math.pi
    return abs(diff) <= window


def should_generate_briefing(
    timewaves: TimeWaves,
    kind: str,
    last_briefing_ts: float,
    current_ts: float,
    cooldown_seconds: float = 18 * 3600,
) -> bool:
    """True если phase в morning/evening window + cooldown elapsed.

    Cooldown 18h prevents double-fire same window. Different kinds (morning
    vs evening) tracked separately at caller level.
    """
    if current_ts - last_briefing_ts < cooldown_seconds:
        return False
    phases = timewaves.phases()
    if len(phases) == 0:
        return False
    circ_phase = float(phases[0])  # phases[0] = circadian channel
    target = MORNING_PHASE if kind == "morning" else EVENING_PHASE
    return phase_in_window(circ_phase, target)


def collect_briefing_context(
    graph: ActionGraph,
    recent_window_seconds: float = 86400,
) -> dict[str, Any]:
    """Aggregate recent activity для briefing prompt.

    Includes: closed tasks/goals, autonomous thoughts (scout/pump/consolidated),
    chat round count. Filters by `created_at` или `last_accessed` ISO time
    (whichever fresher).
    """
    now = _dt.datetime.now(_dt.timezone.utc)
    cutoff_iso = (now - _dt.timedelta(seconds=recent_window_seconds)).isoformat()

    recent_chat: list[str] = []
    completed_tasks: list[str] = []
    completed_goals: list[str] = []
    autonomous_thoughts: list[str] = []

    for n in graph.nodes:
        if n.scope != "graph":
            continue
        # Consider node «recent» если created or accessed past cutoff
        ts_ref = max(n.created_at, n.last_accessed)
        if ts_ref < cutoff_iso:
            continue
        if n.type == "user_message":
            recent_chat.append(n.text[:120])
        elif n.type == "baddle_response":
            recent_chat.append(f"[baddle] {n.text[:120]}")
        elif n.type == "task" and n.extras.get("status") == "done":
            completed_tasks.append(n.text)
        elif n.type == "goal" and n.extras.get("status") == "done":
            completed_goals.append(n.text)
        elif n.type in ("scout_seed", "pump_thought", "consolidated"):
            autonomous_thoughts.append(n.text[:100])

    return {
        "chat_count": len(recent_chat),
        "completed_tasks": completed_tasks[:8],
        "completed_goals": completed_goals[:5],
        "autonomous_thoughts": autonomous_thoughts[:5],
        "recent_chat_sample": recent_chat[-3:],
    }


def _build_prompt(ctx: dict[str, Any], kind: str) -> str:
    parts: list[str] = []
    if kind == "morning":
        parts.append(
            "Сформулируй краткий утренний briefing (3-5 предложений) — "
            "напомни про основные открытые цели/задачи и обозначь "
            "текущее состояние substrate."
        )
    else:
        parts.append(
            "Сформулируй вечерний retrospective (3-5 предложений) — "
            "что было сделано, какие закрытия, общая динамика дня."
        )
    parts.append("")
    if ctx["completed_tasks"]:
        parts.append(
            "Закрыто задач: " + " · ".join(ctx["completed_tasks"])
        )
    if ctx["completed_goals"]:
        parts.append(
            "Закрыто целей: " + " · ".join(ctx["completed_goals"])
        )
    if ctx["autonomous_thoughts"]:
        parts.append(
            "Автономные мысли (scout/pump): "
            + " · ".join(ctx["autonomous_thoughts"])
        )
    if ctx["chat_count"]:
        parts.append(f"Сообщений в чате за период: {ctx['chat_count']}")
    parts.append("")
    parts.append(
        "Ответ — 3-5 коротких связных предложений, естественным тоном, "
        "без bullet-list. Не повторяй счётчики — пересказывай суть."
    )
    return "\n".join(parts)


def generate_briefing(
    graph: ActionGraph,
    llm_gateway: LLMGateway,
    substrate: Substrate,
    state: StateVector,
    kind: str = "morning",
    recent_window_seconds: float = 86400,
) -> Optional[int]:
    """LLM-generate briefing → add к graph as type='briefing' node.

    Returns new node_id или None if LLM call fails / empty response.
    """
    ctx = collect_briefing_context(graph, recent_window_seconds)
    prompt = _build_prompt(ctx, kind)

    try:
        response = llm_gateway.chat(
            user_message=prompt,
            substrate=substrate, state=state,
            graph=None, text_encoder=None,
        )
    except Exception:
        return None

    response = (response or "").strip()
    if not response:
        return None

    return graph.add_node(
        text=response,
        node_type="briefing",
        topic="briefing",
        confidence=0.7,
        extras={
            "kind": kind,
            "window_seconds": recent_window_seconds,
            "context_summary": {
                "completed_tasks": len(ctx["completed_tasks"]),
                "completed_goals": len(ctx["completed_goals"]),
                "autonomous_thoughts": len(ctx["autonomous_thoughts"]),
                "chat_count": ctx["chat_count"],
            },
        },
    )


def list_briefings(
    graph: ActionGraph,
    limit: int = 10,
    kind: Optional[str] = None,
) -> list:
    """Recent briefing nodes, sorted by creation desc."""
    out = []
    for n in graph.nodes:
        if n.type != "briefing" or n.scope != "graph":
            continue
        if kind is not None and n.extras.get("kind") != kind:
            continue
        out.append(n)
    out.sort(key=lambda n: n.created_at, reverse=True)
    return out[:limit]
