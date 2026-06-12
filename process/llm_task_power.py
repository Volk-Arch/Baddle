"""LLM classification для Power inputs (V/U) + goal coverage по тексту task.

V2 port of `v1/src/llm/task_power.py`. Used by `/api/tasks/suggest-power`
endpoint at add-task UI flow — auto-fills V/U if user didn't, plus
suggested covers/violates from currently-active goals.

Explicit user input always wins. interest + contours auto-fill goes
through substrate posteriors (Chunk 5 — per-category interest estimate +
contour distribution priors); here = LLM-only V/U + goal coverage.

The classifier is best-effort: if the LLM is unreachable or the response
fails to parse, returns None. Caller falls back на default Power inputs
(V=0.5, U=0.3, interest=0.5, contours per `task_power.DEFAULT_CONTOURS`)
or the user fills them by hand.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

log = logging.getLogger(__name__)


# ── Prompts (RU / EN locale switch) ───────────────────────────────────────

_BASE_RU = (
    "Оцени задачу по двум скалярам ∈ [0.0, 1.0]:\n"
    "- V (volume / объём): 0.0=одно действие 1мин, 0.5=обычная задача "
    "30-60мин, 1.0=marathon много шагов / много контента.\n"
    "- U (uncertainty / неизвестные): 0.0=рутина известная, 0.5=частично "
    "новая, 1.0=много неизвестных требующих исследования.\n"
)

_BASE_EN = (
    "Estimate task by two scalars ∈ [0.0, 1.0]:\n"
    "- V (volume): 0.0=single 1min action, 0.5=normal 30-60min, "
    "1.0=marathon many steps / much content.\n"
    "- U (uncertainty): 0.0=known routine, 0.5=partially new, "
    "1.0=many unknowns requiring research.\n"
)

_NOGOALS_RU = (
    _BASE_RU +
    "Ответь СТРОГО JSON-объектом, без префиксов:\n"
    '{{"V": float, "U": float, "reason": "одна короткая фраза"}}\n'
    "Категория: {category}\n"
    "Задача: {text}"
)

_NOGOALS_EN = (
    _BASE_EN +
    "Reply STRICTLY with JSON, no prefix:\n"
    '{{"V": float, "U": float, "reason": "one short phrase"}}\n'
    "Category: {category}\n"
    "Task: {text}"
)

_GOALS_RU = (
    _BASE_RU +
    "Также определи связь с целями юзера:\n"
    "- covers: id целей которые ЗАДАЧА ПРОДВИГАЕТ.\n"
    "- violates: id целей которые ЗАДАЧА НАРУШАЕТ (если goal — ограничение).\n"
    "\nОткрытые цели юзера:\n{goals_block}\n"
    "Ответь СТРОГО JSON-объектом, без префиксов:\n"
    '{{"V": float, "U": float, "reason": "одна короткая фраза", '
    '"covers": [список id], "violates": [список id]}}\n'
    "Категория: {category}\n"
    "Задача: {text}"
)

_GOALS_EN = (
    _BASE_EN +
    "Also detect goal coverage:\n"
    "- covers: ids of goals that the TASK PROGRESSES.\n"
    "- violates: ids of goals that the TASK BREAKS (if goal is а constraint).\n"
    "\nUser's open goals:\n{goals_block}\n"
    "Reply STRICTLY with JSON, no prefix:\n"
    '{{"V": float, "U": float, "reason": "one short phrase", '
    '"covers": [list of ids], "violates": [list of ids]}}\n'
    "Category: {category}\n"
    "Task: {text}"
)


def _detect_lang(text: str) -> str:
    """Cyrillic share > 0.3 → ru, else en. Simple heuristic — модели OK
    с обоими, locale switch чисто для prompt readability."""
    if not text:
        return "en"
    cyrillic = sum(1 for c in text if "а" <= c.lower() <= "я" or c == "ё")
    return "ru" if (cyrillic / max(1, len(text))) > 0.3 else "en"


def _extract_json(raw: str) -> dict | None:
    """Extract first balanced {...} block from possibly-prefixed LLM output.

    Handles ```json fences, thinking-tag escapes, prose prefix etc. Returns
    None if no parseable JSON object found.
    """
    if not raw:
        return None
    # Strip <think>...</think> blocks if model returned them despite /no_think.
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    depth = 0
    start = -1
    for i, ch in enumerate(raw):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                block = raw[start:i + 1]
                try:
                    return json.loads(block)
                except json.JSONDecodeError:
                    return None
    return None


def _format_goals_block(goals: list[dict], lang: str) -> str:
    """One goal per line, deadline-tagged. Capped at 15 для prompt size."""
    if not goals:
        return ""
    lines: list[str] = []
    header = "[открытые цели]" if lang == "ru" else "[open goals]"
    lines.append(header)
    for g in goals[:15]:
        text = (g.get("text") or "").strip()[:80]
        gid = g.get("id")
        if gid is None:
            continue
        lines.append(f"- id={gid}: «{text}»")
    return "\n".join(lines)


def _clamp01(x: Any) -> float:
    try:
        return max(0.0, min(1.0, float(x)))
    except (TypeError, ValueError):
        return 0.5


def classify_power_inputs(
    runtime: Any,
    text: str,
    category: str | None = None,
    goals: list[dict] | None = None,
) -> dict | None:
    """LLM classification: V/U + optional covers/violates.

    Args:
        runtime: api.runtime.Runtime — uses runtime.llm_gateway.chat с
            suppress_state_prefix=True. None-safe (returns None if missing).
        text: задача (user input).
        category: optional task category — surfaced в prompt for context.
        goals: optional `[{id, text}]` list of open goals. When passed,
            classifier also returns `covers` / `violates` id lists.

    Returns:
        {V: float [0,1], U: float [0,1], reason: str,
         covers?: [int|str ids], violates?: [int|str ids]}
        or None if LLM unreachable / output unparseable. covers/violates
        present only when `goals` non-empty.

    Does NOT raise — caller falls back на default Power inputs (median-
    person prior) или makes the user fill the form.
    """
    if not text or not str(text).strip():
        return None
    if runtime is None or not hasattr(runtime, "llm_gateway"):
        return None

    lang = _detect_lang(text)
    has_goals = bool(goals)
    if has_goals:
        template = _GOALS_RU if lang == "ru" else _GOALS_EN
        prompt = template.format(
            text=str(text).strip()[:300],
            category=category or ("общая" if lang == "ru" else "general"),
            goals_block=_format_goals_block(goals, lang),
        )
        max_tokens = 200
    else:
        template = _NOGOALS_RU if lang == "ru" else _NOGOALS_EN
        prompt = template.format(
            text=str(text).strip()[:300],
            category=category or ("общая" if lang == "ru" else "general"),
        )
        max_tokens = 120

    try:
        raw = runtime.llm_gateway.chat(
            user_message=prompt,
            substrate=runtime.substrate,
            state=runtime.loop.state,
            graph=None,
            text_encoder=None,
            suppress_state_prefix=True,
            max_tokens_override=max_tokens,
        )
    except Exception as e:
        log.debug(f"classify_power_inputs LLM call failed: {e}")
        return None

    parsed = _extract_json(raw or "")
    if not isinstance(parsed, dict) or "V" not in parsed or "U" not in parsed:
        return None

    out: dict[str, Any] = {
        "V": _clamp01(parsed.get("V")),
        "U": _clamp01(parsed.get("U")),
        "reason": str(parsed.get("reason") or "").strip()[:200],
    }
    if has_goals:
        valid_ids = {g.get("id") for g in goals if g.get("id") is not None}
        covers = parsed.get("covers") or []
        violates = parsed.get("violates") or []
        if not isinstance(covers, list):
            covers = []
        if not isinstance(violates, list):
            violates = []
        # Drop hallucinated ids — keep only those from real open-goal list.
        # Tolerant int/str matching (LLM может вернуть либо).
        valid_str = {str(x) for x in valid_ids}

        def _filter(xs: list) -> list:
            return [x for x in xs if str(x) in valid_str]

        out["covers"] = _filter(covers)
        out["violates"] = _filter(violates)
    return out


_GMATCH_RU = (
    "Пользователь сообщил о своём действии. Относится ли оно по СМЫСЛУ к ОДНОЙ "
    "из его целей (не по словам)?\n"
    "- привычка: действие = её ВЫПОЛНЕНИЕ → action=\"instance\" "
    "(напр. «пообедал» → «Питание 3×»).\n"
    "- ограничение: действие = его НАРУШЕНИЕ → action=\"violation\" "
    "(напр. «съел фастфуд» → «Не есть нездоровое»).\n"
    "Цели:\n{goals_block}\n"
    "Действие: «{text}»\n"
    "Ответь СТРОГО JSON, без префиксов. Если не относится — goal_id null:\n"
    '{{"goal_id": <id или null>, "action": "instance"|"violation"|null, "reason": "фраза"}}'
)
_GMATCH_EN = (
    "The user reported an action. Does it belong by MEANING to ONE of their "
    "goals (not keywords)?\n"
    "- habit: action = DOING it → action=\"instance\" (e.g. «had lunch» → «Eat 3×»).\n"
    "- constraint: action = BREAKING it → action=\"violation\" "
    "(e.g. «ate fast food» → «No junk food»).\n"
    "Goals:\n{goals_block}\n"
    "Action: «{text}»\n"
    "Reply STRICTLY with JSON, no prefix. If unrelated — goal_id null:\n"
    '{{"goal_id": <id or null>, "action": "instance"|"violation"|null, "reason": "phrase"}}'
)


def classify_activity_goal_match(
    runtime: Any,
    text: str,
    goals: list[dict],
) -> dict | None:
    """LLM: does an activity announcement match a recurring habit or a
    constraint — by meaning, not keywords?

    `goals`: `[{id, text, kind, polarity?, schedule?}]` — the user's ACTIVE
    recurring + constraint goals. Returns `{goal_id, action, reason}` where
    action ∈ {"instance" (habit done), "violation" (constraint broken)}, else
    None. Best-effort — no LLM / unparseable / hallucinated id / wrong action →
    None. Only ever a PROPOSAL; the user confirms before it's recorded."""
    if not text or not str(text).strip() or not goals:
        return None
    if runtime is None or not hasattr(runtime, "llm_gateway"):
        return None
    lang = _detect_lang(text)
    lines = []
    for g in goals[:15]:
        gid = g.get("id")
        if gid is None:
            continue
        if g.get("kind") == "constraint":
            tag = "[ограничение]" if lang == "ru" else "[constraint]"
        else:
            tag = "[привычка]" if lang == "ru" else "[habit]"
        sch = f" {g.get('schedule')}" if g.get("schedule") else ""
        lines.append(f"- id={gid} {tag}: «{(g.get('text') or '')[:70]}»{sch}")
    if not lines:
        return None
    template = _GMATCH_RU if lang == "ru" else _GMATCH_EN
    prompt = template.format(text=str(text).strip()[:200], goals_block="\n".join(lines))
    try:
        raw = runtime.llm_gateway.chat(
            user_message=prompt,
            substrate=runtime.substrate, state=runtime.loop.state,
            graph=None, text_encoder=None,
            suppress_state_prefix=True, max_tokens_override=90,
        )
    except Exception as e:
        log.debug(f"classify_activity_goal_match LLM call failed: {e}")
        return None
    parsed = _extract_json(raw or "")
    if not isinstance(parsed, dict):
        return None
    gid = parsed.get("goal_id")
    action = parsed.get("action")
    if gid is None or action not in ("instance", "violation"):
        return None
    by_id = {str(g.get("id")): g for g in goals if g.get("id") is not None}
    g = by_id.get(str(gid))
    if g is None:
        return None   # hallucinated id
    # Action must agree with the goal's kind (instance↔habit, violation↔constraint).
    kind = g.get("kind")
    if action == "instance" and kind != "recurring":
        return None
    if action == "violation" and kind != "constraint":
        return None
    return {"goal_id": gid, "action": action,
            "reason": str(parsed.get("reason") or "").strip()[:160]}
