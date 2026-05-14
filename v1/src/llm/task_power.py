"""LLM classification для Power inputs (V/U) + goal coverage по тексту task.

Используется `/tasks/suggest-power` endpoint при add_task — auto-fill V/U если
user не задал + suggested covers/violates от текущих open goals (recurring
covers + constraint violates). Explicit user input всегда wins.

interest auto-fill — НЕ через LLM, а через `rgk.category_interest_estimate(cat)`
(per-category complete/abandon ratio). См. [docs/power.md § Connection с
personal substrate].

contours auto-fill — `_default_contours_for_category(category, rgk=...)`
posterior + median-person prior fallback (Slice 5f).

Goal coverage — это **suggestion для declared intent** (`task.parent_goal_ids`).
Goal progress всё равно идёт через activity_log layer — см.
[docs/three-levels.md].
"""
from __future__ import annotations

import json
import logging
import re
from typing import Optional

from .prompts import NO_THINK
from ..utils import clamp01

log = logging.getLogger(__name__)


_PROMPT_RU_BASE = (
    NO_THINK +
    "Оцени задачу по двум скалярам ∈ [0.0, 1.0]:\n"
    "- V (volume / объём): 0.0=одно действие 1мин, 0.5=обычная задача "
    "30-60мин, 1.0=marathon много шагов / много контента.\n"
    "- U (uncertainty / неизвестные): 0.0=рутина известная, 0.5=частично "
    "новая, 1.0=много неизвестных требующих исследования.\n"
)

_PROMPT_EN_BASE = (
    NO_THINK +
    "Estimate task by two scalars ∈ [0.0, 1.0]:\n"
    "- V (volume): 0.0=single 1min action, 0.5=normal 30-60min, "
    "1.0=marathon many steps / much content.\n"
    "- U (uncertainty): 0.0=known routine, 0.5=partially new, "
    "1.0=many unknowns requiring research.\n"
)

_PROMPT_RU_NOGOALS = (
    _PROMPT_RU_BASE +
    "Ответь СТРОГО JSON-объектом, без префиксов:\n"
    '{{"V": float, "U": float, "reason": "одна короткая фраза"}}\n'
    "Категория: {category}\n"
    "Задача: {text}"
)

_PROMPT_EN_NOGOALS = (
    _PROMPT_EN_BASE +
    "Reply STRICTLY with JSON, no prefix:\n"
    '{{"V": float, "U": float, "reason": "one short phrase"}}\n'
    "Category: {category}\n"
    "Task: {text}"
)

_PROMPT_RU_GOALS = (
    _PROMPT_RU_BASE +
    "Также определи связь с целями юзера:\n"
    "- covers: id целей которые ЗАДАЧА ПРОДВИГАЕТ (recurring instances, "
    "oneshot-цели соответствующего типа).\n"
    "- violates: id целей-ограничений (constraints) которые ЗАДАЧА НАРУШАЕТ.\n"
    "\nОткрытые цели юзера:\n{goals_block}\n"
    "Ответь СТРОГО JSON-объектом, без префиксов:\n"
    '{{"V": float, "U": float, "reason": "одна короткая фраза", '
    '"covers": [список id], "violates": [список id]}}\n'
    "Категория: {category}\n"
    "Задача: {text}"
)

_PROMPT_EN_GOALS = (
    _PROMPT_EN_BASE +
    "Also detect goal coverage:\n"
    "- covers: ids of goals that the TASK PROGRESSES (recurring instances, "
    "matching oneshot goals).\n"
    "- violates: ids of CONSTRAINT goals that the TASK BREAKS.\n"
    "\nUser's open goals:\n{goals_block}\n"
    "Reply STRICTLY with JSON, no prefix:\n"
    '{{"V": float, "U": float, "reason": "one short phrase", '
    '"covers": [list of ids], "violates": [list of ids]}}\n'
    "Category: {category}\n"
    "Task: {text}"
)


def _detect_lang(text: str) -> str:
    """Cyrillic share > 0.3 → ru, иначе en. Простая heuristic, достаточная
    для locale switch промпта (модели сами справляются с обоими)."""
    if not text:
        return "en"
    cyrillic = sum(1 for c in text if "а" <= c.lower() <= "я" or c == "ё")
    return "ru" if (cyrillic / max(1, len(text))) > 0.3 else "en"


def _extract_json(raw: str) -> Optional[dict]:
    """LLM может отвечать обёрнуто в ```json fences, prefix text, etc.
    Извлекаем первый balanced {...} блок и парсим."""
    if not raw:
        return None
    # Strip thinking tags если LLM их вернул вопреки /no_think
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    # Ищем первый { ... } balanced block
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


def _format_goals_block(goals: list, lang: str) -> str:
    """Compact list для prompt: один goal per line, grouped by kind."""
    by_kind = {"recurring": [], "oneshot": [], "constraint": []}
    for g in goals:
        kind = g.get("kind") or "oneshot"
        if kind in by_kind:
            by_kind[kind].append(g)
    lines = []
    headers = {
        "ru": {"recurring": "[recurring — повторяющиеся]",
                "oneshot":   "[oneshot — разовые]",
                "constraint":"[constraint — ограничения]"},
        "en": {"recurring": "[recurring]",
                "oneshot":   "[oneshot]",
                "constraint":"[constraint]"},
    }
    h = headers.get(lang, headers["en"])
    for kind in ("recurring", "oneshot", "constraint"):
        items = by_kind[kind]
        if not items:
            continue
        lines.append(h[kind])
        for g in items[:15]:  # cap для prompt size
            text = (g.get("text") or "").strip()[:80]
            lines.append(f"- id={g.get('id')}: «{text}»")
    return "\n".join(lines)


def classify_power_inputs(text: str,
                            category: Optional[str] = None,
                            goals: Optional[list] = None) -> Optional[dict]:
    """LLM classification для V/U + optional goal covers/violates.

    Args:
        text: задача.
        category: optional task category.
        goals: optional list of open goals `[{id, text, kind}]`. Если задан —
               LLM также возвращает `covers` (recurring/oneshot) + `violates`
               (constraints) от этого списка.

    Returns:
        {"V": float [0,1], "U": float [0,1], "reason": str,
         "covers": [ids], "violates": [ids]}
        либо None если LLM unavailable / parse error. covers/violates
        присутствуют только если `goals` non-empty.

    Не raise'ит — caller fall back'ает на substrate primitives + median-person
    prior defaults (V=0.5, U=0.3) в `_project_task_cost`.
    """
    if not text or not text.strip():
        return None
    lang = _detect_lang(text)
    has_goals = bool(goals)
    if has_goals:
        template = _PROMPT_RU_GOALS if lang == "ru" else _PROMPT_EN_GOALS
        prompt = template.format(
            text=text.strip()[:300],
            category=category or "general",
            goals_block=_format_goals_block(goals, lang),
        )
        max_tokens = 200  # JSON чуть больше с covers/violates
    else:
        template = _PROMPT_RU_NOGOALS if lang == "ru" else _PROMPT_EN_NOGOALS
        prompt = template.format(
            text=text.strip()[:300],
            category=category or "general",
        )
        max_tokens = 120
    try:
        from .api_backend import api_chat_completion, get_neural_defaults
        defaults = get_neural_defaults()
        text_out, *_ = api_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.3,
            top_k=int(defaults.get("top_k", 40)),
        )
    except Exception as e:
        log.debug(f"classify_power_inputs: LLM call failed: {e}")
        return None
    parsed = _extract_json(text_out)
    if not isinstance(parsed, dict):
        return None
    try:
        v = float(parsed.get("V"))
        u = float(parsed.get("U"))
    except (TypeError, ValueError):
        return None
    v = clamp01(v)
    u = clamp01(u)
    reason = str(parsed.get("reason") or "").strip()[:200]
    out = {"V": v, "U": u, "reason": reason}
    if has_goals:
        valid_ids = {g.get("id") for g in goals if g.get("id")}
        covers = parsed.get("covers") or []
        violates = parsed.get("violates") or []
        if not isinstance(covers, list):
            covers = []
        if not isinstance(violates, list):
            violates = []
        # Drop hallucinated ids — keep только те что в реальном open list
        out["covers"] = [str(x) for x in covers if x in valid_ids]
        out["violates"] = [str(x) for x in violates if x in valid_ids]
    return out
