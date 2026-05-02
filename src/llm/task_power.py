"""LLM classification для Power inputs (V/U) по тексту task.

Используется `/tasks/suggest-power` endpoint при add_task — auto-fill V/U если
user не задал. Explicit user input всегда wins (caller вызывает только когда
fields пустые / по запросу через UI button).

interest auto-fill — НЕ через LLM, а через `rgk.category_interest_estimate(cat)`
(per-category complete/abandon ratio). См. [docs/power.md § Connection с
personal substrate].

contours auto-fill — `_default_contours_for_category(category, rgk=...)`
posterior + median-person prior fallback (Slice 5f).
"""
from __future__ import annotations

import json
import logging
import re
from typing import Optional

log = logging.getLogger(__name__)


_PROMPT_RU = (
    "/no_think\n"
    "Оцени задачу по двум скалярам ∈ [0.0, 1.0]:\n"
    "- V (volume / объём): 0.0=одно действие 1мин, 0.5=обычная задача "
    "30-60мин, 1.0=marathon много шагов / много контента.\n"
    "- U (uncertainty / неизвестные): 0.0=рутина известная, 0.5=частично "
    "новая, 1.0=много неизвестных требующих исследования.\n"
    "Ответь СТРОГО JSON-объектом, без префиксов:\n"
    '{{"V": float, "U": float, "reason": "одна короткая фраза"}}\n'
    "Категория: {category}\n"
    "Задача: {text}"
)

_PROMPT_EN = (
    "/no_think\n"
    "Estimate task by two scalars ∈ [0.0, 1.0]:\n"
    "- V (volume): 0.0=single 1min action, 0.5=normal 30-60min, "
    "1.0=marathon many steps / much content.\n"
    "- U (uncertainty): 0.0=known routine, 0.5=partially new, "
    "1.0=many unknowns requiring research.\n"
    "Reply STRICTLY with JSON, no prefix:\n"
    '{{"V": float, "U": float, "reason": "one short phrase"}}\n'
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


def classify_power_inputs(text: str,
                            category: Optional[str] = None) -> Optional[dict]:
    """LLM classification для V/U по тексту + category.

    Returns:
        {"V": float [0,1], "U": float [0,1], "reason": str} либо None если
        LLM unavailable / parse error.

    Не raise'ит — caller fall back'ает на `category_interest_estimate` +
    median-person prior defaults (V=0.5, U=0.3) в `_project_task_cost`.
    """
    if not text or not text.strip():
        return None
    lang = _detect_lang(text)
    template = _PROMPT_RU if lang == "ru" else _PROMPT_EN
    prompt = template.format(
        text=text.strip()[:300],
        category=category or "general",
    )
    try:
        from .api_backend import api_chat_completion, get_neural_defaults
        defaults = get_neural_defaults()
        # Short max_tokens — JSON всегда короткий.
        text_out, *_ = api_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=120,
            temperature=0.3,    # determinism > creativity для classification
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
    v = max(0.0, min(1.0, v))
    u = max(0.0, min(1.0, u))
    reason = str(parsed.get("reason") or "").strip()[:200]
    return {"V": v, "U": u, "reason": reason}
