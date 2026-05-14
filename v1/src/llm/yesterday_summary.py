"""LLM-summary за вчера для morning briefing «расскажи что было».

Compact prompt — feeding stats dict из `process.yesterday_stats.collect_yesterday_stats`.
Returns 1-2 sentence personal summary in user's language.

Called only on demand через `POST /briefings/yesterday-summary` — не на
каждый morning briefing (избежать LLM call на default page load).
"""
from __future__ import annotations

import logging
import re
from typing import Optional

from .prompts import NO_THINK

log = logging.getLogger(__name__)


def _format_stats_block(stats: dict, lang: str) -> str:
    """Compact human-readable block для LLM. Без JSON — natural language
    инструкции LLM лучше парсятся."""
    act = stats.get("activity") or {}
    tasks = stats.get("tasks") or {}
    goals = stats.get("goals") or {}
    lines = []

    total_h = act.get("total_h") or 0
    switches = act.get("switches") or 0
    by_cat = act.get("by_category_h") or {}
    top_names = act.get("top_names") or []
    if total_h or switches:
        if lang == "ru":
            lines.append(f"Activity: {total_h}ч tracked, {switches} переключений.")
        else:
            lines.append(f"Activity: {total_h}h tracked, {switches} switches.")
    if by_cat:
        cats_str = ", ".join(
            f"{c} {h}ч" if lang == "ru" else f"{c} {h}h"
            for c, h in sorted(by_cat.items(), key=lambda kv: -kv[1])
            if h > 0.05
        )
        if cats_str:
            label = "По категориям" if lang == "ru" else "Categories"
            lines.append(f"{label}: {cats_str}.")
    if top_names:
        names_str = "; ".join(f"«{n}» {m}мин" if lang == "ru" else f"«{n}» {m}min"
                                for n, m in top_names[:3])
        label = "Дольше всего" if lang == "ru" else "Top items"
        lines.append(f"{label}: {names_str}.")

    done = tasks.get("done") or []
    abandoned = tasks.get("abandoned") or []
    if done:
        names = "; ".join(f"«{(t.get('text') or '')[:60]}»" for t in done[:5])
        label = "Закрыл задач" if lang == "ru" else "Tasks done"
        lines.append(f"{label}: {len(done)} — {names}.")
    if abandoned:
        names = "; ".join(f"«{(t.get('text') or '')[:60]}»" for t in abandoned[:3])
        label = "Отменил" if lang == "ru" else "Abandoned"
        lines.append(f"{label}: {len(abandoned)} — {names}.")

    details = goals.get("details") or []
    covered = [d for d in details if d.get("role") == "covered"]
    violated = [d for d in details if d.get("role") == "violated"]
    if covered:
        ts = "; ".join(f"«{d.get('goal_text','')[:50]}» ×{d.get('count',1)}"
                        for d in covered[:5])
        label = "Цели продвинул" if lang == "ru" else "Goals advanced"
        lines.append(f"{label}: {ts}.")
    if violated:
        ts = "; ".join(f"«{d.get('goal_text','')[:50]}» ×{d.get('count',1)}"
                        for d in violated[:5])
        label = "Нарушил constraint" if lang == "ru" else "Violated constraints"
        lines.append(f"{label}: {ts}.")

    return "\n".join(lines) if lines else (
        "Нет данных." if lang == "ru" else "No data."
    )


_PROMPT_RU = (
    NO_THINK +
    "Сделай личный пересказ вчерашнего дня в 1-2 предложениях. Без списков, "
    "без bullets — связный текст как другу. Подчеркни главное (что важного "
    "сделано, что упущено, есть ли тренд). Без приветствий и без «как ты "
    "видишь».\n"
    "\nДанные:\n{stats}\n"
    "\nОтвет — только сам текст, без префиксов:"
)

_PROMPT_EN = (
    NO_THINK +
    "Write a 1-2 sentence personal summary of yesterday. No lists or bullets "
    "— connected prose as if to a friend. Emphasize what was important "
    "(what got done, what slipped, any trend). No greetings or meta talk.\n"
    "\nData:\n{stats}\n"
    "\nReply with just the summary text, no prefix:"
)


def _strip_thinking(raw: str) -> str:
    return re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL).strip()


def generate_yesterday_summary(stats: dict,
                                 lang: str = "ru") -> Optional[str]:
    """Generate 1-2 sentence summary. Returns None если LLM unavailable
    или stats empty."""
    if not stats:
        return None
    block = _format_stats_block(stats, lang)
    if not block or block in ("Нет данных.", "No data."):
        return None
    template = _PROMPT_RU if lang == "ru" else _PROMPT_EN
    prompt = template.format(stats=block)
    try:
        from .api_backend import api_chat_completion, get_neural_defaults
        defaults = get_neural_defaults()
        text_out, *_ = api_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
            temperature=0.5,
            top_k=int(defaults.get("top_k", 40)),
        )
    except Exception as e:
        log.debug(f"generate_yesterday_summary: LLM failed: {e}")
        return None
    text = _strip_thinking(text_out)
    if not text:
        return None
    return text[:400]
