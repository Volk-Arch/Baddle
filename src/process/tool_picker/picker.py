"""Tool picker — single LLM call с tool catalog в system prompt.

Approach: prompt-based selection (LLM возвращает JSON `{"tool": "name"}`).
Works на любом chat model — не требует native function-calling API support.
Native function-calling — Phase 6 optional upgrade когда LLM stack поддержит.

См. [planning/tool-picker-design.md](../../../planning/tool-picker-design.md).

Pipeline:
  1. Build TOOL_LIST из TOOLS registry (auto, single source).
  2. Single `_graph_generate` call с low temp (0.0) + max_tokens=50.
  3. Tolerant parser — JSON first, regex fallback, validate против registry.
  4. Return ToolChoice. Invalid → `clarify` (safe degrade).

Args extraction (topic, options, schedule etc) делается **handler-side**
существующими parsers — picker возвращает только tool name.
"""
from __future__ import annotations
import json
import logging
import re
from typing import Optional

import time

from ...llm.prompts import NO_THINK
from .audit import record_decision
from .schemas import ToolChoice, TOOLS

log = logging.getLogger(__name__)

_VALID_NAMES = frozenset(t.name for t in TOOLS)

# Phase 6: native function-calling support flag.
# True — try OpenAI tools API первым, fallback prompt-based если LLM не
# поддержал (или ответил пустыми tool_calls). False — только prompt-based.
# Auto-disable если first native attempt fails — чтобы не делать лишний
# round-trip каждый раз.
_NATIVE_TOOLS_ENABLED = True
_native_disabled_reason: Optional[str] = None


def _build_native_tools_schema() -> list[dict]:
    """OpenAI function-calling tools format из TOOLS registry.

    Каждый tool — `{"type": "function", "function": {name, description, parameters}}`.
    Parameters — пустой object schema (args extracted handler-side, не LLM).

    Lazy-built once на module load (TOOLS frozen).
    """
    out = []
    for t in TOOLS:
        out.append({
            "type": "function",
            "function": {
                "name": t.name,
                "description": (t.description + "\n\nExamples: "
                                + "; ".join(t.examples[:3]) if t.examples
                                else t.description),
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            },
        })
    return out


def _build_tool_catalog_prompt() -> str:
    """Сериализация TOOLS registry в LLM-readable format.

    Format per tool:
      - name: description
        Examples: ex1; ex2

    Сгенерирован один раз на module load (TOOLS frozen).
    """
    lines = []
    for t in TOOLS:
        ex = "; ".join(t.examples[:3]) if t.examples else ""
        lines.append(f"- {t.name}: {t.description}"
                     + (f"\n  Examples: {ex}" if ex else ""))
    return "\n".join(lines)


_TOOL_CATALOG = _build_tool_catalog_prompt()


_SYSTEM_PROMPT_RU = NO_THINK + f"""Ты — router сообщений в Baddle. Выбери ОДИН tool из списка ниже, который лучше всего обработает сообщение юзера.

КРИТИЧНО: Ответ — строго JSON, ничего больше. Без размышлений, без префиксов вроде «Хорошо», без объяснений. Только: {{"tool": "name"}}

Если ни один tool не подходит идеально — выбери самый близкий по смыслу. Имя tool точно из списка.

Available tools:
{_TOOL_CATALOG}
"""

_SYSTEM_PROMPT_EN = NO_THINK + f"""You're the message router for Baddle. Pick ONE tool from the list below that best handles the user message.

CRITICAL: Reply with strict JSON, nothing else. No reasoning, no prefixes like "OK", no explanations. Just: {{"tool": "name"}}

If no tool fits perfectly, pick the closest by meaning. Tool name exactly from the list.

Available tools:
{_TOOL_CATALOG}
"""


def parse_tool_choice(raw: str, raw_message: str = "") -> ToolChoice:
    """Tolerant parser: JSON first, regex fallback, validate против registry.

    Invalid → `clarify` tool (safe degrade — юзер увидит «уточни?» вместо
    crash или random tool).
    """
    text = (raw or "").strip()
    tool: Optional[str] = None

    # 1. Try JSON
    try:
        d = json.loads(text)
        if isinstance(d, dict):
            tool = (d.get("tool") or "").strip()
    except (json.JSONDecodeError, ValueError):
        pass

    # 2. Fallback: extract quoted snake_case identifier
    if not tool:
        m = re.search(r'"([a-z][a-z0-9_]*)"', text)
        if not m:
            # Last resort: bare snake_case word
            m = re.search(r'\b([a-z][a-z0-9_]{2,})\b', text)
        if m:
            tool = m.group(1)

    # 3. Validate against registry
    if not tool or tool not in _VALID_NAMES:
        log.debug(f"[tool_picker] parse failed/invalid tool '{tool}' "
                  f"in raw='{text[:80]}'")
        return ToolChoice(tool="clarify", confidence=0.0,
                          matched=f"parse_failed:{text[:40]}",
                          raw_message=raw_message)

    return ToolChoice(tool=tool, confidence=0.85,
                      matched="llm", raw_message=raw_message)


def pick_tool(message: str, ctx: Optional[dict] = None,
               *, lang: str = "ru") -> ToolChoice:
    """Single LLM call → ToolChoice.

    Args:
      message: raw user input.
      ctx:     optional dict (reserved для context-aware prompting в Phase 2 —
               e.g. inject active goal / capacity hint).
      lang:    'ru' | 'en' — выбирает language system prompt.

    Returns:
      ToolChoice. Invalid LLM response → tool='clarify' (safe degrade).
    """
    msg = (message or "").strip()
    if not msg:
        return ToolChoice(tool="clarify", confidence=1.0,
                          matched="empty", raw_message=message or "")

    t0 = time.time()
    sys_prompt = _SYSTEM_PROMPT_RU if lang == "ru" else _SYSTEM_PROMPT_EN

    # ── Phase 6: try native function-calling first (OpenAI tools API) ──
    if _NATIVE_TOOLS_ENABLED and _native_disabled_reason is None:
        native_choice = _try_pick_native(msg, sys_prompt, lang, t0)
        if native_choice is not None:
            return native_choice
        # native failed → fall through к prompt-based.

    # ── Prompt-based fallback (works на любом chat model) ──
    reply = ""
    try:
        from ...memory.graph_logic import _graph_generate
        reply, _meta = _graph_generate(
            [{"role": "system", "content": sys_prompt},
             {"role": "user", "content": msg[:400]}],
            max_tokens=50, temp=0.0, top_k=10,
        )
    except Exception as e:
        log.warning(f"[tool_picker] prompt-based LLM call failed: {e}")
        choice = ToolChoice(tool="clarify", confidence=0.0,
                             matched=f"llm_error:{type(e).__name__}",
                             raw_message=msg)
        record_decision(message=msg, tool=choice.tool, matched=choice.matched,
                         confidence=choice.confidence, lang=lang,
                         latency_ms=int((time.time() - t0) * 1000))
        return choice

    choice = parse_tool_choice(reply or "", raw_message=msg)
    # Audit log: persist для drift detection. Skip forced/empty (audit.py
    # фильтрует). Raw reply пишется только если parse_failed.
    record_decision(
        message=msg, tool=choice.tool, matched=choice.matched,
        confidence=choice.confidence, lang=lang,
        latency_ms=int((time.time() - t0) * 1000),
        raw_reply=(reply if choice.matched.startswith("parse_failed") else None),
    )
    return choice


def _try_pick_native(msg: str, sys_prompt: str, lang: str,
                      t0: float) -> Optional[ToolChoice]:
    """Native function-calling attempt (OpenAI tools API).

    Returns ToolChoice если model вернул valid tool_calls, иначе None
    (caller тогда падает к prompt-based fallback). Permanently disables
    native path при certain errors (HTTP 400 + tools-related message)
    чтобы не платить round-trip каждый message.
    """
    global _native_disabled_reason
    try:
        from ...llm.api_backend import api_chat_completion_with_tools
        result = api_chat_completion_with_tools(
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": msg[:400]},
            ],
            tools=_NATIVE_TOOLS,
            tool_choice="required",
            max_tokens=80,
            temperature=0.0,
        )
    except Exception as e:
        # Disable native if first call fails — likely API doesn't support tools.
        err_str = str(e)
        if any(x in err_str.lower() for x in ("tool", "function", "400", "unsupport")):
            _native_disabled_reason = err_str[:120]
            log.info(f"[tool_picker] native function-calling disabled: {err_str[:80]}")
        else:
            log.debug(f"[tool_picker] native call failed (will fallback): {err_str[:80]}")
        return None

    name = (result.get("tool_name") or "").strip()
    if name and name in _VALID_NAMES:
        choice = ToolChoice(tool=name, confidence=0.9,
                             matched="native", raw_message=msg)
        record_decision(
            message=msg, tool=choice.tool, matched=choice.matched,
            confidence=choice.confidence, lang=lang,
            latency_ms=int((time.time() - t0) * 1000),
        )
        return choice

    # Empty tool_calls — model didn't honor tool_choice="required". Probably
    # doesn't support tools properly. Fall к prompt-based.
    log.debug(f"[tool_picker] native returned empty tool_name "
              f"(raw: {result.get('raw', '')[:80]})")
    return None


# Lazy-built (after module load — needs TOOLS).
_NATIVE_TOOLS = _build_native_tools_schema()
