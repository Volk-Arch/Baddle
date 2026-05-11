"""Tool dispatcher — map ToolChoice → existing handler call.

Phase 1 (W19): handler keys из schemas resolve через `_HANDLERS` table —
lazy imports чтобы избежать circular dependencies (chat/commands.py зовёт
substrate, substrate потенциально зовёт обратно).

Dispatcher НЕ wraps существующие handlers — просто routes к ним. Каждый
handler возвращает response_dict ({text, cards, mode, mode_name, ...})
который /assist отдаёт frontend'у. Если handler не реализован (placeholder)
— возвращает clarify.

Phase 2 (когда wire в /assist): тот же dispatcher вызывается из endpoint
вместо ad-hoc fastpath chain.
"""
from __future__ import annotations
import logging
from typing import Optional

from .schemas import ToolChoice, get_tool

log = logging.getLogger(__name__)


# ── Handler resolution ──────────────────────────────────────────────────

def _handler_card_status(message: str, ctx: dict) -> dict:
    from ...chat.commands import _card_status
    return _card_status(lang=ctx.get("lang", "ru"))


def _handler_card_plan_today(message: str, ctx: dict) -> dict:
    from ...chat.commands import _card_plan_today
    return _card_plan_today(lang=ctx.get("lang", "ru"))


def _handler_card_food_history(message: str, ctx: dict) -> dict:
    from ...chat.commands import _card_food_history
    return _card_food_history(message, lang=ctx.get("lang", "ru"))


def _handler_open_checkin_modal(message: str, ctx: dict) -> dict:
    from ...chat.commands import _card_checkin_prompt
    return _card_checkin_prompt(lang=ctx.get("lang", "ru"))


def _handler_card_help(message: str, ctx: dict) -> dict:
    from ...chat.commands import _card_help
    return _card_help(lang=ctx.get("lang", "ru"))


def _handler_card_start(message: str, ctx: dict) -> dict:
    """Slash-command «запусти X»: extract name из match group."""
    import re
    from ...chat.commands import _card_start
    # picker matched одну из start-style regex; последний группа = name.
    m = re.match(r"^\s*(?:запусти|начни|старт|таймер|start)\s+(.+)$",
                 message.strip(), flags=re.IGNORECASE)
    name = m.group(1) if m else message.strip()
    return _card_start(name, lang=ctx.get("lang", "ru"))


def _handler_card_stop(message: str, ctx: dict) -> dict:
    from ...chat.commands import _card_stop
    return _card_stop(lang=ctx.get("lang", "ru"))


def _handler_card_switch(message: str, ctx: dict) -> dict:
    """Stop current + start new в одной команде."""
    import re
    from ...chat.commands import _card_stop, _card_start
    _card_stop(lang=ctx.get("lang", "ru"))
    m = re.match(r"^\s*(?:следующ\w+|переключи\s+на|next)\s+(.+)$",
                 message.strip(), flags=re.IGNORECASE)
    name = m.group(1) if m else message.strip()
    return _card_start(name, lang=ctx.get("lang", "ru"))


def _handler_fastpath_activity(message: str, ctx: dict) -> dict:
    """NL «начал X» → start_activity + activity_started card."""
    from ...process.intent_router import extract_activity_name
    from ...storage.activity_log import (start_activity, try_match_recurring_instance,
                                          detect_category)
    lang = ctx.get("lang", "ru")
    act_name = extract_activity_name(message, lang=lang)
    if not act_name:
        return _handler_card_clarify(message, ctx)
    category = detect_category(act_name)
    aid = start_activity(name=act_name, category=category)
    matched_rec = None
    try:
        matched_rec = try_match_recurring_instance(
            activity_name=act_name, activity_category=category, lang=lang)
    except Exception:
        pass
    return {
        "text": "",   # card self-describing (см. todo-22 cards Phase 2)
        "mode": "activity_started", "mode_name": "Запустил",
        "cards": [{
            "type": "activity_started",
            "activity_id": aid, "activity_name": act_name,
            "category": category, "matched_recurring": matched_rec,
        }],
        "steps": [], "graph_updated": False,
    }


def _handler_fastpath_instance(message: str, ctx: dict) -> dict:
    """«сделал X» → record instance если matched recurring goal."""
    # Без target_goal_id (нужен intent_router LLM signal) — fall к clarify.
    # Phase 2 wire'аем сюда intent_router output если хотим free-form match.
    return _handler_card_clarify(message, ctx)


def _handler_fastpath_chat(message: str, ctx: dict) -> dict:
    """Free-form chat — quick LLM ответ без графа.

    Group A1 (wave-mediated interaction): wave state prefix injected в
    system prompt prefix — LLM получает substrate context (named_state,
    time-of-day, coherence, recent recall, last consolidation) и tone'ит
    response accordingly. Closes companion paradigm на passthrough path.
    """
    from ...memory.graph_logic import _graph_generate
    lang = ctx.get("lang", "ru")
    sys_p = ("Ты дружелюбный ассистент. Отвечай кратко и по делу, 1-2 предложения."
             if lang == "ru" else
             "You're a friendly assistant. Reply briefly, 1-2 sentences.")

    # A1 — inject wave state prefix если bridge active. Graceful — empty
    # string когда wave не initialized или нет substrate state.
    # A2 — proxim прecisions blended в prefix line (top-N regions weighted).
    state_injected = False
    target_len = None
    try:
        from ...wave_engine.state_prefix import (
            wave_state_prefix, target_response_length, truncate_at_sentence_boundary,
        )
        prefix = wave_state_prefix(lang=lang)
        if prefix:
            sys_p = prefix + "\n" + sys_p
            state_injected = True
        # A3-simple — derive response length budget от substrate state
        target_len = target_response_length()
    except Exception as e:
        log.debug(f"[tool_picker] wave state prefix unavailable: {e}")

    try:
        reply, _ = _graph_generate(
            [{"role": "system", "content": sys_p},
             {"role": "user", "content": message[:400]}],
            max_tokens=200, temp=0.7, top_k=40,
        )
    except Exception as e:
        log.warning(f"[tool_picker] chat failed: {e}")
        reply = "..."

    text = (reply or "").strip() or "..."

    # A3-simple — graceful truncate если LLM exceeded substrate's budget
    response_truncated = False
    if target_len and len(text) > target_len:
        try:
            text = truncate_at_sentence_boundary(text, target_len)
            response_truncated = True
        except Exception as e:
            log.debug(f"[tool_picker] truncation failed: {e}")

    return {
        "text": text,
        "mode": "chat", "mode_name": "Разговор",
        "cards": [],
        "steps": [], "graph_updated": False,
        "wave_state_injected":   state_injected,
        "wave_response_target":  target_len,
        "wave_response_truncated": response_truncated,
    }


def _handler_fastpath_draft_goal(message: str, ctx: dict) -> dict:
    return _make_draft(message, ctx, kind="task", subtype="new_goal")


def _handler_fastpath_draft_recurring(message: str, ctx: dict) -> dict:
    return _make_draft(message, ctx, kind="task", subtype="new_recurring")


def _handler_fastpath_draft_constraint(message: str, ctx: dict) -> dict:
    return _make_draft(message, ctx, kind="task", subtype="new_constraint")


def _make_draft(message: str, ctx: dict, *, kind: str, subtype: str) -> dict:
    from ...process.intent_router import make_draft_card
    lang = ctx.get("lang", "ru")
    card = make_draft_card(kind, subtype, message, lang=lang)
    return {
        "text": "",  # card self-describing
        "mode": subtype, "mode_name": "Подтверди",
        "cards": [card],
        "steps": [], "graph_updated": False,
        "awaiting_input": True,
    }


def _handler_card_clarify(message: str, ctx: dict) -> dict:
    """Too-short or ambiguous → clarify card."""
    lang = ctx.get("lang", "ru")
    text = ("Не уверен что именно сделать. Уточни?" if lang == "ru"
            else "Not sure what to do. Could you clarify?")
    return {
        "text": "",
        "mode": "clarify", "mode_name": "Уточняю",
        "cards": [{"type": "clarify", "question": text}],
        "steps": [], "graph_updated": False,
    }


# ── Thinking mode handlers (lazy stub — wire into execute_mode когда полно) ──

def _make_thinking_handler(mode_id: str):
    def _handler(message: str, ctx: dict) -> dict:
        from ...process.assistant_exec import execute_mode
        lang = ctx.get("lang", "ru")
        try:
            result = execute_mode(mode_id, message, lang=lang,
                                   profile_hint=ctx.get("profile_hint", ""))
            return result
        except Exception as e:
            log.warning(f"[tool_picker] execute_mode({mode_id}) failed: {e}")
            return _handler_card_clarify(message, ctx)
    return _handler


# ── Handler registry ────────────────────────────────────────────────────

_HANDLERS = {
    "card_status":              _handler_card_status,
    "card_plan_today":          _handler_card_plan_today,
    "card_food_history":        _handler_card_food_history,
    "open_checkin_modal":       _handler_open_checkin_modal,
    "card_help":                _handler_card_help,
    "card_start":               _handler_card_start,
    "card_stop":                _handler_card_stop,
    "card_switch":              _handler_card_switch,
    "fastpath_activity":        _handler_fastpath_activity,
    "fastpath_instance":        _handler_fastpath_instance,
    "fastpath_chat":            _handler_fastpath_chat,
    "fastpath_draft_goal":      _handler_fastpath_draft_goal,
    "fastpath_draft_recurring": _handler_fastpath_draft_recurring,
    "fastpath_draft_constraint":_handler_fastpath_draft_constraint,
    "card_clarify":             _handler_card_clarify,
    # Thinking modes — wrapped через execute_mode dispatcher.
    "execute_mode_horizon":     _make_thinking_handler("horizon"),
    "execute_mode_dialectic":   _make_thinking_handler("dialectic"),
    "execute_mode_tournament":  _make_thinking_handler("tournament"),
    "execute_mode_race":        _make_thinking_handler("race"),
    "execute_mode_bayes":       _make_thinking_handler("bayes"),
    "execute_mode_vector":      _make_thinking_handler("vector"),
    "execute_mode_scout":       _make_thinking_handler("scout"),
    "execute_mode_fan":         _make_thinking_handler("fan"),
    "execute_mode_cascade":     _make_thinking_handler("cascade"),
    "execute_mode_scales":      _make_thinking_handler("scales"),
    "execute_mode_pipeline":    _make_thinking_handler("pipeline"),
    "execute_mode_builder":     _make_thinking_handler("builder"),
}


def dispatch(choice: ToolChoice, ctx: Optional[dict] = None) -> dict:
    """Dispatch ToolChoice → response_dict.

    Args:
      choice: вывод pick_tool().
      ctx:    optional context (lang, profile_hint, etc).

    Returns:
      response_dict с полями text/cards/mode/mode_name (минимум; реальные
      handlers могут добавлять steps/graph_updated/awaiting_input/etc).
    """
    ctx = ctx or {}
    schema = get_tool(choice.tool)
    handler = _HANDLERS.get(schema.handler)
    if handler is None:
        log.warning(f"[tool_picker] no handler for {choice.tool} "
                    f"(handler key '{schema.handler}'), falling back to clarify")
        return _handler_card_clarify(choice.raw_message, ctx)
    try:
        return handler(choice.raw_message, ctx)
    except Exception as e:
        log.warning(f"[tool_picker] dispatch {choice.tool} failed: {e}")
        return _handler_card_clarify(choice.raw_message, ctx)
