"""Tool picker — единый источник «как обработать сообщение юзера».

Архитектура (W19, 2026-05-06):
  • Schema registry — `schemas.py:TOOLS` — описание всех ~29 действий
    (thinking modes + chat commands + activity events + drafts + misc).
  • Picker — `picker.py:pick_tool(message, ctx)` → ToolChoice. Heuristic-
    based: regex matchers + priority pipeline. **Без LLM-калов в самом
    picker'е** (детерминирован, тестируем).
  • Dispatcher — `dispatch.py:dispatch(choice, message, ctx)` → response_dict.
    Map tool name → existing handler.

Замена 5-step ad-hoc classify chain (chat/commands.try_handle → intent_router
→ fastpath chain → classify_intent_llm) на единый pipeline. Phase 1 — pure
heuristic; Phase 2 (когда appetite) — добавить delegation в intent_router LLM
для substantive cases. Phase 6 (optional) — native function-calling API.

См. [planning/tool-picker-design.md](../../../planning/tool-picker-design.md).
"""
from .schemas import ToolSchema, ToolChoice, FieldSpec, TOOLS, get_tool
from .picker import pick_tool
from .dispatch import dispatch
from .prefill import prefill_args, assemble_message

__all__ = ["ToolSchema", "ToolChoice", "FieldSpec", "TOOLS", "get_tool",
           "pick_tool", "dispatch", "prefill_args", "assemble_message"]
