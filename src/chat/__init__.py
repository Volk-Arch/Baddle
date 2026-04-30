"""Chat — UI persistence + slash commands + standalone chat-with-LLM blueprint.

W11 #5 (2026-04-30): объединено в package из 3 sibling файлов:
  - routes.py    /chat/* blueprint (direct chat-with-LLM, не /assist)
  - history.py   UI persistence layer для /assist/chat/* (W14.6 complementary
                 с workspace, decided 2026-04-29 — не trim)
  - commands.py  slash-команды («как я?» / «запусти X» / «план») prefilter
                 перед classify_intent_llm в io/routes/chat.py

Public API ниже — convenience re-exports. Полные пути работают тоже.
"""
from .routes import chat_bp
from .history import (
    append_entry,
    load_history,
    clear_history,
)
from .commands import try_handle

__all__ = [
    "chat_bp",
    "append_entry",
    "load_history",
    "clear_history",
    "try_handle",
]
