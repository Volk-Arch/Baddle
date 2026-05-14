"""Chat intent router — rules-first classification of /api/chat input.

V1 had no clean intent classifier к port: its `intent_router.py` decayed
into 3 dispatch helpers and classification moved into the LLM tool_picker.
So this is net-new — and rules-first per the «не усложняй» spirit + open
question 8: keyword/pattern matching, no LLM, deterministic + testable.

Four classes, first match wins in priority order:

  command     — explicit instruction: starts with «/» or matches a
                catalog tool (process/tools.pick_tool)
  task        — the user's own intent / goal: «нужно …», «сделать …»
  observation — first-person state statement: «устал», «чувствую …»
  chat        — default — a question / conversation

The Runtime routes each (`route_chat_intent`): command → pick_tool ·
task / observation → a workspace draft (Phase 3d — reviewable in the
Drafts panel) · chat → the normal chat path.
"""

from __future__ import annotations

from process.tools import pick_tool


INTENT_CLASSES = ("command", "task", "observation", "chat")

# Task-intent markers — the user describing something they mean to do.
# Trailing space on the short ambiguous ones (надо/нужно/хочу) so they
# don't match inside «надоело», «нужное», etc.
_TASK_MARKERS = (
    "нужно ", "надо ", "хочу ", "сделать", "доделать", "дописать",
    "выполнить", "план:", "цель:", "задача:",
)

# Observation markers — first-person state / feeling statements.
_OBSERVATION_MARKERS = (
    "устал", "вымотан", "выгор", "чувствую", "тревог", "не могу",
    "тяжело", "болит", "грустно", "нет сил",
)


def classify_intent(text: str) -> str:
    """Classify chat input — one of INTENT_CLASSES. First match wins, in
    priority order command → task → observation → chat."""
    s = (text or "").strip()
    low = s.lower()
    if not low:
        return "chat"
    # command — explicit slash, or a catalog-tool keyword match
    if s.startswith("/") or pick_tool(s) is not None:
        return "command"
    # task — the user's own intent
    if any(m in low for m in _TASK_MARKERS):
        return "task"
    # observation — first-person state statement
    if any(m in low for m in _OBSERVATION_MARKERS):
        return "observation"
    return "chat"
