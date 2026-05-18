"""Chat intent router — rules-first classification + mode arg prefill.

V1 had no clean intent classifier к port: its `intent_router.py` decayed
into 3 dispatch helpers and classification moved into the LLM tool_picker.
So this is net-new — rules-first per the «не усложняй» spirit + open
question 8: keyword/pattern matching, no LLM, deterministic + testable.

Four intent classes, first match wins in priority order:

  command     — explicit instruction: starts with «/» or matches a
                catalog tool (process/tools.pick_tool)
  task        — the user's own intent / goal: «нужно …», «сделать …»
  observation — first-person state statement: «устал», «чувствую …»
  chat        — default — a question / conversation

The Runtime routes each (`route_chat_intent`): command → pick_tool ·
task / observation → a workspace draft (Phase 3d — reviewable in the
Drafts panel) · chat → the normal chat path.

Mode arg prefill (V1's `prefill_args` port): once a mode-tool is picked,
`prefill_args(tool, text)` extracts field values from raw chat text per
the tool's `args_schema`. List fields (min_items ≥ 2) split on commas /
numbered lines; single-text fields take the whole message. Cheap regex
heuristic — LLM fallback layerable later когда ambiguity surfaces.
"""

from __future__ import annotations

import re

from process.modes import FieldSpec
from process.tools import Tool, pick_tool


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


# ── Mode arg extraction (V1 prefill_args port) ──────────────────────────


# Split markers for list-type fields. Includes Russian/English vs/против,
# numbered lines, and comma-separated lists. Order matters — VS-style
# splits checked before bare commas.
_VS_SPLIT = re.compile(r"\s+(?:vs\.?|против|или)\s+", re.IGNORECASE)
_NUMBERED_LINE = re.compile(r"^\s*\d+[.\)]\s+", re.MULTILINE)


def _split_list(text: str) -> list[str]:
    """Heuristic split of raw text into list items.

    Tries (in order): numbered lines (1. X / 1) X) → newlines с bullets →
    vs/против/или splits → comma split. Returns trimmed non-empty items.
    """
    s = text.strip()
    if not s:
        return []
    # Numbered or bulleted lines
    if _NUMBERED_LINE.search(s) or "\n" in s:
        parts = re.split(r"\n+", s)
        cleaned = []
        for p in parts:
            p = re.sub(r"^\s*(?:\d+[.\)]|[-*•])\s*", "", p).strip()
            if p:
                cleaned.append(p)
        if len(cleaned) >= 2:
            return cleaned
    # vs / против / или splits — common comparison syntax
    if _VS_SPLIT.search(s):
        items = [p.strip() for p in _VS_SPLIT.split(s) if p.strip()]
        if len(items) >= 2:
            return items
    # Bare commas — last resort (only if at least one comma present)
    if "," in s:
        items = [p.strip() for p in s.split(",") if p.strip()]
        if len(items) >= 2:
            return items
    return [s]


def _extract_field(spec: FieldSpec, text: str) -> object | None:
    """Best-effort extraction of one field's value от raw text."""
    if spec.type == "list":
        items = _split_list(text)
        if not items:
            return None
        return items
    if spec.type == "number":
        match = re.search(r"-?\d+(?:[.,]\d+)?", text)
        if match:
            try:
                return float(match.group(0).replace(",", "."))
            except ValueError:
                return None
        return None
    # text / textarea / select — take the trimmed message
    return text.strip() or None


def prefill_args(tool: Tool, text: str) -> dict:
    """Extract args от raw chat text per tool's schema.

    Returns `{field_name: extracted_value}` only for fields где extraction
    succeeded. Missing fields = caller (UI confirmation form) prompts user.

    Each field reads the WHOLE message — schemas are designed so one input
    drives the primary field; list fields naturally split on punctuation.
    """
    if not tool.args_schema:
        return {}
    args: dict = {}
    for spec in tool.args_schema:
        value = _extract_field(spec, text)
        if value is not None and value != "":
            args[spec.name] = value
    return args


def pick_mode_with_args(
    text: str,
    loop_activations: dict[str, float] | None = None,
) -> tuple[Tool | None, dict]:
    """One-shot mode classification + arg extraction.

    Returns `(tool, args)`. Tool is None когда no catalog match — caller
    falls back к plain chat. Args may be empty if extraction failed —
    UI confirmation form is the recovery path.
    """
    tool = pick_tool(text, loop_activations=loop_activations)
    if tool is None:
        return None, {}
    return tool, prefill_args(tool, text)
