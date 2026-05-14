"""Tool catalog — declarative tool descriptors + a rules-first picker.

Per planning/v3-merger-plan.md § Phase 3f + open question 8: «Rules first
— cheap, deterministic, debuggable. LLM-pick as a later upgrade.» So
`pick_tool` is keyword matching against the catalog, NOT an LLM call (V1's
tool_picker was a single LLM call with the catalog in the system prompt —
that is the later upgrade, not the MVP).

A `Tool` is a frozen descriptor — name, RU label, description, keywords
(the picker's match surface), a Power cost estimate (V/U, per
process/task_power), and a `handler` label (the dispatch target; execution
wiring is a later step — this chunk is the catalog foundation). Declarative
data + functions, NOT a class hierarchy (feedback_v2_anti_bloat).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Tool:
    """A catalog tool — descriptor only; execution is the handler's job."""

    name: str
    label: str                  # short RU label for UI
    description: str            # «when to pick this»
    keywords: tuple[str, ...]   # picker match surface (lowercased substrings)
    handler: str                # dispatch target label
    v: float = 0.3              # Power volume estimate
    u: float = 0.3              # Power uncertainty estimate

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "label": self.label,
            "description": self.description,
            "keywords": list(self.keywords),
            "handler": self.handler,
            "cost": {"v": self.v, "u": self.u},
        }


# Initial catalog — 4 tools wrapping capabilities V2 already has. Keywords
# are lowercase substrings matched against the user's text.
CATALOG: tuple[Tool, ...] = (
    Tool(
        name="search_memory",
        label="Поиск в памяти",
        description="Найти в графе / резонансе мысли, близкие к запросу.",
        keywords=("найди", "поищи", "вспомни", "что я", "искал", "в памяти"),
        handler="search_memory",
        v=0.2, u=0.2,
    ),
    Tool(
        name="decompose_goal",
        label="Разбить цель",
        description="Разложить крупную цель на под-шаги.",
        keywords=("разбей", "декомпоз", "по шагам", "распиши", "подзадач"),
        handler="decompose_goal",
        v=0.5, u=0.5,
    ),
    Tool(
        name="schedule_reminder",
        label="Напоминание",
        description="Поставить цель с дедлайном — напомнить к сроку.",
        keywords=("напомни", "дедлайн", "к завтра", "к сроку", "запланируй"),
        handler="schedule_reminder",
        v=0.2, u=0.2,
    ),
    Tool(
        name="think",
        label="Подумать",
        description="Прогнать запрос через Cognitive Engine — «пока не сойдётся».",
        keywords=("подумай", "обдумай", "разверни", "глубже", "проработай"),
        handler="think",
        v=0.7, u=0.7,
    ),
)


def list_tools() -> list[dict]:
    """JSON-safe catalog for the UI / API."""
    return [t.to_dict() for t in CATALOG]


def get_tool(name: str) -> Tool | None:
    """Look up a catalog tool by name."""
    for t in CATALOG:
        if t.name == name:
            return t
    return None


def pick_tool(text: str) -> Tool | None:
    """Rules-first tool selection — the tool whose keywords best match the
    text, or None (→ the caller falls through to plain chat).

    Score = count of catalog keywords found as substrings of the lowercased
    text; highest score wins, ties broken by catalog order. Deterministic,
    no LLM (open question 8 — LLM-pick is the later upgrade).
    """
    low = (text or "").lower()
    best: Tool | None = None
    best_score = 0
    for t in CATALOG:
        score = sum(1 for kw in t.keywords if kw in low)
        if score > best_score:
            best_score = score
            best = t
    return best
