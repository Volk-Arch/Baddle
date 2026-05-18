"""Tool catalog — V1-port modes + utility actions.

Refactored 2026-05-18 — `process/modes.py` ported the V1 thinking-mode
table (11 modes). The catalog composes them as `Tool`s wrapping
`mode_id`, plus a handful of non-thinking utility actions
(search_memory, schedule_reminder) the chat picker may surface.

Each mode-tool carries the mode's `args_schema` (FieldSpec list) — the
picker uses this к extract args from chat input AND drive the
confirmation UI form. Plain utility tools have empty args_schema.

Per `feedback_v2_anti_bloat`: declarative data + functions, NOT a class
hierarchy. The picker reads catalog + substrate loop activations →
keyword + state-affinity score → argmax.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from process.modes import MODES, FieldSpec, Mode, get_mode


@dataclass(frozen=True)
class Tool:
    """A catalog tool — descriptor only; execution is the handler's job.

    Two flavors:
      - Mode-tool: `mode_id` set → invokes `hybrid_think(mode_id=..., args)`
      - Utility:   `mode_id` empty → handler dispatches к Runtime method
    """

    name: str
    label: str                  # short RU label for UI
    description: str            # «when to pick this»
    keywords: tuple[str, ...]   # picker match surface (lowercased substrings)
    handler: str                # dispatch target label
    v: float = 0.3              # Power volume estimate
    u: float = 0.3              # Power uncertainty estimate
    # Per-loop affinity ∈ [0, 1] — «how well this tool fits each substrate
    # state». Domain choice (which tools serve which moods).
    affinity: tuple[tuple[str, float], ...] = ()
    # Mode integration — set when this tool wraps а thinking mode.
    mode_id: str = ""
    args_schema: tuple[FieldSpec, ...] = ()
    examples: tuple[str, ...] = ()
    intro: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "label": self.label,
            "description": self.description,
            "keywords": list(self.keywords),
            "handler": self.handler,
            "cost": {"v": self.v, "u": self.u},
            "affinity": dict(self.affinity),
            "mode_id": self.mode_id or None,
            "args_schema": [f.to_dict() for f in self.args_schema],
            "examples": list(self.examples),
            "intro": self.intro,
        }


# ── Utility tools (non-thinking actions) ────────────────────────────────


_UTILITY_TOOLS: tuple[Tool, ...] = (
    Tool(
        name="search_memory",
        label="Поиск в памяти",
        description="Найти в графе / резонансе мысли, близкие к запросу.",
        keywords=("найди", "поищи", "вспомни", "что я", "искал", "в памяти"),
        handler="search_memory",
        v=0.2, u=0.2,
        affinity=(
            ("R1_Flow", 0.7), ("R2_Stress", 0.3),
            ("B1_Homeostasis", 0.9), ("B3_Recovery", 0.5),
        ),
    ),
    Tool(
        name="schedule_reminder",
        label="Напоминание",
        description="Поставить цель с дедлайном — напомнить к сроку.",
        keywords=("напомни", "дедлайн", "к завтра", "к сроку", "запланируй"),
        handler="schedule_reminder",
        v=0.2, u=0.2,
        affinity=(
            ("R1_Flow", 0.5), ("R2_Stress", 0.4),
            ("B1_Homeostasis", 0.8), ("B3_Recovery", 0.6),
        ),
    ),
)


def _mode_to_tool(mode: Mode) -> Tool:
    """Wrap a Mode as a Tool — picker treats both уniformly."""
    return Tool(
        name=mode.id,
        label=mode.label,
        description=mode.description,
        keywords=mode.keywords,
        handler="think_mode",
        v=0.7, u=0.7,
        affinity=mode.affinity,
        mode_id=mode.id,
        args_schema=mode.args_schema,
        examples=mode.examples,
        intro=mode.intro,
    )


# Catalog = mode-tools (from MODES) + utility tools. Ordered с modes first
# (more substantive); picker's argmax tiebreaker is insertion order.
CATALOG: tuple[Tool, ...] = tuple(_mode_to_tool(m) for m in MODES) + _UTILITY_TOOLS


def list_tools() -> list[dict]:
    """JSON-safe catalog for the UI / API."""
    return [t.to_dict() for t in CATALOG]


def get_tool(name: str) -> Tool | None:
    """Look up a catalog tool by name."""
    for t in CATALOG:
        if t.name == name:
            return t
    return None


def _state_affinity_score(
    tool: Tool, loop_activations: dict[str, float] | None,
) -> float:
    """Σ_j loop_activation(j) · affinity(tool, j). ∈ [0, 1]."""
    if not loop_activations or not tool.affinity:
        return 0.0
    return sum(
        float(loop_activations.get(loop, 0.0)) * aff
        for loop, aff in tool.affinity
    )


def _keyword_score(tool: Tool, low_text: str) -> int:
    """Count keyword matches + example-substring hits."""
    score = sum(1 for kw in tool.keywords if kw in low_text)
    # Examples also count weakly — full-phrase matches indicate clear intent.
    for ex in tool.examples:
        ex_low = ex.lower()
        if ex_low and ex_low in low_text:
            score += 2
    return score


def pick_tool(
    text: str,
    loop_activations: dict[str, float] | None = None,
) -> Tool | None:
    """Probabilistic tool selection — keyword match + state-affinity.

    Score combines (a) keyword match count (integer ~0-3, explicit user
    intent) и (b) substrate's loop activation × per-tool affinity
    (float ~0-1, autonomous «mood-fit»). Argmax wins; zero score → None
    (no tool fits, caller falls к plain chat).

    Rules-first preserved: keyword integer score dominates when user
    explicit; state-affinity decides ties и suggests когда user
    ambiguous. No thresholds — pure weighted competition.
    """
    low = (text or "").lower()
    best: Tool | None = None
    best_score = 0.0
    for t in CATALOG:
        keyword_score = _keyword_score(t, low)
        state_score = _state_affinity_score(t, loop_activations)
        score = keyword_score + state_score
        if score > best_score:
            best_score = score
            best = t
    return best if best_score > 0 else None
