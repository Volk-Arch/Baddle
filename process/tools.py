"""Tool catalog — declarative tool descriptors + state-affinity picker.

Per V3 merger plan Phase 3f + open question 8: rules-first selection,
no LLM. **Probabilistic state-affinity** added 2026-05-16 (external LLM
proposal — `Action_Score(A_i) = keyword_match + Σ_j P(loop_j) · Affinity
(A_i, loop_j)`). Substrate's «mood» (loop activations от V1 port) provides
tiebreaker для keyword-matched tools AND autonomous suggestion когда user
text is ambiguous. Keyword score (integer ~0-3) dominates state-affinity
score (float ~0-1) when explicit user intent present — rules-first
preserved.

A `Tool` is a frozen descriptor — name, RU label, description, keywords
(the picker's match surface), Power cost estimate, `handler` dispatch
target, and per-loop `affinity` (which substrate-state loop the tool fits).
Declarative data + functions, NOT a class hierarchy.
"""

from __future__ import annotations

from dataclasses import dataclass, field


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
    # Per-loop affinity ∈ [0, 1] — «how well this tool fits each substrate
    # state». Domain choice (which tools serve which moods). E.g.,
    # `decompose_goal` fits R1_Flow (productive) badly fits R2_Stress
    # (substrate overloaded). Empty → no state preference (legacy behavior).
    affinity: tuple[tuple[str, float], ...] = ()

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "label": self.label,
            "description": self.description,
            "keywords": list(self.keywords),
            "handler": self.handler,
            "cost": {"v": self.v, "u": self.u},
            "affinity": dict(self.affinity),
        }


# Initial catalog — 4 tools wrapping capabilities V2 already has. Keywords
# are lowercase substrings matched against the user's text. Affinities
# encode «which substrate state each tool serves»:
#   R1_Flow        — engaged + productive; energy для elaboration
#   R2_Stress      — overloaded; only lightweight actions
#   B1_Homeostasis — default / low-key tasks
#   B3_Recovery    — depleted; reflection but no new heavy work
CATALOG: tuple[Tool, ...] = (
    Tool(
        name="search_memory",
        label="Поиск в памяти",
        description="Найти в графе / резонансе мысли, близкие к запросу.",
        keywords=("найди", "поищи", "вспомни", "что я", "искал", "в памяти"),
        handler="search_memory",
        v=0.2, u=0.2,
        affinity=(  # lightweight lookup — fits most states, B1 default
            ("R1_Flow", 0.7),
            ("R2_Stress", 0.3),
            ("B1_Homeostasis", 0.9),
            ("B3_Recovery", 0.5),
        ),
    ),
    Tool(
        name="decompose_goal",
        label="Разбить цель",
        description="Разложить крупную цель на под-шаги.",
        keywords=("разбей", "декомпоз", "по шагам", "распиши", "подзадач"),
        handler="decompose_goal",
        v=0.5, u=0.5,
        affinity=(  # planning — needs productive engagement, avoid stress
            ("R1_Flow", 1.0),
            ("R2_Stress", 0.1),
            ("B1_Homeostasis", 0.5),
            ("B3_Recovery", 0.2),
        ),
    ),
    Tool(
        name="schedule_reminder",
        label="Напоминание",
        description="Поставить цель с дедлайном — напомнить к сроку.",
        keywords=("напомни", "дедлайн", "к завтра", "к сроку", "запланируй"),
        handler="schedule_reminder",
        v=0.2, u=0.2,
        affinity=(  # admin — works в most states, B1 default
            ("R1_Flow", 0.5),
            ("R2_Stress", 0.4),
            ("B1_Homeostasis", 0.8),
            ("B3_Recovery", 0.6),
        ),
    ),
    Tool(
        name="think",
        label="Подумать",
        description="Прогнать запрос через Cognitive Engine — «пока не сойдётся».",
        keywords=("подумай", "обдумай", "разверни", "глубже", "проработай"),
        handler="think",
        v=0.7, u=0.7,
        affinity=(  # deep iteration — needs flow OR reflective recovery
            ("R1_Flow", 1.0),
            ("R2_Stress", 0.1),
            ("B1_Homeostasis", 0.4),
            ("B3_Recovery", 0.7),
        ),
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


def pick_tool(
    text: str,
    loop_activations: dict[str, float] | None = None,
) -> Tool | None:
    """Probabilistic tool selection — keyword match + state-affinity.

    Per external LLM proposal («Action_Score = Σ_j P(state_j) ·
    Affinity»): score combines (a) keyword-match count (integer ~0-3,
    explicit user intent) и (b) substrate's loop activation × per-tool
    affinity (float ~0-1, autonomous «mood-fit»). Argmax wins; зero score
    → None (no tool fits, caller falls к plain chat).

    Rules-first preserved: keyword integer score dominates when user
    explicit; state-affinity decides ties и suggests когда user ambiguous.
    No thresholds — pure weighted competition.
    """
    low = (text or "").lower()
    best: Tool | None = None
    best_score = 0.0
    for t in CATALOG:
        keyword_score = sum(1 for kw in t.keywords if kw in low)
        state_score = _state_affinity_score(t, loop_activations)
        score = keyword_score + state_score
        if score > best_score:
            best_score = score
            best = t
    return best if best_score > 0 else None
