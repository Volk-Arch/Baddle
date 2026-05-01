"""POLICY_TABLE: dominant loop → dispatcher policy bundle (Slice 5).

Policy = {filter, tone, suggest, budget_mode}. Consumed Dispatcher.dispatch()
+ select_tasks_for_briefing для emission rules. `B4_Calibration` parallel
always-on signal не маппится в Policy — affects logging only.

`BUDGET_MAP` per `budget_mode` → signals/hour budget (заменяет hardcoded
`dispatcher.budget_per_window=5`). `FILTER_URGENCY_FLOOR` per `filter` →
minimum urgency для emission (strictness gradient).

См. `planning/loop-engine-design.md` § «5 петель — semantic».
"""
from __future__ import annotations

from typing import Literal, TypedDict


FilterMode = Literal["loose", "adaptive", "strict", "rest_only"]
ToneMode = Literal["focused", "neutral", "gentle", "calm"]
SuggestMode = Literal["deep_work", "maintain", "decompose", "motor", "observe"]
BudgetMode = Literal["expanded", "derived", "minimal", "recovery", "adaptive"]


class Policy(TypedDict):
    filter: FilterMode
    tone: ToneMode
    suggest: SuggestMode
    budget_mode: BudgetMode


POLICY_TABLE: dict[str, Policy] = {
    "R1_Flow": {
        "filter": "loose",
        "tone": "focused",
        "suggest": "deep_work",
        "budget_mode": "expanded",
    },
    "R2_Stress": {
        "filter": "strict",
        "tone": "gentle",
        "suggest": "decompose",
        "budget_mode": "minimal",
    },
    "B1_Homeostasis": {
        "filter": "adaptive",
        "tone": "neutral",
        "suggest": "maintain",
        "budget_mode": "derived",
    },
    "B3_Recovery": {
        "filter": "rest_only",
        "tone": "calm",
        "suggest": "motor",
        "budget_mode": "recovery",
    },
    # B4_Calibration не маппится в Policy — runs parallel; affects calibration only.
}


BUDGET_MAP: dict[str, float] = {
    "expanded":  8.0,    # R1_Flow — больше signals в час
    "derived":   5.0,    # B1 default — текущее поведение
    "minimal":   1.5,    # R2_Stress — почти silent
    "recovery":  0.5,    # B3_Recovery — только critical
    "adaptive":  4.0,    # transient B4 mode (если станет dominant)
}


FILTER_URGENCY_FLOOR: dict[str, float] = {
    "loose":     0.3,    # admit lower-urgency signals
    "adaptive":  0.5,
    "strict":    0.75,
    "rest_only": 0.9,    # almost critical-only
}


def get_policy(loop_name: str) -> Policy:
    """Loop name → Policy bundle. Fallback `B1_Homeostasis` (default attractor)."""
    return POLICY_TABLE.get(loop_name, POLICY_TABLE["B1_Homeostasis"])


def get_budget(loop_name: str) -> float:
    """Loop name → signals/hour budget."""
    return BUDGET_MAP[get_policy(loop_name)["budget_mode"]]


def get_urgency_floor(loop_name: str) -> float:
    """Loop name → minimum urgency для emit (filter strictness)."""
    return FILTER_URGENCY_FLOOR[get_policy(loop_name)["filter"]]
