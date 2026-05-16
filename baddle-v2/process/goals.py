"""Goals — predictive primitives.

Goal = baddle's prediction что user выполнит X by deadline. Beta(α, β) belief
tracks confidence. Outcome updates substrate:

  - User confirmed → α += 1 + posterior nudge per completion_delta (valence
    + agency boost)
  - Deadline passed без confirmation → β += 1 + posterior nudge toward
    «миssed» state (valence dip, agency dip — PE feedback)

«Goals = смысл жизни» framing: baddle's prediction surprise tied к user
follow-through. Bad prediction → strong PE signal → substrate adapts.

Replaces v1 heavyweight CRUD (oneshot/recurring/constraint) с single
prediction primitive. Recurring/constraint can compose as multiple
short-deadline goals если нужно.
"""

from __future__ import annotations

import datetime as _dt
import time as _time
from typing import Any

import numpy as np

from memory.graph import ActionGraph, Node
from process.task_power import (
    DEFAULT_INTEREST,
    DEFAULT_U,
    DEFAULT_V,
    estimate_task_cost,
    normalize_contours,
)


GOAL_STATUSES = ("active", "done", "missed")

# Layer 4 outcome-attributed Hebbian — fired on goal completion. lr_outcome
# 2e-5 (matches per-tick Hebbian magnitude, но applied once per completion
# event — substrate «remembers» the state pattern что worked). Mean-centered
# баseline matches Runtime.tick Hebbian: chem axes neutral at 0.5,
# aux+body neutral at 0.
OUTCOME_HEBBIAN_LR = 2e-5

# Default substrate state delta applied at completion (positive shift) /
# inversely при miss (negative shift). Override per goal via add_goal kwarg.
DEFAULT_COMPLETION_DELTA = {
    "valence": 0.65,
    "agency": 0.65,
}

# Default Beta prior — weakly confident (mean 0.5, low evidence weight).
DEFAULT_ALPHA = 2.0
DEFAULT_BETA = 2.0

# Observation variance for posterior update — moderate signal strength.
POSTERIOR_OBS_VAR = 0.5


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def _get_goal(graph: ActionGraph, goal_id: int) -> Node | None:
    n = graph.get_node(goal_id)
    if n is None or n.type != "goal":
        return None
    return n


def _apply_substrate_delta(substrate: Any, delta: dict, invert: bool = False) -> None:
    """Apply posterior nudge per delta {axis_name: target_mean}.

    invert=True flips target via (1 - target) — used при miss to push
    posteriors к opposite end (e.g. valence 0.65 → 0.35 on miss).
    """
    if substrate is None:
        return
    from core.posteriors import bayesian_update
    for axis_name, target in delta.items():
        p = substrate.posteriors.get(axis_name)
        if p is None:
            continue
        t = 1.0 - float(target) if invert else float(target)
        p.mean, p.variance = bayesian_update(
            p.mean, p.variance, t, POSTERIOR_OBS_VAR,
        )
        p.evidence_count += 1


def apply_outcome_hebbian(
    substrate: Any,
    state: Any,
    lr: float = OUTCOME_HEBBIAN_LR,
) -> None:
    """Layer 4 outcome-attributed Hebbian — reinforces state pattern что worked.

    Per wave-paradigm.md § Layer 4 — «outcome-attributed learning: this state
    pattern WORKED». Called on goal completion (success); NOT called on miss
    (don't reinforce failure pattern).

    Mean-centered baseline matches Runtime.tick tonic Hebbian — chem axes
    neutral at 0.5, aux+body neutral at 0. Without centering, outer(u, u)
    с positive baseline produces runaway saturation.

    Clip + diagonal-zero applied (parallels Runtime.tick chain).
    No-op if substrate / state / couplings missing.
    """
    if substrate is None or state is None:
        return
    couplings = getattr(substrate, "couplings", None)
    if couplings is None:
        return
    from core.state_vector import CHEM_AXES

    n_units = state.units.shape[0]
    baseline = np.zeros(n_units)
    baseline[:len(CHEM_AXES)] = 0.5
    couplings.hebbian_update(state.units, lr=lr, baseline=baseline)

    if not np.all(np.isfinite(couplings.w)):
        couplings.w = np.nan_to_num(
            couplings.w, nan=0.0, posinf=1.0, neginf=-1.0,
        )
    np.clip(couplings.w, -1.0, 1.0, out=couplings.w)
    np.fill_diagonal(couplings.w, 0.0)


# ── Create / read ─────────────────────────────────────────────────────────


def add_goal(
    graph: ActionGraph,
    text: str,
    deadline_ts: float | None = None,
    completion_delta: dict | None = None,
    alpha: float = DEFAULT_ALPHA,
    beta: float = DEFAULT_BETA,
    v: float = DEFAULT_V,
    u: float = DEFAULT_U,
    interest: float = DEFAULT_INTEREST,
    contours: dict | None = None,
) -> int:
    """Register new goal — baddle predicts user will complete by deadline.

    deadline_ts: Unix timestamp. None = no deadline (won't auto-miss).
    completion_delta: per-axis target mean при completion. Default
        {valence: 0.65, agency: 0.65}.
    v / u / interest / contours: Power vector (Phase 3e) — volume,
        uncertainty, motivation, and where the cost lands (phys/affect/
        cogload). Defaults seed a midrange estimate; the static per-contour
        cost is `process/task_power.estimate_task_cost`.

    Returns: graph node id.
    """
    extras: dict[str, Any] = {
        "status": "active",
        "alpha": float(alpha),
        "beta": float(beta),
        "deadline_ts": deadline_ts,
        "completion_delta": completion_delta or dict(DEFAULT_COMPLETION_DELTA),
        "done_ts": None,
        "missed_ts": None,
        "V": float(v),
        "U": float(u),
        "interest": float(interest),
        "contours": normalize_contours(contours),
    }
    return graph.add_node(text, node_type="goal", topic="goal", extras=extras)


def list_goals(
    graph: ActionGraph,
    status: str | None = None,
    limit: int | None = None,
) -> list[Node]:
    """Filtered live goal nodes. status ∈ {active, done, missed} or None=all."""
    out: list[Node] = []
    for n in graph.nodes:
        if n.type != "goal" or n.scope != "graph":
            continue
        if status is not None and n.extras.get("status") != status:
            continue
        out.append(n)
    if limit is not None:
        out = out[:limit]
    return out


def get_goal(graph: ActionGraph, goal_id: int) -> Node | None:
    return _get_goal(graph, goal_id)


# ── Outcomes (predict ↔ confirm/miss) ─────────────────────────────────────


def complete_goal(
    graph: ActionGraph,
    goal_id: int,
    substrate: Any = None,
    state: Any = None,
) -> bool:
    """User confirmed completion. α += 1 + positive substrate delta + Layer 4
    outcome-attributed Hebbian (when state provided).

    Layer 4 Hebbian reinforces the state pattern at completion («this worked»)
    — substrate gravitates toward similar attractors next time. Mean-centered,
    same baseline як tonic tick Hebbian — only deviations strengthen.

    Returns False if goal not found или already terminal.
    """
    n = _get_goal(graph, goal_id)
    if n is None or n.extras.get("status") != "active":
        return False
    n.extras["alpha"] = float(n.extras.get("alpha", DEFAULT_ALPHA)) + 1.0
    n.extras["status"] = "done"
    n.extras["done_ts"] = _now_iso()
    # Phase 3e — record the realized per-contour Power cost. Observable
    # outcome signal; the Runtime wrapper feeds the cogload component back
    # into focus_residue (closes the capacity loop).
    n.extras["realized_cost"] = estimate_task_cost(n)
    _apply_substrate_delta(
        substrate, n.extras.get("completion_delta") or {},
        invert=False,
    )
    # Layer 4 — outcome-attributed Hebbian (skip if state не provided —
    # legacy callers / tests without runtime context still work).
    apply_outcome_hebbian(substrate, state)
    return True


def miss_goal(
    graph: ActionGraph,
    goal_id: int,
    substrate: Any = None,
) -> bool:
    """Goal missed (manual или via check_deadlines). β += 1 + negative delta.

    NO Hebbian update on miss — per wave-paradigm.md § Layer 4: «No Hebbian
    update on missed-goal state (don't reinforce failure pattern)». Substrate
    must NOT learn the pattern что accompanied failure.

    Layer 3 force-disruption (exploration boost) wired separately at Runtime
    level — caller intercepts missed_ids от check_deadlines / app endpoint
    + invokes stuck_detector.force_fire.

    Returns False if goal not found или already terminal.
    """
    n = _get_goal(graph, goal_id)
    if n is None or n.extras.get("status") != "active":
        return False
    n.extras["beta"] = float(n.extras.get("beta", DEFAULT_BETA)) + 1.0
    n.extras["status"] = "missed"
    n.extras["missed_ts"] = _now_iso()
    _apply_substrate_delta(
        substrate, n.extras.get("completion_delta") or {},
        invert=True,
    )
    return True


def check_deadlines(
    graph: ActionGraph,
    substrate: Any = None,
    now_ts: float | None = None,
) -> list[int]:
    """Auto-miss active goals past deadline. Returns missed node ids.

    Called periodically by Runtime.tick() (e.g. every 60 wall-clock seconds).
    """
    now = float(now_ts if now_ts is not None else _time.time())
    missed: list[int] = []
    for n in graph.nodes:
        if n.type != "goal" or n.scope != "graph":
            continue
        if n.extras.get("status") != "active":
            continue
        deadline = n.extras.get("deadline_ts")
        if deadline is None or now < float(deadline):
            continue
        if miss_goal(graph, n.id, substrate=substrate):
            missed.append(n.id)
    return missed


# ── Belief inspection ────────────────────────────────────────────────────


def goal_belief(goal_node: Node) -> dict:
    """Predictive confidence Mean + 95% CI from Beta(α, β)."""
    import math
    a = float(goal_node.extras.get("alpha", DEFAULT_ALPHA))
    b = float(goal_node.extras.get("beta", DEFAULT_BETA))
    total = a + b
    mean = a / total if total > 0 else 0.5
    var = (a * b) / ((total ** 2) * (total + 1)) if total > 1 else 0.25
    std = math.sqrt(var)
    return {
        "alpha": a, "beta": b,
        "mean": round(mean, 3),
        "std": round(std, 3),
        "ci_lower": max(0.0, round(mean - 1.96 * std, 3)),
        "ci_upper": min(1.0, round(mean + 1.96 * std, 3)),
    }


# ── Stats ────────────────────────────────────────────────────────────────


def goal_stats(graph: ActionGraph) -> dict[str, Any]:
    """Aggregate counts by status + mean confidence across active goals."""
    goals = [n for n in graph.nodes if n.type == "goal" and n.scope == "graph"]
    by_status: dict[str, int] = {"active": 0, "done": 0, "missed": 0}
    active_confidence_sum = 0.0
    active_count = 0
    for g in goals:
        s = g.extras.get("status", "active")
        by_status[s] = by_status.get(s, 0) + 1
        if s == "active":
            active_confidence_sum += goal_belief(g)["mean"]
            active_count += 1
    total = len(goals)
    completed = by_status.get("done", 0)
    missed = by_status.get("missed", 0)
    settled = completed + missed
    return {
        "total": total,
        "by_status": by_status,
        "completion_rate": round(completed / settled, 3) if settled else 0.0,
        "mean_active_confidence": round(
            active_confidence_sum / active_count, 3
        ) if active_count else 0.5,
    }


def maybe_check_deadlines(rt: "Any") -> None:  # noqa: F821
    """Per-tick goal-deadline hook (extracted 2026-05-15 per logic
    audit finding A).

    Interval-gated `check_deadlines` call. Auto-misses expired active
    goals + nudges valence/agency posteriors negatively (PE feedback).
    Layer 4 — each missed goal triggers Layer 3 force-fire
    (`_fire_outcome_miss_disruption`). Silent on failure.
    """
    if (rt.loop.ts - rt._last_goal_deadline_check_ts
            < rt.goal_deadline_check_interval_sec):
        return
    try:
        missed_ids = check_deadlines(rt.graph, substrate=rt.substrate)
        for mid in missed_ids:
            rt._fire_outcome_miss_disruption(mid)
    except Exception:
        pass
    rt._last_goal_deadline_check_ts = rt.loop.ts
