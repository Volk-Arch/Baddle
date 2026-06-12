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
from process.tasks import ORIGIN_SUBSTRATE, ORIGIN_USER


GOAL_STATUSES = ("active", "done", "missed")

# Goal kinds (V1 port — 2026-05-20). oneshot closes via complete/miss;
# recurring (привычка) accumulates instances, stays active; constraint
# (граница) accumulates violations, stays active.
GOAL_KINDS = ("oneshot", "recurring", "constraint")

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

# A fresh goal is an OPEN LOOP — seed its node Beta at the frontier (1, 1):
# mean 0.5, MAXIMUM posterior variance. `_node_uncertainty` reads that variance
# as the Zeigarnik charge, so an open intention pulls reactivation as hard as an
# un-settled thought; a terminal outcome grows evidence and discharges it.
DEFAULT_ALPHA = 1.0
DEFAULT_BETA = 1.0

# Evidence a TERMINAL outcome (oneshot completion / miss) carries — a decisive
# resolution, worth more than one incremental observation, so the loop settles
# (variance ↓ → discharge) rather than nudging. Recurring instances / constraint
# violations stay incremental (+1) — the loop stays active, mildly charged.
LOOP_CLOSE_STRENGTH = 3.0

# Observation variance for posterior update — moderate signal strength.
POSTERIOR_OBS_VAR = 0.5


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def _get_goal(graph: ActionGraph, goal_id: int) -> Node | None:
    n = graph.get_node(goal_id)
    if n is None or n.type != "goal":
        return None
    return n


def _apply_substrate_delta(substrate: Any, delta: dict, rpe: float = 1.0) -> None:
    """RPE-scaled outcome RECOGNITION absorb per delta {axis_name: max-surprise target}.

    The kernel position encodes WHERE the outcome landed, scaled by the PREDICTION
    ERROR (Schultz/Montague): per axis `target = 0.5 + (axis_target − 0.5)·rpe`, so
    an unexpected completion lays a kernel at the configured target (e.g. valence
    0.65), an unexpected miss at the mirror (0.35), an expected outcome ~neutral.
    `rpe = outcome − goal_belief` (signed).

    The kernel is a MEMORY of the outcome, not a mood force: capacity-pressure reads
    bank mass below prior (learned depletion), Q-factor counts bank confidence
    (precision from lived outcomes). Since 2026-06-11 aux banks exert NO SDE force —
    the additive-era «nudge toward target» inverted into a repeller at the c.2 absorb
    swap and dragged idle mood down (probed: −0.075 per fresh completion). The mood
    push lives where it belongs: outcome → felt agency (`_attribute_task_rpe` in the
    runtime wrappers) + the goal_pressure relief coupling.
    """
    if substrate is None:
        return
    r = max(-1.0, min(1.0, float(rpe)))
    for axis_name, target in delta.items():
        p = substrate.posteriors.get(axis_name)
        if p is None:
            continue
        t = 0.5 + (float(target) - 0.5) * r
        p.absorb(max(0.0, min(1.0, t)))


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
    kind: str = "oneshot",
    schedule: str | None = None,
    polarity: str | None = None,
    category: str | None = None,
    origin: str = ORIGIN_USER,
) -> int:
    """Register new goal — baddle predicts user will complete by deadline.

    deadline_ts: Unix timestamp. None = no deadline (won't auto-miss).
    completion_delta: per-axis target mean при completion. Default
        {valence: 0.65, agency: 0.65}.
    v / u / interest / contours: Power vector (Phase 3e) — volume,
        uncertainty, motivation, and where the cost lands (phys/affect/
        cogload). Defaults seed a midrange estimate; the static per-contour
        cost is `process/task_power.estimate_task_cost`.
    kind: "oneshot" (default — closes via complete/miss) | "recurring"
        (привычка — instances accumulate, stays active) | "constraint"
        (граница — violations accumulate, stays active).
    schedule: free-form cadence label for recurring (e.g. «daily»,
        «3×/week»). Display + future scheduling hook.
    polarity: "avoid" | "prefer" for constraint — semantic of the boundary.
    category: work / health / social / learning / food (or custom).
    origin: "user" (default) — user-set goal. "substrate" — baddle's own
        self-set goal (recovery / curiosity arc), surfaced in its own UI
        lane, never feeds capacity_pressure (user-state metric).

    Returns: graph node id.
    """
    if kind not in GOAL_KINDS:
        kind = "oneshot"
    if origin not in (ORIGIN_USER, ORIGIN_SUBSTRATE):
        raise ValueError(f"invalid origin: {origin!r}")
    extras: dict[str, Any] = {
        "status": "active",
        "kind": kind,
        "origin": origin,
        "deadline_ts": deadline_ts,
        "completion_delta": completion_delta or dict(DEFAULT_COMPLETION_DELTA),
        "done_ts": None,
        "missed_ts": None,
        "V": float(v),
        "U": float(u),
        "interest": float(interest),
        "contours": normalize_contours(contours),
        "category": category,
    }
    # Kind-specific fields.
    if kind == "recurring":
        extras["schedule"] = schedule
        extras["instance_count"] = 0
        extras["last_instance_ts"] = None
    elif kind == "constraint":
        extras["polarity"] = polarity or "avoid"
        extras["violation_count"] = 0
        extras["last_violation_ts"] = None
    gid = graph.add_node(text, node_type="goal", topic="goal", extras=extras)
    # Seed the open-loop charge on the NODE's Beta (the loop's resolution belief
    # lives here now — the old extras-Beta dup is gone). Frontier (alpha, beta)
    # = max variance until a terminal outcome resolves it.
    node = graph.get_node(gid)
    if node is not None:
        node.alpha, node.beta = float(alpha), float(beta)
        node.confidence = round(node.alpha / (node.alpha + node.beta), 3)
    return gid


def list_goals(
    graph: ActionGraph,
    status: str | None = None,
    limit: int | None = None,
    kind: str | None = None,
    origin: str | None = None,
) -> list[Node]:
    """Filtered live goal nodes. status ∈ {active, done, missed} or None=all.
    kind ∈ {oneshot, recurring, constraint} or None=all (back-compat: nodes
    без kind treated as oneshot). origin ∈ {user, substrate} or None=all
    (back-compat: nodes без origin treated as user)."""
    out: list[Node] = []
    for n in graph.nodes:
        if n.type != "goal" or n.scope != "graph":
            continue
        if status is not None and n.extras.get("status") != status:
            continue
        if kind is not None and n.extras.get("kind", "oneshot") != kind:
            continue
        if origin is not None and n.extras.get("origin", ORIGIN_USER) != origin:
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
    rpe = 1.0 - goal_belief(n)["mean"]   # completion surprise vs the prior belief
    n.extras["outcome_rpe"] = rpe        # recorded fact — felt/diary read it
    # Close the loop — a decisive resolution settles the node Beta toward success
    # (variance ↓ → Zeigarnik discharge: it stops pulling reactivation). Same
    # primitive a thought uses on convergence.
    graph.bayes_update(goal_id, supports=True, strength=LOOP_CLOSE_STRENGTH)
    n.extras["status"] = "done"
    n.extras["done_ts"] = _now_iso()
    # Phase 3e — record the realized per-contour Power cost. Observable
    # outcome signal preserved (used by future goals.history projection
    # for long-tail task carry-over; focus_residue scalar retired
    # 2026-05-18 — see core/state_metrics.py).
    n.extras["realized_cost"] = estimate_task_cost(n)
    _apply_substrate_delta(
        substrate, n.extras.get("completion_delta") or {}, rpe=rpe,
    )
    # Layer 4 — outcome-attributed Hebbian (skip if state не provided —
    # legacy callers / tests without runtime context still work).
    apply_outcome_hebbian(substrate, state)
    return True


def record_instance(
    graph: ActionGraph,
    goal_id: int,
    substrate: Any = None,
    state: Any = None,
) -> bool:
    """Recurring goal — record one kept instance («сделал привычку сегодня»).

    Increments instance_count, stays active (recurring never auto-closes).
    Positive substrate delta + Layer 4 outcome Hebbian — same «this worked»
    reinforcement as oneshot completion. Habit consistency lifts mood
    through existing primitives, no magic numbers.

    Returns False if goal not found / not recurring / terminal.
    """
    n = _get_goal(graph, goal_id)
    if n is None or n.extras.get("status") != "active":
        return False
    if n.extras.get("kind") != "recurring":
        return False
    rpe = 1.0 - goal_belief(n)["mean"]   # habit kept (outcome 1) vs the prior
    n.extras["outcome_rpe"] = rpe
    n.extras["instance_count"] = int(n.extras.get("instance_count", 0)) + 1
    n.extras["last_instance_ts"] = _now_iso()
    # Timestamp log (epoch) — capped history so adherence can read «this week
    # vs prev» (instance_count alone is a lifetime total, last_ts only the most
    # recent — neither shows the weekly rhythm).
    import time as _t
    _ilog = n.extras.setdefault("instance_log", [])
    _ilog.append(round(_t.time(), 1))
    n.extras["instance_log"] = _ilog[-90:]
    # +1 incremental — a habit kept is ONE observation toward «user follows
    # through»; the recurring loop stays active, so it stays mildly charged
    # (a young habit nags more than an established one — variance falls as
    # instances accumulate). Not a terminal close.
    graph.bayes_update(goal_id, supports=True, strength=1.0)
    _apply_substrate_delta(
        substrate, n.extras.get("completion_delta") or {}, rpe=rpe,
    )
    apply_outcome_hebbian(substrate, state)
    return True


def record_violation(
    graph: ActionGraph,
    goal_id: int,
    substrate: Any = None,
) -> bool:
    """Constraint goal — record one violation («нарушил границу»).

    Increments violation_count, stays active (constraint persists).
    Negative substrate delta (inverted completion_delta) — violation lays
    the outcome-recognition kernel at the «missed» end (capacity affect-
    pressure reads it), same PE signal as a missed oneshot. No magic numbers.

    Returns False if goal not found / not constraint / terminal.
    """
    n = _get_goal(graph, goal_id)
    if n is None or n.extras.get("status") != "active":
        return False
    if n.extras.get("kind") != "constraint":
        return False
    rpe = -goal_belief(n)["mean"]   # violation = failure (outcome 0) vs «boundary held»
    n.extras["outcome_rpe"] = rpe
    n.extras["violation_count"] = int(n.extras.get("violation_count", 0)) + 1
    n.extras["last_violation_ts"] = _now_iso()
    # Timestamp log (epoch) — capped history for weekly adherence (see record_instance).
    import time as _t
    _vlog = n.extras.setdefault("violation_log", [])
    _vlog.append(round(_t.time(), 1))
    n.extras["violation_log"] = _vlog[-90:]
    # +1 incremental — a violation is ONE observation against «boundary held»;
    # the constraint loop stays active (it persists), so it stays charged.
    graph.bayes_update(goal_id, supports=False, strength=1.0)
    _apply_substrate_delta(
        substrate, n.extras.get("completion_delta") or {}, rpe=rpe,
    )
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

    Layer 4 outcome-miss disruption (exploration boost — perturb K) wired
    separately at Runtime level — caller intercepts missed_ids от
    check_deadlines / app endpoint + invokes `_fire_outcome_miss_disruption`.

    Returns False if goal not found или already terminal.
    """
    n = _get_goal(graph, goal_id)
    if n is None or n.extras.get("status") != "active":
        return False
    rpe = -goal_belief(n)["mean"]   # miss = failure (outcome 0) vs the prior belief
    n.extras["outcome_rpe"] = rpe
    # A miss closes the loop too — resolved negatively. Settle the node Beta
    # toward failure (variance ↓ → discharge; mean ↓ records the outcome).
    graph.bayes_update(goal_id, supports=False, strength=LOOP_CLOSE_STRENGTH)
    n.extras["status"] = "missed"
    n.extras["missed_ts"] = _now_iso()
    _apply_substrate_delta(
        substrate, n.extras.get("completion_delta") or {}, rpe=rpe,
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
        # Substrate's own goals are resolved solely by maybe_resolve_own_goals
        # (process/self_goals) — keep them out of the user-deadline auto-miss
        # path (which also fires outcome-miss disruption).
        if n.extras.get("origin", ORIGIN_USER) != ORIGIN_USER:
            continue
        # Recurring + constraint never auto-miss — they persist (instances /
        # violations accumulate, no terminal deadline).
        if n.extras.get("kind", "oneshot") != "oneshot":
            continue
        deadline = n.extras.get("deadline_ts")
        if deadline is None or now < float(deadline):
            continue
        if miss_goal(graph, n.id, substrate=substrate):
            missed.append(n.id)
    return missed


# ── Belief inspection ────────────────────────────────────────────────────


def goal_belief(goal_node: Node) -> dict:
    """Resolution belief Mean + 95% CI from the node's Beta(α, β) — one belief,
    two readings: mean = P(positive resolution) for the UI, variance = the
    open-loop Zeigarnik charge for reactivation (`_node_uncertainty`). The old
    extras-Beta dup was the same quantity stored off to the side, dead to
    cognition — folded onto the node."""
    import math
    a = float(goal_node.alpha)
    b = float(goal_node.beta)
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


# Structural coupling gain: a FULL backlog (pressure 1.0) drags valence by this much.
# One constant, like sigma/gamma — not a per-condition magic delta.
GOAL_PRESSURE_GAIN: float = 0.05


def goal_pressure(
    graph: ActionGraph,
    now_ts: float | None = None,
    backlog_full_count: int = 10,
    urgent_window_sec: float = 48 * 3600,
) -> float:
    """Measured backlog LOAD ∈ [0, 1] — the substrate's ONE goal-pressure primitive.

    Each active user goal/task weighs 1.0, plus up to 1.0 MORE as its deadline looms
    (within urgent_window; past-deadline = full extra) — urgency folded into the
    per-goal WEIGHT (a measurement), not a separate mood-delta. Normalised by the
    «full backlog» count.

    Valence couples to this single primitive in the runtime
    (`-GOAL_PRESSURE_GAIN · pressure`), REPLACING the old pile of summed hand-tuned
    drags (backlog −0.04 + deadline −0.02 + completion +0.005). Completion RELIEF now
    emerges for free: finishing work drops the load → mood returns toward baseline (the
    discrete per-completion lift is felt-agency evidence — the runtime wrappers route
    every outcome through `_attribute_task_rpe`; the outcome posterior only REMEMBERS).

    Companion paradigm: the substrate's mood SHIFTS quietly with the load; the UI
    chip-mood reflects it (no «вы выгораете» announcement). Added к VALENCE_BIAS
    (default 0.10) as the ambient valence evidence in the main_loop felt-sense
    update, via substrate.valence_bias_modulation.
    """
    import time as _time
    if graph is None:
        return 0.0
    now = float(now_ts if now_ts is not None else _time.time())

    load = 0.0
    for n in graph.nodes:
        if n.type not in ("goal", "task") or n.scope != "graph":
            continue
        if n.extras.get("status") not in (
            "active", "backlog", "scheduled", "in_progress", "deferred"):
            continue
        if n.extras.get("origin", "user") != "user":  # exclude substrate-origin work
            continue
        weight = 1.0
        dl = n.extras.get("deadline_ts")
        if dl is not None:
            try:
                gap = float(dl) - now
                if gap < urgent_window_sec:
                    # 0 → 1 extra as the deadline nears; past-deadline = full +1.
                    weight += 1.0 - max(0.0, gap) / urgent_window_sec
            except (TypeError, ValueError):
                pass
        load += weight

    return min(1.0, load / max(1, backlog_full_count))


def maybe_end_of_day_satisfaction(
    runtime: Any,
    completed_threshold: int = 3,
    start_hour: int = 21,
    end_hour: int = 24,
) -> bool:
    """End-of-day MARKER — fires once per local day (≥21:00 < 24:00) when enough
    user goals/tasks resolved + the substrate isn't currently frustrated.

    Emits an `end_of_day_satisfaction` event for the evening recap's tone. The mood
    lift itself is NOT bolted on here — it EMERGES from the day's work: each completion
    already fed felt agency (outcome → `_attribute_task_rpe`), and a cleared backlog
    dropped `goal_pressure` (so the drag relaxed). No magic `absorb(0.6)` (was a
    threshold-gated fixed nudge — the anti-pattern). Returns True if the marker fired.
    """
    import datetime as _dt
    if runtime is None:
        return False
    now = _dt.datetime.now()
    if not (start_hour <= now.hour < end_hour):
        return False
    today_iso = now.date().isoformat()
    last_fire = getattr(runtime, "_last_eod_satisfaction_date", None)
    if last_fire == today_iso:
        return False

    # Count today's completions.
    today_start = _dt.datetime.combine(now.date(), _dt.time(0, 0)).timestamp()
    completed_today = 0
    rpe_signal_negative = False
    for n in runtime.graph.nodes:
        if n.type not in ("goal", "task") or n.scope != "graph":
            continue
        if n.extras.get("status") != "done":
            continue
        if n.extras.get("origin", "user") != "user":
            continue
        done_ts = _parse_done_ts(n.extras.get("done_ts"))
        if done_ts is None:
            continue
        if done_ts >= today_start:
            completed_today += 1
    if completed_today < completed_threshold:
        return False

    # Skip if substrate currently very frustrated — wouldn't read as a «good day».
    if getattr(runtime.substrate, "negative_rpe_streak", 0) >= 3:
        rpe_signal_negative = True
    if rpe_signal_negative:
        return False

    # Mark the day (no mood mutation — the lift emerged from the completions).
    runtime._last_eod_satisfaction_date = today_iso
    try:
        runtime._emit_event("end_of_day_satisfaction", {
            "completed_today": completed_today,
            "date": today_iso,
        })
    except Exception:
        pass
    return True


def format_goals_summary_for_prompt(
    graph: ActionGraph,
    now_ts: float | None = None,
    lang: str = "ru",
    max_active: int = 3,
) -> str | None:
    """Compact prompt-friendly summary of substrate's «work context».

    For state_prefix injection — substrate sees its own goal/task arc as
    part of its self-description and lets it ground response tone naturally.
    Companion paradigm: substrate KNOWS, не nags. Output stays metadata,
    не «вы должны».

    Returns None если nothing к surface (no active goals/tasks).
    """
    import time as _time
    if graph is None:
        return None
    now = float(now_ts if now_ts is not None else _time.time())
    ru = lang == "ru"

    active_goals: list = []
    active_tasks: list = []
    nearest_deadline_dt: float | None = None
    nearest_node = None

    for n in graph.nodes:
        if n.scope != "graph":
            continue
        if n.type == "goal" and n.extras.get("status") == "active":
            active_goals.append(n)
            dl = n.extras.get("deadline_ts")
            if dl is not None:
                try:
                    dl_f = float(dl)
                except (TypeError, ValueError):
                    continue
                if dl_f < (nearest_deadline_dt or float("inf")):
                    nearest_deadline_dt = dl_f
                    nearest_node = n
        elif n.type == "task":
            status = n.extras.get("status")
            if status in ("backlog", "scheduled", "in_progress", "deferred"):
                if n.extras.get("origin", "user") == "user":
                    active_tasks.append(n)
                    dl = n.extras.get("deadline_ts")
                    if dl is not None:
                        try:
                            dl_f = float(dl)
                        except (TypeError, ValueError):
                            continue
                        if dl_f < (nearest_deadline_dt or float("inf")):
                            nearest_deadline_dt = dl_f
                            nearest_node = n

    total = len(active_goals) + len(active_tasks)
    if total == 0:
        return None

    parts: list[str] = []
    if ru:
        parts.append(
            f"{total} активн" + ("ая" if total == 1 else "ых")
            + (f" (целей {len(active_goals)}, задач {len(active_tasks)})"
               if active_goals and active_tasks else "")
        )
    else:
        parts.append(
            f"{total} active"
            + (f" ({len(active_goals)} goals, {len(active_tasks)} tasks)"
               if active_goals and active_tasks else "")
        )

    if nearest_deadline_dt is not None and nearest_node is not None:
        dt_sec = nearest_deadline_dt - now
        text = (nearest_node.text or "").strip()[:50]
        if dt_sec < 0:
            label = (
                f"дедлайн «{text}» уже прошёл" if ru
                else f"deadline «{text}» already passed"
            )
        elif dt_sec < 86400:
            hrs = max(1, int(dt_sec / 3600))
            label = (
                f"ближайший дедлайн «{text}» через {hrs}ч" if ru
                else f"nearest deadline «{text}» in {hrs}h"
            )
        else:
            days = max(1, int(dt_sec / 86400))
            label = (
                f"ближайший дедлайн «{text}» через {days}д" if ru
                else f"nearest deadline «{text}» in {days}d"
            )
        parts.append(label)

    # Find а task that's been «going long» — created > 3 days ago, not done.
    if active_tasks:
        long_running = None
        oldest_ts = float("inf")
        for n in active_tasks:
            cts = n.extras.get("created_ts")
            try:
                cts_f = float(cts) if cts is not None else None
            except (TypeError, ValueError):
                cts_f = None
            if cts_f is None:
                continue
            age_days = (now - cts_f) / 86400.0
            if age_days >= 3.0 and cts_f < oldest_ts:
                oldest_ts = cts_f
                long_running = n
        if long_running is not None:
            text = (long_running.text or "").strip()[:50]
            days = int((now - oldest_ts) / 86400.0)
            parts.append(
                f"давно идёт «{text}» ({days}д)" if ru
                else f"long-running «{text}» ({days}d)"
            )

    return " · ".join(parts)


def format_absence_delta_for_prompt(
    graph: ActionGraph,
    last_user_ts: float | None,
    now_ts: float | None = None,
    lang: str = "ru",
    min_absence_seconds: float = 6 * 3600,
) -> str | None:
    """Welcome-back delta — что произошло since user's last activity.

    Returns one-line summary («тебя не было 8ч · закрыто 2, ждут 3») when
    absence ≥ threshold, else None. Substrate gets to see this в its own
    state and responds naturally — не proactive ping.
    """
    import time as _time
    if last_user_ts is None or last_user_ts <= 0:
        return None
    now = float(now_ts if now_ts is not None else _time.time())
    delta_sec = now - float(last_user_ts)
    if delta_sec < min_absence_seconds:
        return None
    ru = lang == "ru"

    # Count completions / abandons / misses since last_user_ts.
    completed_after = 0
    abandoned_after = 0
    pending_active = 0
    for n in graph.nodes:
        if n.scope != "graph":
            continue
        if n.type not in ("goal", "task"):
            continue
        status = n.extras.get("status")
        if status == "done":
            done_iso = n.extras.get("done_ts")
            done_ts = _parse_done_ts(done_iso)
            if done_ts is not None and done_ts >= last_user_ts:
                completed_after += 1
        elif status in ("abandoned", "missed"):
            ab_iso = n.extras.get("abandoned_ts") or n.extras.get("missed_ts")
            ab_ts = _parse_done_ts(ab_iso)
            if ab_ts is not None and ab_ts >= last_user_ts:
                abandoned_after += 1
        elif status in ("active", "backlog", "scheduled", "in_progress", "deferred"):
            pending_active += 1

    if delta_sec < 24 * 3600:
        hrs = int(delta_sec / 3600)
        absence_label = f"тебя не было {hrs}ч" if ru else f"away for {hrs}h"
    else:
        days = int(delta_sec / 86400)
        absence_label = f"тебя не было {days}д" if ru else f"away for {days}d"

    parts = [absence_label]
    if completed_after:
        parts.append(
            f"закрыто {completed_after}" if ru else f"closed {completed_after}"
        )
    if abandoned_after:
        parts.append(
            f"отпало {abandoned_after}" if ru else f"dropped {abandoned_after}"
        )
    if pending_active:
        parts.append(
            f"ждут {pending_active}" if ru else f"pending {pending_active}"
        )
    return " · ".join(parts)


def goals_carry_over(
    graph: ActionGraph,
    now_ts: float,
    half_life_seconds: float = 14400.0,
    contour: str = "cogload",
) -> float:
    """Time-weighted sum of recently-completed work's contour cost.

    Replaces retired focus_residue scalar (`aa82d83`, 2026-05-18). Pure
    projection over the graph's `realized_cost` records — substrate's
    «cognitive carry» derives от actual completed work history, not от
    stored scalar bumped per event.

    For each completed goal/task node (status=done) within ~5 half-lives:
        Δt     = now_ts − parse(done_ts)
        weight = exp(−Δt / half_life_seconds)
        contribution = realized_cost[contour] × weight

    Returns the sum, clamped к [0, 1].

    Default half-life 4h: «work completed 4h ago contributes half its
    cost к carry-over». Substrate's «cognitive day» natural window.
    Default contour = cogload (replaces focus_residue's role); the gate
    is per-contour so phys/affect carry-over можно read separately.

    Wired into Runtime._capacity_pressure as а floor for cogload — once
    goals/tasks accumulate completion history, the contour reads carry-
    over even between LLM calls.
    """
    import math
    if graph is None or now_ts is None:
        return 0.0
    if half_life_seconds <= 0:
        return 0.0
    half_life = float(half_life_seconds)
    # Decay rate такой что Δt = half_life → weight = 0.5 exactly.
    decay_rate = math.log(2.0) / half_life
    # Cutoff at 5 half-lives (weight ≈ 0.031) — older drops below noise floor.
    cutoff_ts = float(now_ts) - 5.0 * half_life
    total = 0.0
    for n in graph.nodes:
        if n.type not in ("goal", "task") or n.scope != "graph":
            continue
        if n.extras.get("status") != "done":
            continue
        cost = n.extras.get("realized_cost")
        if not isinstance(cost, dict):
            continue
        try:
            contrib = float(cost.get(contour, 0.0))
        except (TypeError, ValueError):
            continue
        if contrib <= 0.0:
            continue
        # done_ts could be ISO string (goals, tasks) or numeric.
        raw_ts = n.extras.get("done_ts")
        done_ts = _parse_done_ts(raw_ts)
        if done_ts is None or done_ts < cutoff_ts:
            continue
        dt = float(now_ts) - done_ts
        if dt < 0:
            dt = 0.0
        try:
            weight = math.exp(-dt * decay_rate)
        except (OverflowError, ValueError):
            weight = 0.0
        total += contrib * weight
    return max(0.0, min(1.0, total))


def _parse_done_ts(raw: Any) -> float | None:
    """Coerce done_ts (ISO string OR numeric) → unix ts. None on parse fail."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        try:
            return float(raw)
        except (TypeError, ValueError):
            return None
    if isinstance(raw, str):
        try:
            return _dt.datetime.fromisoformat(raw).timestamp()
        except ValueError:
            try:
                return float(raw)
            except (TypeError, ValueError):
                return None
    return None


def maybe_check_deadlines(rt: "Any") -> None:  # noqa: F821
    """Per-tick goal-deadline hook (extracted 2026-05-15 per logic
    audit finding A).

    Interval-gated `check_deadlines` call. Auto-misses expired active
    goals + lays the negative outcome-recognition kernels (PE feedback).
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
            # Auto-miss is an outcome too — feed the felt agency channel
            # (same evidence path as wrapper-resolved outcomes; was felt-
            # silent). `outcome_rpe` = the fact miss_goal recorded.
            node = rt.graph.get_node(mid)
            rpe = node.extras.get("outcome_rpe") if node is not None else None
            if rpe is not None:
                rt.loop._pending_felt_agency = float(rpe)
    except Exception:
        pass
    rt._last_goal_deadline_check_ts = rt.loop.ts
