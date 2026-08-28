"""Tasks — concrete work items between goals + substrate.

A goal is `process.goals` baddle's prediction («user will achieve X by
deadline»); a task is the **concrete work item** carrying enough state
for daily selection (`select_tasks_for_day` — Chunk 2) and substrate
calibration (per-category × bucket posteriors — Chunk 5).

V1 reference: `v1/src/storage/tasks.py` — JSONL append-only events
folded к task state. V2 port stores tasks as `graph.Node(type="task")`:
the graph already IS the persistence layer with phase-stamper attaching
substrate-at-creation to every node (per `docs/paradigm.md` § Unifying
principle move 2). No separate JSONL store — one source of truth.

Power inputs (V/U/interest/contours) reuse `process.task_power` math —
`estimate_task_cost(node)` already operates on a node with those extras.

Lifecycle (6 statuses + touched_today flag):
    backlog → scheduled → in_progress → done
                    ↘                ↘ deferred
                    ↘                ↘ abandoned
    touched_today: in_progress → touch_task → backlog (flag=True)
    midnight cron: reset_touched_flags (Runtime tick gate, daily)

Activity tracking lives in extras (`last_start_ts`/`last_stop_ts`/
`accumulated_seconds`) — no separate activity_log layer. V2's
`core/action_log.py` is for **substrate** episodes (scout, novelty
…), not user-task time tracking. Single segment per active period
suffices — segments accumulate into `accumulated_seconds` on stop.

Multi-goal linking: `extras["parent_goal_ids"]: list[int]` — V1 paттern
(«one task closes recurring + constraint simultaneously»). Goal nodes
are not edited; tasks reference them by id.

Origin: `extras["origin"] ∈ {"user", "substrate"}` (default "user") —
scaffold для Chunk 8 baddle-own tasks. User tasks feed user-state
metrics; substrate tasks stay internal per `docs/paradigm.md`
principle 4.

Substrate hooks (per-category recovery factor / contour distribution
posteriors / overrun calibration / 4F stress attribution) ported в
Chunk 5 — pure data-layer here.
"""

from __future__ import annotations

import datetime as _dt
import time as _time
from difflib import SequenceMatcher
from typing import Any

from core.projections import CAPACITY_CONTOURS
from memory.graph import ActionGraph, Node
from process.task_power import (
    DEFAULT_INTEREST,
    DEFAULT_U,
    DEFAULT_V,
    can_take_task,
    estimate_task_cost,
    normalize_contours,
)
from utils.swallow import swallowed


# ── Statuses ──────────────────────────────────────────────────────────────

STATUS_BACKLOG = "backlog"
STATUS_SCHEDULED = "scheduled"
STATUS_IN_PROGRESS = "in_progress"
STATUS_DONE = "done"
STATUS_DEFERRED = "deferred"
STATUS_ABANDONED = "abandoned"

TASK_STATUSES = (
    STATUS_BACKLOG, STATUS_SCHEDULED, STATUS_IN_PROGRESS,
    STATUS_DONE, STATUS_DEFERRED, STATUS_ABANDONED,
)
TERMINAL_STATUSES = (STATUS_DONE, STATUS_ABANDONED)
LIVE_STATUSES = (
    STATUS_BACKLOG, STATUS_SCHEDULED, STATUS_DEFERRED, STATUS_IN_PROGRESS,
)


# Origin — user (default) vs substrate (baddle-own tasks, Chunk 8 scaffold).
ORIGIN_USER = "user"
ORIGIN_SUBSTRATE = "substrate"


# Recognized categories (V1 anchors — work/health/social/learning/food). Free
# string accepted на add_task; the canonical set drives per-category posterior
# fixtures + default contour priors. Custom strings tolerated — they just
# don't get a category-tuned prior.
CANONICAL_CATEGORIES = ("work", "health", "social", "learning", "food")


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def _today_iso() -> str:
    """Local date YYYY-MM-DD (today) — used for scheduled_for + touch reset."""
    return _dt.date.today().isoformat()


def _clamp01(x: Any) -> float | None:
    """None-tolerant clamp ∈ [0, 1]. Returns None для non-numeric input."""
    if x is None:
        return None
    try:
        return max(0.0, min(1.0, float(x)))
    except (TypeError, ValueError):
        return None


def _coerce_goal_ids(value: Any) -> list[int]:
    """Validate parent_goal_ids → unique int list. Tolerant к single int /
    str-int / mixed list. Invalid input → empty."""
    if value is None or value == "":
        return []
    if isinstance(value, (int, str)):
        value = [value]
    if not isinstance(value, (list, tuple, set)):
        return []
    out: list[int] = []
    seen: set[int] = set()
    for x in value:
        try:
            gid = int(x)
        except (TypeError, ValueError):
            continue
        if gid in seen:
            continue
        seen.add(gid)
        out.append(gid)
    return out


def _get_task(graph: ActionGraph, task_id: int) -> Node | None:
    n = graph.get_node(task_id)
    if n is None or n.type != "task" or n.scope != "graph":
        return None
    return n


# ── Create ───────────────────────────────────────────────────────────────


def add_task(
    graph: ActionGraph,
    text: str,
    category: str | None = None,
    complexity: float | None = None,
    base_minutes: int | None = None,
    deadline_ts: float | None = None,
    parent_goal_ids: list | None = None,
    v: float | None = None,
    u: float | None = None,
    interest: float | None = None,
    contours: dict | None = None,
    origin: str = ORIGIN_USER,
    weekend_ok: bool = False,
) -> int:
    """Register new task node. Returns graph node id.

    Power inputs (v/u/interest/contours) are optional — None preserves «not
    yet estimated» (UI surfaces missing-fields prompt later). When at least
    one Power input is set, defaults fill the rest so `estimate_task_cost`
    works. Caller wanting an explicit «pending estimate» state should pass
    all four as None.

    parent_goal_ids: list of goal node ids the task contributes to (multi-
    goal V1 pattern — one task can close recurring + constraint simultaneously).

    origin: "user" (default) — task is user-facing, feeds user-state metrics
    on complete. "substrate" — baddle-own task, reserved for Chunk 8.
    """
    if not text or not str(text).strip():
        raise ValueError("text required")
    if origin not in (ORIGIN_USER, ORIGIN_SUBSTRATE):
        raise ValueError(f"invalid origin: {origin!r}")

    extras: dict[str, Any] = {
        "status": STATUS_BACKLOG,
        "category": category,
        "complexity": _clamp01(complexity),
        "base_minutes": int(base_minutes) if base_minutes is not None else None,
        "deadline_ts": float(deadline_ts) if deadline_ts is not None else None,
        "parent_goal_ids": _coerce_goal_ids(parent_goal_ids),
        "scheduled_for": None,
        "touched_today": False,
        "created_ts": _time.time(),
        "last_start_ts": None,
        "last_stop_ts": None,
        "accumulated_seconds": 0.0,
        "done_ts": None,
        "deferred_ts": None,
        "abandoned_ts": None,
        "abandon_reason": None,
        "origin": origin,
        "weekend_ok": bool(weekend_ok),
    }

    # Power inputs — only seed when каller passed at least one explicitly,
    # otherwise leave «not yet estimated» (None preserved).
    any_power = any(p is not None for p in (v, u, interest, contours))
    if any_power:
        extras["V"] = float(v) if v is not None else DEFAULT_V
        extras["U"] = float(u) if u is not None else DEFAULT_U
        extras["interest"] = (
            float(interest) if interest is not None else DEFAULT_INTEREST
        )
        extras["contours"] = normalize_contours(contours)

    tid = graph.add_node(
        str(text).strip(), node_type="task", topic="task", extras=extras,
    )
    # An open task is an unresolved loop — seed the node Beta at the frontier
    # (1, 1) = max posterior variance so it holds Zeigarnik reactivation charge
    # like a fresh goal/thought; completion/abandon discharges it (below).
    node = graph.get_node(tid)
    if node is not None:
        node.alpha = node.beta = 1.0
        node.confidence = 0.5
    return tid


# ── Queries ──────────────────────────────────────────────────────────────


def list_tasks(
    graph: ActionGraph,
    status: str | None = None,
    category: str | None = None,
    origin: str | None = None,
    deadline_before_ts: float | None = None,
    limit: int | None = None,
) -> list[Node]:
    """Filtered live task nodes — newest-first.

    status: single status or None=all. category: filter by extras.category.
    origin: filter by extras.origin ("user" / "substrate"). deadline_before_ts:
    keep only tasks с deadline < this ts.
    """
    out: list[Node] = []
    for n in graph.committed_nodes():
        if n.type != "task":
            continue
        if status is not None and n.extras.get("status") != status:
            continue
        if category is not None and n.extras.get("category") != category:
            continue
        if origin is not None and n.extras.get("origin", ORIGIN_USER) != origin:
            continue
        if deadline_before_ts is not None:
            dl = n.extras.get("deadline_ts")
            if dl is None or float(dl) >= float(deadline_before_ts):
                continue
        out.append(n)
    # Newest-first by created_ts (then by id для tie-break).
    out.sort(
        key=lambda n: (n.extras.get("created_ts") or 0.0, n.id),
        reverse=True,
    )
    if limit is not None:
        out = out[:limit]
    return out


def get_task(graph: ActionGraph, task_id: int) -> Node | None:
    return _get_task(graph, task_id)


def find_active_task_fuzzy(
    graph: ActionGraph,
    text: str,
    threshold: float = 0.6,
    statuses: "tuple[str, ...] | None" = None,
) -> int | None:
    """Substring shortcut + SequenceMatcher.ratio fallback — V1 port.

    Returns task node id of best match among `statuses` (default LIVE_STATUSES), or None. Used by
    chat-side auto-link (если user пишет ту же активность что и existing task — линкуем).

    ⊗ КОПИЯ ЭТОГО ПОИСКА ЖИЛА В `activity._find_in_progress` (08-11, `twin_probe` 0.92) и РАСХОДИЛАСЬ:
    в ней не было защиты `len ≥ 4` на substring-совпадении, то есть «ел» или «сон» попадали в любую
    задачу с этими буквами. Сужение статусов было ЕДИНСТВЕННЫМ настоящим различием ⇒ оно стало
    параметром, а поиск — один. Лестница «сперва среди идущих, потом среди всех живых» сохранена.
    """
    needle = (text or "").strip().lower()
    if not needle:
        return None
    allowed = tuple(statuses) if statuses else LIVE_STATUSES
    best_id: int | None = None
    best_score = float(threshold)
    for n in graph.committed_nodes():
        if n.type != "task":
            continue
        if n.extras.get("status") not in allowed:
            continue
        candidate = (n.text or "").strip().lower()
        if not candidate:
            continue
        if len(candidate) >= 4 and candidate in needle:
            return n.id
        if len(needle) >= 4 and needle in candidate:
            return n.id
        score = SequenceMatcher(None, needle, candidate).ratio()
        if score >= best_score:
            best_score = score
            best_id = n.id
    return best_id


# ── State transitions ────────────────────────────────────────────────────


def schedule_task(
    graph: ActionGraph,
    task_id: int,
    for_date: str | None = None,
) -> bool:
    """Move backlog/deferred task → scheduled для for_date (default today).

    Returns False if task missing / terminal.
    """
    n = _get_task(graph, task_id)
    if n is None or n.extras.get("status") in TERMINAL_STATUSES:
        return False
    n.extras["status"] = STATUS_SCHEDULED
    n.extras["scheduled_for"] = for_date or _today_iso()
    return True


def start_task(
    graph: ActionGraph,
    task_id: int,
    now_ts: float | None = None,
) -> bool:
    """Begin a work segment. Sets last_start_ts, status=in_progress.

    Idempotent — calling start on already-running task replaces the segment
    boundary (no double-start protection needed in V2 — graph node is single
    instance, no event log to collide).
    Returns False if task missing / terminal.
    """
    n = _get_task(graph, task_id)
    if n is None or n.extras.get("status") in TERMINAL_STATUSES:
        return False
    n.extras["status"] = STATUS_IN_PROGRESS
    n.extras["last_start_ts"] = float(
        now_ts if now_ts is not None else _time.time(),
    )
    n.extras["last_stop_ts"] = None
    return True


def _close_segment(n: Node, now_ts: float | None = None) -> None:
    """Accumulate elapsed seconds onto task's running total. Called from
    stop/touch/complete/abandon when task was in_progress."""
    start = n.extras.get("last_start_ts")
    if start is None:
        return
    stop = float(now_ts if now_ts is not None else _time.time())
    elapsed = max(0.0, stop - float(start))
    accum = float(n.extras.get("accumulated_seconds") or 0.0)
    n.extras["accumulated_seconds"] = accum + elapsed
    n.extras["last_stop_ts"] = stop
    n.extras["last_start_ts"] = None
    # Working RESOLVES uncertainty — FRONT-LOADED (Igor): early work is ANALYSIS,
    # it cuts the unknown sharply; later work is ROUTINE, it barely moves U, which
    # plateaus. The shape isn't a fixed formula — it emerges from how far in you
    # are: a session's clarifying power = its fraction of the estimate × how much
    # is still un-analysed (1 − progress so far). The user can also move U by hand
    # in edit (a fast analysis → set it «ясно» yourself); auto-decay continues
    # from whatever U currently is.
    u = n.extras.get("U")
    if u is not None:
        base_min = n.extras.get("base_minutes")
        try:
            if base_min:
                base_sec = float(base_min) * 60.0
                prog_before = min(1.0, accum / base_sec)     # done BEFORE this session
                frac = min(1.0, elapsed / base_sec)
            else:
                total = accum + elapsed
                prog_before = (accum / total) if total > 0 else 0.0
                frac = 0.3
            clarify = frac * (1.0 - prog_before)
            n.extras["U"] = round(max(0.05, float(u) * (1.0 - 1.4 * clarify)), 3)
        except (TypeError, ValueError, ZeroDivisionError):
            swallowed()


def stop_task(
    graph: ActionGraph,
    task_id: int,
    now_ts: float | None = None,
) -> bool:
    """Close current work segment + return к backlog (still live).

    No flag change — for «paused» semantics use touch_task. Returns False
    if task missing / terminal / wasn't in_progress.
    """
    n = _get_task(graph, task_id)
    if n is None or n.extras.get("status") != STATUS_IN_PROGRESS:
        return False
    _close_segment(n, now_ts)
    n.extras["status"] = STATUS_BACKLOG
    return True


def touch_task(
    graph: ActionGraph,
    task_id: int,
    now_ts: float | None = None,
) -> bool:
    """In-progress → backlog + touched_today=True (V1 «switch» semantics).

    Switching away или day-end without completing fires touch_task. The flag
    feeds evening-retro list + freezes pattern detection (touched но not
    completed twice = freeze under stress, Chunk 5). last_touched_ts ISO
    pinpoints the moment for timeline reconstruction.
    Returns False if task missing / terminal / not in_progress.
    """
    n = _get_task(graph, task_id)
    if n is None or n.extras.get("status") != STATUS_IN_PROGRESS:
        return False
    _close_segment(n, now_ts)
    n.extras["status"] = STATUS_BACKLOG
    n.extras["touched_today"] = True
    n.extras["last_touched_ts"] = _now_iso()
    return True


def complete_task(
    graph: ActionGraph,
    task_id: int,
    now_ts: float | None = None,
) -> bool:
    """Mark task done. Records realized_cost (per-contour Power vector
    actually emitted) + accumulates final segment if in_progress.

    ⊗⊗ ЗДЕСЬ БЫЛО «substrate/state passed для future substrate hooks», И ОБА ПАРАМЕТРА СНЯТЫ 08-10.
    `state` уже ушёл из сигнатуры, а докстринг обещал его дальше — вызывающий продолжал передавать
    и падал TypeError'ом ДО первой строки тела, то есть ВСЁ завершение задачи не работало. Следом
    переписью мёртвых параметров снят и `substrate`: он принимался «для будущих хуков», которые не
    пришли, не читался ни разу и жил только обещанием. Придёт потребитель — придёт и параметр.
    Здесь происходит РОВНО захват realized_cost. Returns False if task missing / already terminal.
    """
    n = _get_task(graph, task_id)
    if n is None or n.extras.get("status") in TERMINAL_STATUSES:
        return False
    if n.extras.get("status") == STATUS_IN_PROGRESS:
        _close_segment(n, now_ts)
    n.extras["status"] = STATUS_DONE
    n.extras["done_ts"] = _now_iso()
    # Realized cost mirrors goal completion — observable outcome для future
    # goals.history projection (Chunk 4) и per-category posteriors (Chunk 5).
    n.extras["realized_cost"] = estimate_task_cost(n)
    # Close the loop — decisive resolution settles the node Beta (variance ↓ →
    # Zeigarnik discharge: a done task stops pulling reactivation).
    from process.goals import LOOP_CLOSE_STRENGTH
    graph.bayes_update(task_id, supports=True, strength=LOOP_CLOSE_STRENGTH)
    return True


def defer_task(
    graph: ActionGraph,
    task_id: int,
    new_deadline_ts: float | None = None,
    now_ts: float | None = None,
) -> bool:
    """Move task к deferred (paused, не abandoned). Optional new deadline
    overrides existing. Closes segment if in_progress.
    """
    n = _get_task(graph, task_id)
    if n is None or n.extras.get("status") in TERMINAL_STATUSES:
        return False
    if n.extras.get("status") == STATUS_IN_PROGRESS:
        _close_segment(n, now_ts)
    n.extras["status"] = STATUS_DEFERRED
    n.extras["deferred_ts"] = _now_iso()
    if new_deadline_ts is not None:
        n.extras["deadline_ts"] = float(new_deadline_ts)
    return True


def abandon_task(
    graph: ActionGraph,
    task_id: int,
    reason: str | None = None,
    now_ts: float | None = None,
) -> bool:
    """Mark task abandoned (terminal). Closes segment if in_progress.

    substrate passed для future 4F stress attribution (Chunk 5 — abandon
    под R2_Stress dominant = flight pattern). Returns False if missing /
    already terminal.
    """
    n = _get_task(graph, task_id)
    if n is None or n.extras.get("status") in TERMINAL_STATUSES:
        return False
    if n.extras.get("status") == STATUS_IN_PROGRESS:
        _close_segment(n, now_ts)
    n.extras["status"] = STATUS_ABANDONED
    n.extras["abandoned_ts"] = _now_iso()
    if reason:
        n.extras["abandon_reason"] = str(reason)
    # Abandon closes the loop too — resolved negatively. Settle the node Beta
    # (variance ↓ → discharge; mean ↓ records the give-up).
    from process.goals import LOOP_CLOSE_STRENGTH
    graph.bayes_update(task_id, supports=False, strength=LOOP_CLOSE_STRENGTH)
    return True


# ── Updates ──────────────────────────────────────────────────────────────


def set_task_goals(
    graph: ActionGraph,
    task_id: int,
    goal_ids: list,
) -> bool:
    """Replace parent_goal_ids list. Empty list = unlink all. Returns False
    if task missing."""
    n = _get_task(graph, task_id)
    if n is None:
        return False
    n.extras["parent_goal_ids"] = _coerce_goal_ids(goal_ids)
    return True


def update_task_estimates(
    graph: ActionGraph,
    task_id: int,
    v: float | None = None,
    u: float | None = None,
    interest: float | None = None,
    complexity: float | None = None,
    contours: dict | None = None,
    base_minutes: int | None = None,
) -> bool:
    """Post-factum revision Power inputs / complexity / base estimate.

    None preserves existing value (no field touched). Returns True if any
    field actually applied, False if task missing or no valid fields.
    """
    n = _get_task(graph, task_id)
    if n is None:
        return False
    touched = False
    if v is not None:
        cv = _clamp01(v)
        if cv is not None:
            n.extras["V"] = cv
            touched = True
    if u is not None:
        cu = _clamp01(u)
        if cu is not None:
            n.extras["U"] = cu
            touched = True
    if interest is not None:
        ci = _clamp01(interest)
        if ci is not None:
            n.extras["interest"] = ci
            touched = True
    if complexity is not None:
        cc = _clamp01(complexity)
        if cc is not None:
            n.extras["complexity"] = cc
            touched = True
    if contours is not None:
        n.extras["contours"] = normalize_contours(contours)
        touched = True
    if base_minutes is not None:
        try:
            n.extras["base_minutes"] = int(base_minutes)
            touched = True
        except (TypeError, ValueError):
            swallowed()
    return touched


# ── Touch reset (daily cron) ─────────────────────────────────────────────


def reset_touched_flags(graph: ActionGraph) -> int:
    """Clear touched_today on all live tasks. Called midnight-ish via
    Runtime daily-gate. Returns count cleared."""
    cleared = 0
    for n in graph.committed_nodes():
        if n.type != "task":
            continue
        if n.extras.get("touched_today"):
            n.extras["touched_today"] = False
            cleared += 1
    return cleared


# ── Daily selection (V1 select_tasks_for_briefing port) ─────────────────


# Priority buckets — higher = closer to selection front.
_PRIO_DEADLINE_URGENT = 4   # deadline < 48h away
_PRIO_TOUCHED_TODAY = 3     # continued от previous session
_PRIO_DEFERRED = 2          # was paused, eligible again
_PRIO_SCHEDULED = 1         # on today's plan
_PRIO_BACKLOG = 0           # plain

_DEADLINE_URGENT_SEC = 48 * 3600

# Capacity-aware selection — smooth gradient over peak per-contour pressure.
# Same shape as V1 select_tasks_for_briefing: max_complexity drops к 0.3 at
# peak overload, max_count к 0. peak = max(phys, affect, cogload) — defensive
# (any tight contour shrinks the day's plan).
_MAX_COMPLEXITY_FLOOR = 0.3
_MAX_COMPLEXITY_RANGE = 0.7  # 1.0 - floor → headroom
_MAX_COUNT_AT_REST = 4       # 4 tasks pri pressure=0
_MAX_COUNT_CEILING = 10      # safety cap (UI sanity)


def _priority_score(node: Node, now_ts: float) -> int:
    extras = node.extras
    deadline = extras.get("deadline_ts")
    if deadline is not None:
        try:
            if float(deadline) - now_ts < _DEADLINE_URGENT_SEC:
                return _PRIO_DEADLINE_URGENT
        except (TypeError, ValueError):
            swallowed()
    if extras.get("touched_today"):
        return _PRIO_TOUCHED_TODAY
    status = extras.get("status")
    if status == STATUS_DEFERRED:
        return _PRIO_DEFERRED
    if status == STATUS_SCHEDULED:
        return _PRIO_SCHEDULED
    return _PRIO_BACKLOG


# ── Pull — the task's claim on attention, one formula over its OWN data ────
# A continuous [0,1] composed from the task's data: base openness (the
# Zeigarnik node-Beta — an open loop pulls) modulated by deadline urgency,
# interest, volume, and started-ness (Ovsiankina — an interrupted task pulls
# harder to be resumed). A terminal task fades to its settled Beta variance.
# This is the UI's ember + sort-by-pull (a projection, like goal_pressure);
# the substrate's honest Zeigarnik charge is the openness base inside it.
_PULL_W_OPEN = 0.45        # an open loop pulls regardless (Zeigarnik base)
_PULL_W_DEADLINE = 0.25    # closer deadline → harder pull
_PULL_W_INTEREST = 0.15    # motivation
_PULL_W_VOLUME = 0.10      # a big task looms
_PULL_W_STARTED = 0.05     # Ovsiankina — resume the interrupted
_PULL_DEADLINE_WINDOW_SEC = 48 * 3600
_FRONTIER_VAR = 1.0 / 12.0  # Beta(1,1) — a fully-open loop


def _openness(node: Node) -> float:
    """Zeigarnik openness from the node's Beta variance, normalised to [0,1]
    (a fresh open loop ≈ 1, a settled/terminal one ↓)."""
    a = float(getattr(node, "alpha", 1.0))
    b = float(getattr(node, "beta", 1.0))
    t = a + b
    var = (a * b) / ((t * t) * (t + 1.0)) if t > 0 else _FRONTIER_VAR
    return min(1.0, var / _FRONTIER_VAR)


def task_pull(node: Node, now_ts: float) -> float:
    """The task's pull on attention ∈ [0,1] — one formula over its own data."""
    extras = node.extras or {}
    openness = _openness(node)
    if extras.get("status") in TERMINAL_STATUSES:
        return round(openness, 3)          # done/abandoned → fades to settled charge
    urgency = 0.0
    dl = extras.get("deadline_ts")
    if dl is not None:
        try:
            gap = float(dl) - now_ts
            urgency = 1.0 if gap <= 0 else max(0.0, 1.0 - gap / _PULL_DEADLINE_WINDOW_SEC)
        except (TypeError, ValueError):
            urgency = 0.0
    interest = float(extras.get("interest") if extras.get("interest") is not None else 0.5)
    volume = float(extras.get("V") if extras.get("V") is not None else 0.5)
    started = 1.0 if float(extras.get("accumulated_seconds") or 0.0) > 0.0 else 0.0
    pull = (_PULL_W_OPEN * openness
            + _PULL_W_DEADLINE * urgency
            + _PULL_W_INTEREST * interest
            + _PULL_W_VOLUME * volume
            + _PULL_W_STARTED * started)
    return round(min(1.0, pull), 3)


def list_backlog_for_day(
    graph: ActionGraph,
    target_date: str | None = None,
    now_ts: float | None = None,
    origin: str | None = ORIGIN_USER,
) -> list[Node]:
    """Priority-sorted live tasks eligible для today's selection.

    Includes statuses ∈ LIVE_STATUSES, excluding tasks scheduled на other
    date (unless touched_today — was returned k current day after a switch).
    Sort: priority desc → deadline asc → created_ts asc.

    origin defaults к user (substrate's own tasks selected by separate
    Chunk 8 path).
    """
    target = target_date or _today_iso()
    now = float(now_ts if now_ts is not None else _time.time())

    candidates: list[Node] = []
    for n in graph.committed_nodes():
        if n.type != "task":
            continue
        if n.extras.get("status") not in LIVE_STATUSES:
            continue
        if origin is not None and n.extras.get("origin", ORIGIN_USER) != origin:
            continue
        # Scheduled for other date — exclude unless touched_today (returned
        # к current day after switch / day_end).
        sf = n.extras.get("scheduled_for")
        if sf and sf != target and not n.extras.get("touched_today"):
            continue
        candidates.append(n)

    candidates.sort(
        key=lambda n: (
            -_priority_score(n, now),
            float(n.extras.get("deadline_ts") or 1e18),
            float(n.extras.get("created_ts") or 0.0),
        ),
    )
    return candidates


def _peak_pressure(capacity_pressure: dict[str, float]) -> float:
    """Max per-contour pressure ∈ [0, 1]. Defensive — any tight contour
    drives the gradient."""
    if not capacity_pressure:
        return 0.0
    return max(
        max(0.0, min(1.0, float(capacity_pressure.get(c, 0.0))))
        for c in CAPACITY_CONTOURS
    )


def select_tasks_for_day(
    graph: ActionGraph,
    capacity_pressure: dict[str, float],
    headroom_factor: float = 1.0,
    max_count: int | None = None,
    target_date: str | None = None,
    now_ts: float | None = None,
    complexity_bias: dict[str, float] | None = None,
    origin: str | None = ORIGIN_USER,
) -> list[Node]:
    """Capacity-aware daily selection — V1 select_tasks_for_briefing port.

    Smooth gradient (no zone-based bucket switching):
      max_complexity = 1.0 - 0.7 × peak_pressure   (0.0 → 1.0; 1.0 → 0.3)
      derived_count  = round(4 × (1 − peak_pressure))   (0.0 → 4; 1.0 → 0)

    Three filters в order:
      1. Bias-adjusted complexity ≤ max_complexity (None → 0.5 default).
         complexity_bias map (per-category multiplier) is Chunk 5 surface;
         missing entry = 1.0 (no bias).
      2. Vector cost filter — `can_take_task(cost, pressure, headroom_factor)`
         drops tasks whose cost exceeds any contour's headroom. Defensive
         substrate chem states shrink the factor via capacity_policy.
      3. Category diversification — one of each category first, then fill
         by priority. Tasks без category share the "_none" slot.

    capacity_pressure: per-contour dict from `core.projections.capacity_pressure`.
    headroom_factor: ∈ [0, 1] continuous substrate gate — от
        `capacity_policy.get_policy(state)["headroom_factor"]`.
    max_count: override gradient cap (still bounded by _MAX_COUNT_CEILING).
    """
    peak = _peak_pressure(capacity_pressure)
    derived_max_complexity = max(
        _MAX_COMPLEXITY_FLOOR,
        1.0 - _MAX_COMPLEXITY_RANGE * peak,
    )
    derived_count = max(0, int(round(_MAX_COUNT_AT_REST * (1.0 - peak))))
    cap = max_count if max_count is not None else derived_count
    cap = max(0, min(int(cap), _MAX_COUNT_CEILING))
    if cap == 0:
        return []

    candidates = list_backlog_for_day(
        graph, target_date=target_date, now_ts=now_ts, origin=origin,
    )
    bias = complexity_bias or {}

    def _adjusted_complexity(n: Node) -> float:
        raw = n.extras.get("complexity")
        c = 0.5 if raw is None else float(raw)
        b = float(bias.get(n.extras.get("category") or "", 1.0))
        return max(0.0, min(1.0, c * b))

    # 1. Complexity gate.
    filtered = [
        n for n in candidates
        if _adjusted_complexity(n) <= derived_max_complexity
    ]

    # 2. Vector cost gate — skip tasks без Power inputs (haven't been estimated)
    # so they don't auto-drop. Once estimated, can_take_task does its thing.
    def _within_capacity(n: Node) -> bool:
        if "V" not in n.extras:
            return True  # not-yet-estimated — let UI flow handle later
        cost = estimate_task_cost(n)
        ok, _blocking = can_take_task(cost, capacity_pressure, headroom_factor)
        return ok

    filtered = [n for n in filtered if _within_capacity(n)]

    # 3. Category diversification — one of each first, then fill by priority.
    seen: set[str] = set()
    head: list[Node] = []
    tail: list[Node] = []
    for n in filtered:
        cat = n.extras.get("category") or "_none"
        if cat not in seen:
            head.append(n)
            seen.add(cat)
        else:
            tail.append(n)
    return (head + tail)[:cap]


# ── Day planning blocks (Chunk 11) ──────────────────────────────────────


# Time-of-day blocks — substrate's circadian rhythm divides the day into
# 3 windows. Boundaries match docs/substrate-autonomous-life.md Layer 1
# circadian baseline curve (morning peak ~9-12, afternoon dip ~12-15,
# evening second peak then taper).
DAY_BLOCKS = (
    ("morning", "утро",  9,  12, "cogload"),  # peak focus hours
    ("midday",  "день",  12, 17, "phys"),     # mixed; phys/social slots
    ("evening", "вечер", 17, 22, "affect"),   # taper; social/affect slots
)


def _preferred_contour(task: Node) -> str:
    """Dominant contour of а task — max-weight axis от estimate_task_cost.
    Returns "phys" | "affect" | "cogload" | "mixed" (when no clear lean)."""
    if "V" not in task.extras:
        return "mixed"
    try:
        cost = estimate_task_cost(task)
    except Exception:
        return "mixed"
    items = [(c, float(cost.get(c, 0.0))) for c in ("phys", "affect", "cogload")]
    items.sort(key=lambda x: -x[1])
    top, top_val = items[0]
    _second, second_val = items[1]
    if top_val <= 0:
        return "mixed"
    # «Clear» dominance when top is ≥ 1.4× second.
    if top_val >= 1.4 * second_val:
        return top
    return "mixed"


def plan_day_blocks(
    graph: ActionGraph,
    capacity_pressure: dict[str, float],
    headroom_factor: float = 1.0,
    target_date: str | None = None,
    now_ts: float | None = None,
    complexity_bias: dict[str, float] | None = None,
    origin: str | None = ORIGIN_USER,
) -> dict:
    """Distribute today's selection across morning / midday / evening blocks
    by preferred contour. Composes `select_tasks_for_day` (which already
    applies capacity gate + diversification) and re-routes к blocks.

    Each block receives:
      - name + label_ru + hour range
      - preferred_contour anchor (cogload/phys/affect)
      - tasks list — sorted by priority within
      - count

    Tasks с «mixed» contour fall into midday by default. Returns:
      {blocks: [{name, label_ru, hour_range, preferred_contour, tasks}, ...],
       unassigned_count: int, total_selected: int}
    """
    selected = select_tasks_for_day(
        graph, capacity_pressure, headroom_factor=headroom_factor,
        max_count=None,  # use natural gradient
        target_date=target_date, now_ts=now_ts,
        complexity_bias=complexity_bias, origin=origin,
    )

    blocks_by_contour: dict[str, list[Node]] = {
        "cogload": [], "phys": [], "affect": [],
    }
    mixed: list[Node] = []
    for n in selected:
        pref = _preferred_contour(n)
        if pref in blocks_by_contour:
            blocks_by_contour[pref].append(n)
        else:
            mixed.append(n)

    # Distribute mixed evenly — round-robin к smallest bucket.
    for n in mixed:
        smallest = min(blocks_by_contour, key=lambda k: len(blocks_by_contour[k]))
        blocks_by_contour[smallest].append(n)

    out_blocks = []
    for name, label_ru, h_start, h_end, contour_anchor in DAY_BLOCKS:
        tasks = blocks_by_contour.get(contour_anchor, [])
        out_blocks.append({
            "name": name,
            "label_ru": label_ru,
            "hour_range": [h_start, h_end],
            "preferred_contour": contour_anchor,
            "tasks": tasks,
            "count": len(tasks),
        })
    return {
        "blocks": out_blocks,
        "total_selected": len(selected),
    }


# ── Per-category recovery projection (Chunk 5a) ─────────────────────────


def category_recovery_load(
    graph: ActionGraph,
    now_ts: float,
    half_life_seconds: float = 14400.0,
    origin: str | None = ORIGIN_USER,
) -> dict[str, float]:
    """Per-category time-decayed completion load.

    Pure projection over completed task nodes — sums each by exponential
    decay weight (half-life math same as `process.goals.goals_carry_over`):
        weight = exp(−Δt × ln(2) / half_life_seconds)
    Returns `{category: Σ weights}`. Tasks без category → key "_none".

    Substrate's «уже делал это» memory. High load on а category means
    recent activity → wire into `complexity_bias` of `select_tasks_for_day`
    as `1.0 + load` → heavily-worked categories get cut by daily
    complexity gate first. Pure function — same paradigm shape as
    `goals_carry_over` (graph-as-source-of-truth, no stored counter).

    origin defaults user; None counts all origins (including substrate-
    own tasks once they land — Chunk 8 frontier).
    """
    import math
    from process.goals import _parse_done_ts
    if graph is None or now_ts is None or half_life_seconds <= 0:
        return {}
    half_life = float(half_life_seconds)
    decay_rate = math.log(2.0) / half_life
    cutoff_ts = float(now_ts) - 5.0 * half_life
    out: dict[str, float] = {}
    for n in graph.committed_nodes():
        if n.type != "task":
            continue
        if n.extras.get("status") != STATUS_DONE:
            continue
        if origin is not None and n.extras.get("origin", ORIGIN_USER) != origin:
            continue
        done_ts = _parse_done_ts(n.extras.get("done_ts"))
        if done_ts is None or done_ts < cutoff_ts:
            continue
        dt = max(0.0, float(now_ts) - done_ts)
        try:
            weight = math.exp(-dt * decay_rate)
        except (OverflowError, ValueError):
            weight = 0.0
        if weight <= 0.0:
            continue
        cat = n.extras.get("category") or "_none"
        out[cat] = out.get(cat, 0.0) + weight
    return out


# ── Stats ────────────────────────────────────────────────────────────────


def task_stats(
    graph: ActionGraph,
    origin: str | None = ORIGIN_USER,
) -> dict[str, Any]:
    """Aggregate counts by status + completion rate.

    origin=None → all tasks. Default filters к user tasks (substrate stats
    surfaced separately per paradigm principle 4).
    """
    by_status: dict[str, int] = {s: 0 for s in TASK_STATUSES}
    total = 0
    touched = 0
    for n in graph.committed_nodes():
        if n.type != "task":
            continue
        if origin is not None and n.extras.get("origin", ORIGIN_USER) != origin:
            continue
        total += 1
        s = n.extras.get("status", STATUS_BACKLOG)
        by_status[s] = by_status.get(s, 0) + 1
        if n.extras.get("touched_today"):
            touched += 1
    done = by_status.get(STATUS_DONE, 0)
    abandoned = by_status.get(STATUS_ABANDONED, 0)
    settled = done + abandoned
    return {
        "total": total,
        "by_status": by_status,
        "completion_rate": round(done / settled, 3) if settled else 0.0,
        "touched_today_count": touched,
    }
