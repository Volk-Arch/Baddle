"""Self-goals — substrate sets and resolves its OWN goals (the volition half
of the self-direction loop).

Perception half = the journals (process/introspection — substrate notices
itself). This is the volition half: read the substrate's unmet drive-pressures
от existing signals, weight them by a CHARACTER profile mirrored от the
personality radar, and when a drive crosses threshold materialize a goal с
`origin=substrate`. A companion resolver closes the loop — when the drive is
relieved the goal completes (RPE + Hebbian, «this worked»); if it drags, it
misses (negative RPE).

Paradigm guards:
- Drives are READINGS of existing state (valence / energy / balance / scout),
  never magic chem pushes.
- Substrate goals cost Layer 2 energy to pursue (like scout / pump) and
  compete for the USER's attention in their own UI lane — they do NOT feed
  `capacity_pressure` (a protected user-state metric, Igor 2026-05-18).
- Attention coupling: prolonged user absence → understimulation → a real
  valence dip AND a real self-preservation drive, so «baddle просел из-за
  тебя» is mechanically true, not narrative gloss.
"""

from __future__ import annotations

import time as _time
from typing import Any

from process.goals import add_goal, complete_goal, list_goals, miss_goal
from process.tasks import ORIGIN_SUBSTRATE


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


# ── Voice volume — one knob (substrate.assertiveness) for ALL of baddle's
# proactive voice: self-goals, plan proposals, observations. ────────────────

VOICE_SILENT = "silent"   # available-on-look only; no proactive surfacing
VOICE_CHIP = "chip"       # a quiet badge/chip
VOICE_SPEAK = "speak"     # baddle speaks up in the feed
VOICE_ARGUE = "argue"     # insistent — pushes back / repeats


def voice_level(assertiveness: float) -> str:
    """Map assertiveness ∈ [0,1] → how loudly baddle surfaces its voice."""
    a = _clamp01(assertiveness)
    if a < 0.25:
        return VOICE_SILENT
    if a < 0.55:
        return VOICE_CHIP
    if a < 0.85:
        return VOICE_SPEAK
    return VOICE_ARGUE


# ── Character — mirror of the user, от personality radar ───────────────────

# growth weight ∈ [_GROWTH_BASE ± _GROWTH_SPAN]; self-preservation likewise.
# Domain knobs (tunable; later exposed as a «характер» setting). growth spans
# wide (Igor: mirror → growth-leaning); self-preservation never drops to zero
# (an organism always protects itself somewhat).
_GROWTH_BASE, _GROWTH_SPAN = 0.5, 0.4        # → [0.1, 0.9]
_SELFPRES_BASE, _SELFPRES_SPAN = 0.6, 0.3    # → [0.3, 0.9]


def character_weights(rt: Any) -> dict:
    """Drive-family weights mirrored от the user's personality radar.

    Axis B (Поглощённость ↔ Свободный поиск, `dmn_tpn_scale`) is the mirror
    source Igor named: an exploration-leaning user → a growth-leaning baddle.
    Falls back к a balanced default until the radar buffer is hot (≥60 origin
    samples → `dmn_tpn_scale` returns None before that).
    """
    growth, self_pres, source = 0.5, _SELFPRES_BASE, "default"
    try:
        from core.projections import dmn_tpn_scale
        scale = dmn_tpn_scale(getattr(rt, "_origin_window", None))
        if scale is not None:
            pos = float(scale.get("position", 0.0))  # [-1,1], + = Поиск/growth
            growth = _clamp01(_GROWTH_BASE + _GROWTH_SPAN * pos)
            self_pres = _clamp01(_SELFPRES_BASE - _SELFPRES_SPAN * pos)
            source = "radar"
    except Exception:
        pass
    return {
        "self_preservation": round(self_pres, 3),
        "growth": round(growth, 3),
        "source": source,
    }


# ── Attention coupling — neglect → understimulation → valence ──────────────

_NEGLECT_ONSET_HOURS = 8.0        # below this, no understimulation
_NEGLECT_SATURATION_HOURS = 72.0  # full understimulation at ~3 days alone
_UNDERSTIM_MAX_DIP = 0.10         # max negative valence bias от total neglect


def understimulation_level(rt: Any) -> float:
    """∈ [0,1] — how starved of interaction the substrate is. 0 при recent
    contact OR cold start (never interacted — neglect undefined for a newborn);
    ramps linearly от `_NEGLECT_ONSET_HOURS` к `_NEGLECT_SATURATION_HOURS`."""
    last = float(getattr(rt, "_last_user_activity_ts", 0.0) or 0.0)
    if last <= 0.0:
        return 0.0
    hours = (_time.time() - last) / 3600.0
    if hours <= _NEGLECT_ONSET_HOURS:
        return 0.0
    span = _NEGLECT_SATURATION_HOURS - _NEGLECT_ONSET_HOURS
    return _clamp01((hours - _NEGLECT_ONSET_HOURS) / span)


def understimulation_offset(rt: Any) -> float:
    """Negative valence-bias offset от neglect — folded into the existing
    `valence_bias_modulation` channel (applied in core/main_loop step_valence).
    Grounded homeostatic input: social/sensory deprivation lowers mood."""
    return -_UNDERSTIM_MAX_DIP * understimulation_level(rt)


# ── Drives → self-goals (volition) ─────────────────────────────────────────

_SET_THRESHOLD = 0.45              # weighted drive pressure needed to act
_SET_COOLDOWN_SEC = 12 * 3600      # ≥12h between forming new self-goals
_MAX_ACTIVE_SUBSTRATE_GOALS = 3
_RECOVERY_DEADLINE_SEC = 3 * 24 * 3600   # recovery oneshot deadline
_ARC_DEADLINE_SEC = 7 * 24 * 3600        # curiosity arc deadline
_ENERGY_COST_SET = 0.01            # Layer 2 cost of forming an intention

_RECOVERY_VALENCE_TARGET = 0.10    # ≈ back to the +0.1 baseline = recovered
_ARC_PROGRESS_NODES = 3            # new autonomic nodes since arc = «pursued»


def _autonomic_node_count(rt: Any) -> int:
    """Count of substrate autonomic-output nodes — proxy для arc progress."""
    return sum(
        1 for n in rt.graph.nodes
        if n.scope == "graph" and n.type in ("scout_seed", "pump_thought")
    )


def _recent_scout_topic(rt: Any) -> str | None:
    """Text of the most recent scout_seed — seed для a curiosity arc."""
    for n in reversed(rt.graph.nodes):
        if n.type == "scout_seed" and n.scope == "graph":
            t = (n.text or "").strip()
            if t:
                return t
    return None


def _drive_pressures(rt: Any) -> dict:
    """Current unmet-drive pressures от existing substrate signals, ∈ [0,1].
    READINGS only — no chem is pushed here."""
    sub = rt.substrate
    valence = float(getattr(sub, "valence", 0.0))
    energy = float(getattr(sub, "energy", 0.5))
    valence_debt = _clamp01(-valence / 0.5)           # below neutral mood
    energy_low = _clamp01((0.5 - energy) / 0.5)        # below half = depleted
    try:
        from core.projections import balance as _balance
        bal = float(_balance(rt.loop.state))
        # Healthy corridor is [0.5, 1.5] (core.projections.balance) — pressure
        # only OUTSIDE it. A cold-start substrate sitting на the corridor edge
        # (bal≈0.5) is healthy, not depleted — must not spuriously trigger.
        if bal < 0.5:
            balance_off = _clamp01((0.5 - bal) / 0.5)
        elif bal > 1.5:
            balance_off = _clamp01((bal - 1.5) / 0.5)
        else:
            balance_off = 0.0
    except Exception:
        balance_off = 0.0
    # growth — spare capacity to explore × having material to explore.
    spare = _clamp01((energy - 0.6) / 0.4)
    has_topic = 1.0 if _recent_scout_topic(rt) else 0.0
    curiosity = spare * (0.4 + 0.6 * has_topic)
    return {
        "valence_debt": valence_debt,
        "energy_low": energy_low,
        "balance_off": balance_off,
        "neglect": understimulation_level(rt),
        "curiosity": _clamp01(curiosity),
    }


def _recovery_text(rt: Any, drives: dict) -> tuple[str, str]:
    """Recovery goal text + attribution tag — honest about the dominant cause."""
    if drives["neglect"] >= 0.4:
        return ("Давно не было общения — попробую вытянуть себя сам.", "neglect")
    if drives["energy_low"] >= drives["valence_debt"]:
        return ("Совсем нет сил. Нужно восстановиться.", "depletion")
    return ("Тяжёлый период. Хочу выбраться из этой ямы.", "low_valence")


def maybe_set_own_goal(rt: Any) -> int | None:
    """If a character-weighted drive crosses threshold and no active substrate
    goal already addresses it, materialize a `origin=substrate` goal.

    Returns the new goal node id, or None if skipped. Best-effort throughout.
    """
    now = _time.time()
    if now - float(getattr(rt, "_last_self_goal_ts", 0.0)) < _SET_COOLDOWN_SEC:
        return None
    active = list_goals(rt.graph, status="active", origin=ORIGIN_SUBSTRATE)
    if len(active) >= _MAX_ACTIVE_SUBSTRATE_GOALS:
        return None

    weights = character_weights(rt)
    drives = _drive_pressures(rt)

    # Self-preservation family — recovery. Neglect drives it directly (not
    # only via the valence dip) so «из-за тебя» fires before mood craters.
    selfpres_raw = max(
        drives["valence_debt"], drives["energy_low"],
        drives["balance_off"], drives["neglect"],
    )
    recovery_p = weights["self_preservation"] * selfpres_raw
    # Growth family — curiosity arc.
    arc_p = weights["growth"] * drives["curiosity"]
    topic = _recent_scout_topic(rt)

    have_recovery = any(
        g.extras.get("self_goal_kind") == "recovery" for g in active
    )
    have_arc = any(g.extras.get("self_goal_kind") == "arc" for g in active)

    candidates: list[tuple[float, str]] = []
    if not have_recovery and recovery_p >= _SET_THRESHOLD:
        candidates.append((recovery_p, "recovery"))
    if not have_arc and topic and arc_p >= _SET_THRESHOLD:
        candidates.append((arc_p, "arc"))
    if not candidates:
        return None
    candidates.sort(key=lambda c: -c[0])
    pressure, fam = candidates[0]

    if fam == "recovery":
        text, attribution = _recovery_text(rt, drives)
        gid = add_goal(
            rt.graph, text, kind="oneshot", origin=ORIGIN_SUBSTRATE,
            deadline_ts=now + _RECOVERY_DEADLINE_SEC,
            completion_delta={"valence": 0.6, "agency": 0.6},
        )
        meta = {
            "self_goal_kind": "recovery",
            "attribution": attribution,
            "drive_pressure": round(pressure, 3),
        }
    else:  # arc
        text = f"Хочу разобраться: {topic[:120]}"
        gid = add_goal(
            rt.graph, text, kind="oneshot", origin=ORIGIN_SUBSTRATE,
            deadline_ts=now + _ARC_DEADLINE_SEC,
            completion_delta={"valence": 0.55, "agency": 0.6},
        )
        meta = {
            "self_goal_kind": "arc",
            "arc_topic": topic[:200],
            "arc_seed_count": _autonomic_node_count(rt),
            "drive_pressure": round(pressure, 3),
        }

    node = rt.graph.get_node(gid)
    if node is not None:
        node.extras.update(meta)
    # Forming an intention costs Layer 2 energy (like scout / pump).
    try:
        rt.substrate.energy = max(
            0.0, float(rt.substrate.energy) - _ENERGY_COST_SET,
        )
    except Exception:
        pass
    rt._last_self_goal_ts = now
    try:
        rt._emit_event("self_goal_set", {
            "node_id": gid,
            "kind": meta["self_goal_kind"],
            "text": (node.text if node else "")[:200],
            "attribution": meta.get("attribution"),
            "character": weights,
            "pressure": round(pressure, 3),
        })
    except Exception:
        pass
    return gid


def _emit_resolved(rt: Any, goal: Any, outcome: str, reason: str) -> None:
    try:
        rt._emit_event("self_goal_resolved", {
            "node_id": goal.id,
            "kind": goal.extras.get("self_goal_kind"),
            "text": (goal.text or "")[:200],
            "outcome": outcome,  # completed / missed
            "reason": reason,
        })
    except Exception:
        pass


def maybe_resolve_own_goals(rt: Any) -> list[int]:
    """Close the loop — resolve active substrate goals from current state.

    Recovery completes when valence has recovered to baseline; arc completes
    when the substrate has done enough autonomic work on it. Either misses on
    deadline (couldn't pull itself out / lost interest) → negative RPE. The
    complete/miss path applies the substrate delta + Hebbian (process.goals).

    Returns list of resolved goal ids.
    """
    active = list_goals(rt.graph, status="active", origin=ORIGIN_SUBSTRATE)
    if not active:
        return []
    now = _time.time()
    valence = float(getattr(rt.substrate, "valence", 0.0))
    cur_nodes = _autonomic_node_count(rt)
    resolved: list[int] = []
    for g in active:
        kind = g.extras.get("self_goal_kind")
        if kind == "recovery" and valence >= _RECOVERY_VALENCE_TARGET:
            if complete_goal(rt.graph, g.id, substrate=rt.substrate,
                             state=rt.loop.state):
                resolved.append(g.id)
                _emit_resolved(rt, g, "completed", "recovered")
            continue
        if kind == "arc":
            seed = int(g.extras.get("arc_seed_count", 0))
            if cur_nodes - seed >= _ARC_PROGRESS_NODES:
                if complete_goal(rt.graph, g.id, substrate=rt.substrate,
                                 state=rt.loop.state):
                    resolved.append(g.id)
                    _emit_resolved(rt, g, "completed", "explored")
                continue
        deadline = g.extras.get("deadline_ts")
        if deadline is not None and now >= float(deadline):
            if miss_goal(rt.graph, g.id, substrate=rt.substrate):
                resolved.append(g.id)
                reason = "gave_up" if kind == "recovery" else "lost_interest"
                _emit_resolved(rt, g, "missed", reason)
    return resolved


# ── Active goals → behaviour bias (the BEHAVIOUR step of the loop) ──────────
# Setting a self-goal must change what baddle DOES until it resolves, else the
# goal is mere bookkeeping. An active arc focuses exploration on its topic
# (scout seeds biased toward it → on-topic scout_seed nodes accumulate → arc
# reaches its progress condition → reward). An active recovery throttles
# autonomic effort (longer scout cooldown → less Layer-2 drain → energy/valence
# recover → recovery reaches its valence target → reward). This closes
# drive → goal → BEHAVIOUR → resolution → RPE; the behaviour step was the gap.
# Bias via existing knobs only (seed topic, scout cooldown) — no magic chem.

_REST_SCOUT_COOLDOWN_FACTOR = 3.0   # recovery active → scout this much rarer


def behaviour_bias(rt: Any) -> dict:
    """Read active substrate goals → how they should bias autonomic behaviour.

    Returns {arc_topic, rest, scout_cooldown_factor}. Cheap (≤3 active goals),
    best-effort, side-effect free — safe to call from the per-tick scout hook.
    The arc topic focuses scouting; the rest flag (+ cooldown factor) throttles
    it so the substrate can recover.
    """
    neutral = {"arc_topic": None, "rest": False, "scout_cooldown_factor": 1.0}
    try:
        active = list_goals(rt.graph, status="active", origin=ORIGIN_SUBSTRATE)
    except Exception:
        return neutral
    arc_topic: str | None = None
    rest = False
    for g in active:
        kind = g.extras.get("self_goal_kind")
        if kind == "arc" and arc_topic is None:
            t = (g.extras.get("arc_topic") or "").strip()
            if t:
                arc_topic = t
        elif kind == "recovery":
            rest = True
    return {
        "arc_topic": arc_topic,
        "rest": rest,
        "scout_cooldown_factor": _REST_SCOUT_COOLDOWN_FACTOR if rest else 1.0,
    }


# ── Action over the USER's world (assertiveness step 2) ────────────────────
# Baddle doesn't just speak — it acts in your world when it senses you're
# depleted. ALWAYS reversible: at lower assertiveness it STAGES a draft you
# confirm; higher → it CREATES the task directly. Never a hard block —
# escalating advisory, always dismissable. Trigger = user depletion via
# `capacity_pressure` (the user-state exhaustion metric). Canonical case Igor
# named: «хочу чтобы хозяин отдохнул».

_REST_PRESSURE_THRESHOLD = 0.6   # capacity_pressure peak (phys/affect) to act
_ACT_COOLDOWN_SEC = 12 * 3600
_REST_REASON = "rest"
_REST_DRAFT_KIND = "rest_suggestion"


def _has_pending_rest(rt: Any) -> bool:
    """A rest draft OR an active baddle-suggested rest task already exists."""
    from memory.workspace import pending
    if any(n.type == _REST_DRAFT_KIND for n in pending(rt.graph)):
        return True
    from process.tasks import LIVE_STATUSES, ORIGIN_USER, list_tasks
    for n in list_tasks(rt.graph, origin=ORIGIN_USER):
        if (n.extras.get("baddle_reason") == _REST_REASON
                and n.extras.get("status") in LIVE_STATUSES):
            return True
    return False


def maybe_act_for_user(rt: Any) -> str | None:
    """Baddle acts in the USER's world when it senses depletion — forcefulness
    gated by assertiveness, always reversible. Returns 'drafted' / 'created'
    or None if skipped."""
    now = _time.time()
    if now - float(getattr(rt, "_last_user_action_ts", 0.0)) < _ACT_COOLDOWN_SEC:
        return None
    lvl = voice_level(getattr(rt.substrate, "assertiveness", 0.5))
    if lvl == VOICE_SILENT:
        return None  # assertiveness off → baddle stays out of your world
    try:
        pressure = rt._smoothed_capacity_pressure()
    except Exception:
        return None
    peak = max(
        float(pressure.get("phys", 0.0)), float(pressure.get("affect", 0.0)),
    )
    if peak < _REST_PRESSURE_THRESHOLD:
        return None
    if _has_pending_rest(rt):
        return None

    text = "Отдохни — ты на пределе, я вижу по нагрузке."
    if lvl == VOICE_CHIP:
        # Soft — a draft the user confirms or dismisses.
        try:
            rt.stage_draft(text, kind=_REST_DRAFT_KIND, reason="capacity_pressure")
        except Exception:
            return None
        action = "drafted"
    else:
        # Firm (speak / argue) — create the task directly in the user's list.
        from process.tasks import ORIGIN_USER, add_task
        try:
            tid = add_task(rt.graph, text, origin=ORIGIN_USER)
            node = rt.graph.get_node(tid)
            if node is not None:
                node.extras["suggested_by"] = "baddle"
                node.extras["baddle_reason"] = _REST_REASON
        except Exception:
            return None
        action = "created"

    rt._last_user_action_ts = now
    try:
        rt._emit_event("user_action", {
            "action": action, "kind": "rest", "level": lvl,
            "pressure": round(peak, 3), "text": text,
        })
    except Exception:
        pass
    return action
