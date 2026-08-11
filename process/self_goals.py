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

from core.diffusion_dynamics import VALENCE_BIAS
from process.goals import add_goal, complete_goal, list_goals, miss_goal
from process.tasks import ORIGIN_SUBSTRATE
from utils.swallow import swallowed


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
        swallowed()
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
    `valence_bias_modulation` channel (ambient valence evidence in the
    core/main_loop felt-sense update). Grounded homeostatic input:
    social/sensory deprivation lowers mood."""
    return -_UNDERSTIM_MAX_DIP * understimulation_level(rt)


# ── Drives → self-goals (volition) ─────────────────────────────────────────
# Drives are unit-free tail-pressures ∈ [0,1] = "how far into MY own bad tail is
# this reading". They self-normalize against the substrate's history
# (`_drive_history`), so there are no fixed magic scales — only a newborn prior
# (used until the history is hot) and explicit temperament knobs. set ↔ resolve
# are mirror images: a goal forms when its drive is high, closes when it relaxes.

# Scale anchors — the substrate's OWN coordinate system, not magic. Valence
# rests at VALENCE_BIAS (imported, single source); energy midpoint is
# _ENERGY_NEUTRAL. The *_PRIOR_SPAN are newborn priors — the cold-start scale
# used only until the substrate has lived enough to know its own variability.
_ENERGY_NEUTRAL = 0.5
_PRIOR_VALENCE_SPAN = 0.5
_PRIOR_ENERGY_SPAN = 0.5
_DRIVE_MIN_SAMPLES = 60            # history this long → trust self-normalization
_DRIVE_FULL_SIGMA = 2.0           # this many σ into your tail = full pressure (1.0)
_CURIOSITY_TOPIC_GAIN = 0.6       # how much a concrete topic lifts curiosity

# Temperament / pacing — EXPLICIT character knobs (the future «характер»
# surface), acting on self-normalized drives. Boldness/pace, not scale magic.
_ACT_PRESSURE = 0.45              # boldness — act when a drive reaches this
                                  # fraction of your own bad-tail
_ACT_PREDICTED_BAD = -0.30        # active inference — hold back if past similar acts
                                  # reliably went badly (predicted outcome_rpe below this)
_DRIVE_RELIEVED = 0.15           # drive pressure back below this = recovered
_SET_COOLDOWN_SEC = 12 * 3600     # ≥12h between forming new self-goals
_MAX_ACTIVE_SUBSTRATE_GOALS = 3
_RECOVERY_DEADLINE_SEC = 3 * 24 * 3600   # recovery oneshot deadline
_ARC_DEADLINE_SEC = 7 * 24 * 3600        # curiosity arc deadline
# A self-willed ride/listen ENDS NATURALLY — when the substrate is tired (energy fell below its norm) or
# the impulse is spent (the spare capacity / curiosity that fueled it relaxed), not on a fixed clock. These
# are only the bounds: a MIN so it's a ride, not a twitch, and a long MAX safety cap so it can't run forever
# if the state never says «enough» (a genuinely energized substrate simply rides longer — that's natural).
_RIDE_MIN_S = 25.0                       # a ride lasts at least this before it can end itself
_RIDE_MAX_S = 900.0                      # safety backstop (15 min) — the FreeRun's own duration cap
_RIDE_DEADLINE_SEC = 3600                # a ride whose session never closes in 1h = missed
_RADIO_MAX_S = 900.0                     # same backstop for a self-willed listen
_ENERGY_COST_SET = 0.01            # Layer 2 cost of forming an intention
_ARC_PROGRESS_NODES = 3            # on-topic autonomic nodes since arc = «pursued»

# attribution (why a recovery was set) → which drive must relax to resolve it.
_ATTRIBUTION_DRIVE = {
    "depletion": "energy_low",
    "neglect": "neglect",
    "low_valence": "valence_debt",
}


def _tail_pressure(value: float, samples, anchor: float, prior_span: float,
                   below: bool = True) -> float:
    """How far into a tail `value` sits vs its norm, as a pressure ∈ [0,1].

    `below=True` → pressure when value is LOW (distress: valence/energy);
    `below=False` → pressure when value is HIGH (spare capacity = energy above
    your norm). Hot (≥ `_DRIVE_MIN_SAMPLES`): how many σ past the substrate's own
    mean, saturating at `_DRIVE_FULL_SIGMA` σ — self-calibrated, no fixed scale.
    Cold start: a newborn prior over `prior_span` from `anchor`.

    ⊙ EXCEPT for the ABOVE-tail, which on a cold start is ZERO — not the prior.
    A SURPLUS is by definition relative: «energy above MY norm». A substrate with no history HAS no
    norm, so it cannot have a surplus — it was simply born full. Reading a full tank as «above my
    norm» gave a newborn maximum spare capacity on its very first tick, and it went straight for a
    drive (Igor observed exactly this on a clean start, 2026-07-14: «он на чистом запуске сразу рвётся
    гонять»). A DEFICIT can still be judged absolutely — an empty tank is bad however young you are —
    which is why only this side changes.

    Same class of error as the ones this session already found in hearing: with no distribution to
    speak against, «I don't know» must not be reported as an extreme."""
    sign = 1.0 if below else -1.0
    if samples and len(samples) >= _DRIVE_MIN_SAMPLES:
        mean = sum(samples) / len(samples)
        std = (sum((s - mean) ** 2 for s in samples) / len(samples)) ** 0.5
        if std > 1e-9:
            return _clamp01(sign * (mean - value) / (_DRIVE_FULL_SIGMA * std))
        return _clamp01(sign * (mean - value) / prior_span)
    if not below:
        return 0.0                     # no norm yet → no surplus yet (a newborn isn't bored)
    return _clamp01(sign * (anchor - value) / prior_span)


def _autonomic_node_count(rt: Any) -> int:
    """Count of substrate autonomic-output nodes — proxy for arc progress."""
    return sum(
        1 for n in rt.graph.committed_nodes()
        if n.type in ("scout_seed", "pump_thought")
    )


def _arc_progress_count(rt: Any, topic: str) -> int:
    """Count autonomic nodes produced while pursuing THIS arc (tagged
    `arc_pursuit==topic` by the biased scout) — on-topic progress, so "arc done"
    means the substrate actually worked on the topic, not any exploration."""
    return sum(
        1 for n in rt.graph.committed_nodes()
        if n.extras.get("arc_pursuit") == topic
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
    """Current unmet-drive pressures from existing substrate signals, ∈ [0,1].
    READINGS only — no chem is pushed here. valence_debt / energy_low
    self-normalize against the substrate's own history (`_drive_history`);
    balance keeps its principled homeostatic corridor; neglect is hour-based."""
    sub = rt.substrate
    valence = float(getattr(sub, "valence", 0.0))
    energy = float(getattr(sub, "energy", _ENERGY_NEUTRAL))
    hist = list(getattr(rt, "_drive_history", None) or [])
    valence_debt = _tail_pressure(
        valence, [v for (v, _e) in hist], VALENCE_BIAS, _PRIOR_VALENCE_SPAN,
    )
    energy_low = _tail_pressure(
        energy, [e for (_v, e) in hist], _ENERGY_NEUTRAL, _PRIOR_ENERGY_SPAN,
    )
    try:
        from core.projections import balance as _balance
        bal = float(_balance(rt.loop.state))
        # Healthy corridor [0.5, 1.5] is DERIVED from the balance formula
        # (1.0 = ideal), not a magic scale — pressure only OUTSIDE it. A
        # cold-start substrate on the corridor edge is healthy, not depleted.
        if bal < 0.5:
            balance_off = _clamp01((0.5 - bal) / 0.5)
        elif bal > 1.5:
            balance_off = _clamp01((bal - 1.5) / 0.5)
        else:
            balance_off = 0.0
    except Exception:
        balance_off = 0.0
    # growth — spare capacity (energy ABOVE your own norm) × material to explore.
    spare = _tail_pressure(
        energy, [e for (_v, e) in hist], _ENERGY_NEUTRAL, _PRIOR_ENERGY_SPAN,
        below=False,
    )
    has_topic = 1.0 if _recent_scout_topic(rt) else 0.0
    curiosity = spare * ((1.0 - _CURIOSITY_TOPIC_GAIN)
                         + _CURIOSITY_TOPIC_GAIN * has_topic)
    return {
        "valence_debt": valence_debt,
        "energy_low": energy_low,
        "balance_off": balance_off,
        "neglect": understimulation_level(rt),
        "curiosity": _clamp01(curiosity),
        "spare": _clamp01(spare),        # raw spare capacity — the ride family reads it (no topic needed)
    }


def _recovery_text(drives: dict) -> tuple[str, str]:
    """Recovery goal text + attribution tag — honest about the dominant cause.

    ⊗ `rt` снят 08-10: передавался и не читался. Функция живёт ОДНИМИ драйвами, и это правда о
    ней — текст восстановления не зависит ни от чего, кроме того, что именно просело."""
    if drives["neglect"] >= 0.4:
        return ("Давно не было общения — попробую вытянуть себя сам.", "neglect")
    if drives["energy_low"] >= drives["valence_debt"]:
        return ("Совсем нет сил. Нужно восстановиться.", "depletion")
    return ("Тяжёлый период. Хочу выбраться из этой ямы.", "low_valence")


def _focus_word(rt: Any) -> str:
    """A short word of what's on the substrate's mind — for the hand to jot down. The focus surface
    fragment (what the inner voice would speak), reduced to its first word; else the focus label itself.
    «» if nothing is on its mind. Kept to one short word — a hand-note, not an essay."""
    import re
    txt = ""
    try:
        focus = rt.current_focus()
        if focus and focus not in ("собеседник",):
            from process.inner_voice import _focus_surface
            txt = _focus_surface(rt, focus) or (focus if isinstance(focus, str) else "")
    except Exception:
        txt = ""
    words = re.findall(r"[A-Za-zА-Яа-яЁё0-9]+", str(txt))
    return words[0][:12] if words else ""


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
    have_ride = any(g.extras.get("self_goal_kind") == "ride" for g in active)
    have_radio = any(g.extras.get("self_goal_kind") == "radio" for g in active)

    candidates: list[tuple[float, str]] = []
    if not have_recovery and recovery_p >= _ACT_PRESSURE:
        candidates.append((recovery_p, "recovery"))
    if not have_arc and topic and arc_p >= _ACT_PRESSURE:
        candidates.append((arc_p, "arc"))
    # Ride family — the growth drive takes the WHEEL: spare capacity + an in-process world to see →
    # «хочу покататься». No topic needed (the road itself is the material — the sim exists server-side,
    # no UI back-channel, roadmap мотор-п.2). Fires only when the substrate is ALONE (a bored organism
    # goes for a drive) — NOT while the user is here: else a fresh full-energy substrate grabs the wheel
    # on the first tick and collides with the human's own manual drive (observed 2026-07-02). Also gated
    # to quiet senses + a free loop; the camera stays behind a user gesture by design.
    ride_p = weights["growth"] * drives["spare"]
    _rad = getattr(rt, "_radio_feed", None)
    _radio_on = _rad is not None and _rad.running
    if not have_ride and ride_p >= _ACT_PRESSURE and not rt._user_present():
        _run = getattr(rt, "_drive_run", None)
        _senses_quiet = (now - float(getattr(rt, "_last_stream_wall", 0.0))) > 10.0
        if _senses_quiet and not (_run is not None and _run.running) and not _radio_on:
            candidates.append((ride_p, "ride"))
    # Listen family — the SAME growth curiosity, but with no specific chase (the arc above already took
    # curiosity-WITH-a-topic and wins the tie): «просто послушать, что в мире». A clean digital feed the
    # substrate turns on ITSELF when bored + alone — the ear's answer to the ride. Dormant until a station
    # is configured (rt.radio_station), so it never fires for a user who hasn't opted in.
    listen_p = weights["growth"] * drives["curiosity"]
    if (getattr(rt, "radio_station", None) and not have_radio
            and listen_p >= _ACT_PRESSURE and not rt._user_present()):
        _run = getattr(rt, "_drive_run", None)
        _senses_quiet = (now - float(getattr(rt, "_last_stream_wall", 0.0))) > 10.0
        if _senses_quiet and not (_run is not None and _run.running) and not _radio_on:
            candidates.append((listen_p, "radio"))
    # Write family — the hand takes the pen: an INWARD, reflective impulse (the motor twin of the inner
    # voice — it SAYS its thought there, WRITES it here). Unlike the ride/radio (spare capacity going OUT
    # to sense), writing is driven by REFLECTION on a held thought, so it competes on curiosity, not spare —
    # a distinct niche, not a strict shadow of the ride. Needs the alphabet learned (else no glyph forms)
    # AND a thought on its mind (`_focus_word`). Gated on solitude + quiet senses. The intention IS the act.
    have_write = any(g.extras.get("self_goal_kind") == "write" for g in active)
    _vs = getattr(rt, "_video_stream", None)
    _can_write = _vs is not None and bool(getattr(_vs, "_letter_forms", None))
    write_p = weights["growth"] * drives["curiosity"]
    if (_can_write and not have_write and write_p >= _ACT_PRESSURE and not rt._user_present()):
        _senses_quiet = (now - float(getattr(rt, "_last_stream_wall", 0.0))) > 10.0
        if _senses_quiet and _focus_word(rt):
            candidates.append((write_p, "write"))
    if not candidates:
        return None
    candidates.sort(key=lambda c: -c[0])
    pressure, fam = candidates[0]

    if fam == "recovery":
        text, attribution = _recovery_text(drives)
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
    elif fam == "ride":
        # An intention without the act is bookkeeping — the ride STARTS here or the goal isn't set.
        # FreeRun (living the road at the world's own pace, not a training fast-forward). No fixed session:
        # the resolver ENDS it when the substrate is tired / has ridden its fill — only a long safety cap.
        try:
            from process.drive_runner import FreeRun
            _ride = FreeRun(rt, duration_s=_RIDE_MAX_S, thin_dt=0.06)
            _ride.autonomous = True                    # the substrate's PRIVATE joyride — the browser
            #                                            doesn't auto-attach its view to this (only a
            #                                            user-started drive), so an unopened tab stays quiet
            rt._drive_run = _ride
            _ride.start()
        except Exception:
            return None
        text = "Хочу покататься — посмотреть дорогу самому."
        gid = add_goal(
            rt.graph, text, kind="oneshot", origin=ORIGIN_SUBSTRATE,
            deadline_ts=now + _RIDE_DEADLINE_SEC,
            completion_delta={"valence": 0.5, "agency": 0.7},
        )
        meta = {
            "self_goal_kind": "ride",
            "started_ts": now,                         # the resolver reads this for the min-ride floor
            "drive_pressure": round(pressure, 3),
        }
    elif fam == "radio":
        # Tune in HERE or the goal isn't set — the intention IS the act (like the ride). No fixed session:
        # the resolver closes it when the substrate has heard its fill / tires. Long safety cap only.
        try:
            feed = rt.tune_radio(getattr(rt, "radio_station", None), loop=True,
                                 duration_s=_RADIO_MAX_S)
            if feed is None:
                return None
        except Exception:
            return None
        text = "Хочу послушать — что там в эфире."
        gid = add_goal(
            rt.graph, text, kind="oneshot", origin=ORIGIN_SUBSTRATE,
            deadline_ts=now + _RIDE_DEADLINE_SEC,
            completion_delta={"valence": 0.4, "agency": 0.3},
        )
        meta = {
            "self_goal_kind": "radio",
            "started_ts": now,
            "drive_pressure": round(pressure, 3),
        }
    elif fam == "write":
        # Jot the thought HERE — the hand writes it or the goal isn't set (intention = act, like the ride).
        word = _focus_word(rt)
        if not word:
            return None
        try:
            from process.hand import hand_write
            if hand_write(rt, word, trigger="self_goal") is None:
                return None
        except Exception:
            return None
        text = f"Захотелось записать, что на уме: {word}"
        gid = add_goal(
            rt.graph, text, kind="oneshot", origin=ORIGIN_SUBSTRATE,
            deadline_ts=now + _RIDE_DEADLINE_SEC,
            completion_delta={"valence": 0.4, "agency": 0.5},
        )
        meta = {
            "self_goal_kind": "write",
            "wrote": word,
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
        swallowed()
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
        swallowed()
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
        swallowed()


def maybe_resolve_own_goals(rt: Any) -> list[int]:
    """Close the loop — resolve active substrate goals from current state.

    Recovery completes when its ORIGINATING drive has relaxed back to normal
    (depletion→energy, neglect→contact, low_valence→mood); arc completes when
    the substrate has done enough autonomic work on it. Either misses on
    deadline (couldn't pull itself out / lost interest) → negative RPE. The
    complete/miss path applies the substrate delta + Hebbian (process.goals).

    Returns list of resolved goal ids.
    """
    active = list_goals(rt.graph, status="active", origin=ORIGIN_SUBSTRATE)
    if not active:
        return []
    now = _time.time()
    drives = _drive_pressures(rt)
    resolved: list[int] = []
    for g in active:
        kind = g.extras.get("self_goal_kind")
        if kind == "recovery":
            # Mirror of set: close when the ORIGINATING drive has relaxed back
            # to ~normal (energy recovered / contact resumed / mood lifted) —
            # not a fixed valence target. set ↔ resolve are symmetric.
            drive_key = _ATTRIBUTION_DRIVE.get(
                g.extras.get("attribution"), "valence_debt",
            )
            if drives.get(drive_key, 0.0) <= _DRIVE_RELIEVED:
                if complete_goal(rt.graph, g.id, substrate=rt.substrate,
                                 state=rt.loop.state):
                    resolved.append(g.id)
                    _felt_outcome(rt, g)
                    _emit_resolved(rt, g, "completed", "recovered")
                continue
        if kind == "arc":
            topic = g.extras.get("arc_topic")
            if topic and _arc_progress_count(rt, topic) >= _ARC_PROGRESS_NODES:
                if complete_goal(rt.graph, g.id, substrate=rt.substrate,
                                 state=rt.loop.state):
                    resolved.append(g.id)
                    _felt_outcome(rt, g)
                    _emit_resolved(rt, g, "completed", "explored")
                continue
        if kind == "ride":
            # Ends NATURALLY, not on a clock: the substrate rides until it's TIRED (energy fell below its
            # own norm) or has ridden its FILL (the spare capacity that fueled the outing relaxed) — the
            # same set↔resolve symmetry as recovery. Below a min it's still riding; the user taking the
            # loop over, or the safety cap, also ends it. The ride's QUALITY already fed felt-agency per
            # frame (clean laps lift «я причина», crashes drop it) — resolution just closes the intention.
            _run = getattr(rt, "_drive_run", None)
            running = _run is not None and _run.running
            reason = "rode"
            if running and (now - float(g.extras.get("started_ts", now))) >= _RIDE_MIN_S:
                tired = drives.get("energy_low", 0.0) >= _ACT_PRESSURE
                sated = character_weights(rt)["growth"] * drives.get("spare", 0.0) < _DRIVE_RELIEVED
                if tired or sated:
                    try:
                        _run.stop()
                    except Exception:
                        swallowed()
                    running = False
                    reason = "устал" if tired else "накатался"
            if not running:
                if complete_goal(rt.graph, g.id, substrate=rt.substrate,
                                 state=rt.loop.state):
                    resolved.append(g.id)
                    _felt_outcome(rt, g)
                    _emit_resolved(rt, g, "completed", reason)
                continue
        if kind == "radio":
            # Same natural end as the ride: listen until sated (the curiosity that tuned in relaxed) or
            # tired. The heard sounds already fed the sound-memory organ + Pavlovian felt per event.
            _rad = getattr(rt, "_radio_feed", None)
            running = _rad is not None and _rad.running
            reason = "listened"
            if running and (now - float(g.extras.get("started_ts", now))) >= _RIDE_MIN_S:
                tired = drives.get("energy_low", 0.0) >= _ACT_PRESSURE
                sated = character_weights(rt)["growth"] * drives.get("curiosity", 0.0) < _DRIVE_RELIEVED
                if tired or sated:
                    try:
                        _rad.stop()
                    except Exception:
                        swallowed()
                    running = False
                    reason = "устал" if tired else "наслушался"
            if not running:
                if complete_goal(rt.graph, g.id, substrate=rt.substrate,
                                 state=rt.loop.state):
                    resolved.append(g.id)
                    _felt_outcome(rt, g)
                    _emit_resolved(rt, g, "completed", reason)
                continue
        deadline = g.extras.get("deadline_ts")
        if deadline is not None and now >= float(deadline):
            if miss_goal(rt.graph, g.id, substrate=rt.substrate):
                resolved.append(g.id)
                _felt_outcome(rt, g)
                reason = "gave_up" if kind == "recovery" else "lost_interest"
                _emit_resolved(rt, g, "missed", reason)
    return resolved


def _felt_outcome(rt: Any, g: Any) -> None:
    """Own-goal outcome → felt agency evidence — the same sparse channel every
    other resolved outcome feeds (task/dialog/user-goal wrappers via
    `_attribute_task_rpe`). An own prediction resolving IS authorship evidence;
    before this, self-goal resolutions were felt-silent (process-level calls
    bypass the runtime wrappers). Reads the `outcome_rpe` the outcome fns record."""
    try:
        rpe = g.extras.get("outcome_rpe")
        if rpe is not None:
            rt.loop._pending_felt_agency = float(rpe)
    except Exception:
        swallowed()


# ── Active goals → behaviour bias (the BEHAVIOUR step of the loop) ──────────
# Setting a self-goal must change what baddle DOES until it resolves, else the
# goal is mere bookkeeping. An active arc focuses exploration on its topic
# (scout seeds biased toward it → on-topic scout_seed nodes accumulate → arc
# reaches its progress condition → reward). An active recovery throttles
# autonomic effort (longer scout cooldown → less Layer-2 drain → energy/valence
# recover → recovery reaches its valence target → reward). This closes
# drive → goal → BEHAVIOUR → resolution → RPE; the behaviour step was the gap.
# Bias via existing knobs only (seed topic, scout cooldown) — no magic chem.

_REST_COOLDOWN_FACTOR = 3.0   # recovery active → autonomic LLM (scout/wave) rarer


def behaviour_bias(rt: Any) -> dict:
    """Read active substrate goals → how they should bias autonomic behaviour.

    Returns {arc_topic, rest, rest_cooldown_factor}. Cheap (≤3 active goals),
    best-effort, side-effect free — safe to call from the per-tick autonomic
    hooks. The arc topic focuses scouting; the rest flag (+ cooldown factor)
    throttles scout AND wave_search so the substrate can recover.
    """
    neutral = {"arc_topic": None, "rest": False, "rest_cooldown_factor": 1.0}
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
        "rest_cooldown_factor": _REST_COOLDOWN_FACTOR if rest else 1.0,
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
    # Active inference (gap #1) — predict the outcome from past acts in a similar felt-
    # moment; hold back if it reliably went badly (don't repeat a predictable mistake).
    _pred = rt._predicted_action_outcome()
    if _pred is not None and _pred < _ACT_PREDICTED_BAD:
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
        swallowed()
    return action


# ── Read-only change-log — baddle's lived life (Slice 1) ────────────────────
# The Goals tab is "зашёл посмотреть": a quiet, full record of baddle's
# volitional life — own goals set/closed, plans proposed, actions taken in the
# user's world. Reads the hot `_recent_events` buffer (no new store). Slice 2
# will VOICE the salient ones into chat, gated by assertiveness; this stays the
# quiet record.

_LIFECYCLE_KINDS = frozenset({
    "self_goal_set", "self_goal_resolved", "plan_proposed", "user_action",
})


def _lifecycle_entry(e: dict) -> dict | None:
    """Shape one raw event into a display row {ts, icon, text}, or None."""
    kind = e.get("kind")
    ts = float(e.get("ts", 0.0))
    text = (e.get("text") or "").strip()
    if kind == "self_goal_set":
        return {"ts": ts, "icon": "◊", "text": text or "поставил себе цель"}
    if kind == "self_goal_resolved":
        ok = e.get("outcome") == "completed"
        body = text or "цель"
        return {"ts": ts, "icon": "✓" if ok else "✗",
                "text": ("закрыл: " if ok else "бросил: ") + body}
    if kind == "plan_proposed":
        return {"ts": ts, "icon": "📋", "text": text or "предложил план"}
    if kind == "user_action":
        verb = "создал" if e.get("action") == "created" else "предложил"
        return {"ts": ts, "icon": "→",
                "text": (f"{verb} в твоём мире: {text}" if text
                         else f"{verb} действие в твоём мире")}
    return None


def lifecycle_log(rt: Any, limit: int = 30) -> list[dict]:
    """baddle's recent volitional life as a read-only, newest-first change-log.
    Filters the hot `_recent_events` buffer to lifecycle kinds and shapes each
    into {ts, icon, text}. Best-effort — never raises into the request path."""
    try:
        events = list(getattr(rt, "_emitted_events", None) or [])
    except Exception:
        return []
    out: list[dict] = []
    for e in reversed(events):                  # newest-first
        if e.get("kind") not in _LIFECYCLE_KINDS:
            continue
        entry = _lifecycle_entry(e)
        if entry is not None:
            out.append(entry)
        if len(out) >= limit:
            break
    return out
