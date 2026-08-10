"""Goal/task outcome methods extracted from the Runtime god-object (mixin).

Completion/miss/instance/violation, task capacity checks, multi-source RPE
attribution, 4F-under-stress tagging, per-category calibration absorb, and
task-power suggestion. Composed back via `class Runtime(TasksMixin, ...)`.
Only self.* + from-source imports (no api.runtime import) -> leaf, no cycle.
"""

from __future__ import annotations

from typing import Any

from core.projections import (
    capacity_pressure, named_state, named_state_proximities,
)
from utils.swallow import swallowed


class TasksMixin:
    def complete_goal(self, goal_id: int) -> bool:
        """Confirm goal completion. α++ + posterior nudge + Layer 4 outcome
        Hebbian (substrate reinforces state pattern at completion).

        Task-style RPE binding (Chunk 6) — same multi-source path used by
        complete_task. Goal carries а Beta(α, β) belief = baddle's
        prediction, so expected_success defaults к belief mean when no
        explicit override. Positive RPE = no action (Hebbian already
        runs); negative → anti-attractor + streak + introspection.
        """
        from process.goals import complete_goal as _complete, goal_belief
        node = self.graph.get_node(goal_id)
        # Snapshot expected BEFORE complete bumps α (else expected = post-
        # completion belief, defeating prediction-error semantic).
        if node is not None and node.type == "goal":
            belief = goal_belief(node)
            node.extras.setdefault("expected_success", belief["mean"])
        ok = _complete(
            self.graph, goal_id,
            substrate=self.substrate, state=self.loop.state,
        )
        if ok:
            self._attribute_task_rpe(node, "complete")
            try:
                self.daily_chem_log.record_completion()
            except Exception:
                swallowed()
            self._emit_event("intervention", {
                "intervention_kind": "outcome_complete",
                "urgency": 0.5,
                "loop_ts": float(self.loop.ts),
                "source": "outcome",
                "reason": "goal_complete",
                "goal_id": goal_id,
            })
        return ok

    def miss_goal(self, goal_id: int) -> bool:
        """Mark goal missed. β++ + negative posterior nudge + Layer 4
        force-disrupt (Layer 3 force_fire — exploration boost через
        perturb_K + counter_wave). NO outcome Hebbian (per spec).

        Task-style RPE binding (Chunk 6) — miss = actual 0.0; combined
        с belief-derived expected_success drives anti-attractor learning.
        """
        from process.goals import goal_belief, miss_goal as _miss
        node = self.graph.get_node(goal_id)
        if node is not None and node.type == "goal":
            belief = goal_belief(node)
            node.extras.setdefault("expected_success", belief["mean"])
        ok = _miss(self.graph, goal_id, substrate=self.substrate)
        if ok:
            self._attribute_task_rpe(node, "abandon")  # miss = abandon-shape outcome
            self._fire_outcome_miss_disruption(goal_id)
        return ok

    def record_goal_instance(self, goal_id: int) -> bool:
        """Recurring goal kept («сделал привычку»). Increment instance +
        positive substrate delta + outcome Hebbian + DA-side RPE. SSE emit.
        """
        from process.goals import record_instance as _instance
        ok = _instance(
            self.graph, goal_id,
            substrate=self.substrate, state=self.loop.state,
        )
        if ok:
            node = self.graph.get_node(goal_id)
            # Habit kept = positive outcome → task-style RPE (expected from
            # belief, actual 1.0).
            if node is not None:
                node.extras.setdefault("expected_success", 0.7)
                self._attribute_task_rpe(node, "complete")
            self._emit_event("intervention", {
                "intervention_kind": "outcome_complete",
                "urgency": 0.3,
                "loop_ts": float(self.loop.ts),
                "source": "outcome",
                "reason": "habit_instance",
                "goal_id": goal_id,
            })
        return ok

    def record_goal_violation(self, goal_id: int) -> bool:
        """Constraint goal violated («нарушил границу»). Increment violation
        + negative substrate delta + anti-attractor RPE + Layer 4 disrupt.
        """
        from process.goals import record_violation as _violation
        node = self.graph.get_node(goal_id)
        ok = _violation(self.graph, goal_id, substrate=self.substrate)
        if ok:
            if node is not None:
                node.extras.setdefault("expected_success", 0.7)
                self._attribute_task_rpe(node, "abandon")  # violation = neg outcome
            self._fire_outcome_miss_disruption(goal_id)
        return ok

    def _fire_outcome_miss_disruption(self, goal_id: int) -> None:
        """Layer 4 trigger: missed goal → exploration boost (perturb K),
        tagged source='outcome_miss' + goal_id.

        Per wave-paradigm.md § Layer 4 «exploration_drive += boost». The K
        perturbation IS the escape — the substrate then re-settles via its own
        dynamics. (The old counter_wave bias layer was dropped in the PE-cluster
        collapse; hub-reset + SDE inhibition gradient carry anti-attractor
        pressure now.)
        """
        ts = self.loop.ts
        # Exploration boost — perturb K coupling magnitude (Layer 4 spec).
        self.substrate.phase_dynamics.perturb_K(magnitude=0.2)
        self._emit_event("intervention", {
            "intervention_kind": "novelty",
            "urgency": 0.85,
            "loop_ts": float(ts),
            "source": "outcome_miss",
            "reason": "outcome_miss",
            "goal_id": goal_id,
        })
        # System 1 — Layer 4 outcome-driven exploration boost (automatic).
        self._record_s1("outcome_miss:novelty")

    # ── Task capacity (Phase 3e) ─────────────────────────────────────────

    def _capacity_pressure(self) -> dict[str, float]:
        """Live per-contour capacity pressure — `capacity_pressure`
        projection fed substrate's posteriors + HRV coherence + cognition
        pressure (user-initiated S2 rolling window + goals/tasks carry-
        over projection — replaces retired focus_residue scalar).

        cogload contour combines:
          - cognition_load.user_s2_pressure (rolling user-S2 window load)
          - goals_carry_over (recently-completed work's cogload, time-
            weighted decay) — pure projection over realized_cost records.
        Whichever is higher drives the gate.
        """
        import time as _time
        from process.goals import goals_carry_over
        hrv = self._latest_hrv()
        # user_s2_pressure — только user-initiated S2 (чат / ручные пробы):
        # capacity_pressure = USER-state метрика; занятость канала автономными
        # пробами (system2_pressure = busy-fraction) сюда не подмешивается.
        s2 = self.cognition_load.user_s2_pressure(self.loop.ts)
        # done_ts на goal/task is wall-clock (datetime.now ISO) — carry-over
        # must compare against wall-clock now. loop.ts is simulation time.
        carry = goals_carry_over(self.graph, now_ts=_time.time())
        cogload_input = max(s2, carry)
        return capacity_pressure(
            self.substrate.posteriors,
            hrv_coherence=hrv.get("hrv_coherence"),
            cognition_pressure=cogload_input,
        )

    def _smoothed_named_state_proximities(self) -> dict[str, float]:
        """EMA-smoothed `named_state_proximities` (pre-work step 1). Falls
        back к the live softmax when the EMA buffer is empty (cold start /
        post-reset). Rounded к 4 decimals to match the live projection."""
        ema = self._named_state_prox_ema
        if not ema:
            return named_state_proximities(self.loop.state)
        return {k: round(float(v), 4) for k, v in ema.items()}

    def _smoothed_named_state(self) -> str:
        """`argmax` over the EMA proximities — smoothed `named_state` label
        for UI surfaces. Cold start → falls back к live `named_state`.

        LEAKY-integrator hysteresis: the challenger's pending counter rises
        (+1) on ticks it is argmax and DECAYS (−1) on flip-backs — it commits
        at NAMED_STATE_HYSTERESIS_TICKS net lead. The old rule required
        CONSECUTIVE ticks: ONE flip-back zeroed the counter, so under a
        near-tie (focus 0.31 ↔ burnout 0.30 oscillating) the challenger
        STARVED and the label stayed on the state the bars showed LOWER —
        for minutes (Igor: «ближе к фокусу, показывает выгорание»). The
        integrator commits when the challenger leads MOST ticks (fraction p
        → commit in ≈ N/(2p−1) ticks: p=0.8 → ~8s @5Hz); a 50/50 tie never
        commits — the label holds, no flicker (the original goal, kept).
        """
        from process.projection_smoothing import NAMED_STATE_HYSTERESIS_TICKS
        ema = self._named_state_prox_ema
        if not ema:
            return named_state(self.loop.state)
        candidate = max(ema, key=ema.get)
        previous = self._last_smoothed_named_state
        if previous is None:
            self._last_smoothed_named_state = candidate
            self._named_state_pending = candidate
            self._named_state_pending_ticks = 0
            return candidate
        if candidate == previous:
            # Flip back to the committed label — DECAY the challenger's
            # count instead of zeroing it (leaky integrator, see docstring).
            if self._named_state_pending is not None:
                self._named_state_pending_ticks -= 1
                if self._named_state_pending_ticks <= 0:
                    self._named_state_pending = None
                    self._named_state_pending_ticks = 0
            return previous
        # A DIFFERENT challenger than the tracked one — start tracking it
        # (only one challenger at a time; a third state resets the race).
        if candidate != self._named_state_pending:
            self._named_state_pending = candidate
            self._named_state_pending_ticks = 1
            return previous
        self._named_state_pending_ticks += 1
        if self._named_state_pending_ticks >= NAMED_STATE_HYSTERESIS_TICKS:
            self._last_smoothed_named_state = candidate
            self._named_state_pending = None
            self._named_state_pending_ticks = 0
            return candidate
        return previous

    def _smoothed_capacity_pressure(self) -> dict[str, float]:
        """EMA-smoothed `capacity_pressure` (pre-work step 3). Falls back
        к the live computation when the EMA buffer is empty."""
        ema = self._capacity_pressure_ema
        if not ema:
            return self._capacity_pressure()
        return {k: round(float(v), 4) for k, v in ema.items()}

    def task_capacity_check(self, goal_id: int) -> dict[str, Any]:
        """Can the substrate take on this task right now?

        Projects the goal's static Power cost (`estimate_task_cost`) against
        live per-contour `capacity_pressure`, gated by the current
        `sync_regime` (PROTECT → stricter headroom). Plus substrate-aware
        match readouts ported от V1 `task_state_match.py` (2026-05-15):
        cognitive_strain_warning + state_bucket — pre-start UX signal.

        Returns `{ok, blocking_contour, cost, pressure, sync_regime,
        strain, bucket}`, or `{ok: False, error}` when `goal_id` is not a
        goal node.
        """
        from process.task_match import (
            cognitive_strain_warning,
            state_bucket,
        )
        from process.capacity_policy import get_policy
        from process.task_power import can_take_task, estimate_task_cost
        node = self.graph.get_node(goal_id)
        if node is None or node.type != "goal":
            return {"ok": False, "error": "not a goal node"}
        cost = estimate_task_cost(node)
        # Smoothed projections — UX-stable goal-card pressure / strain chip.
        pressure = self._smoothed_capacity_pressure()
        headroom = float(get_policy(self.loop.state)["headroom_factor"])
        ok, blocking = can_take_task(cost, pressure, headroom)
        ns_prox = self._smoothed_named_state_proximities()
        strain = cognitive_strain_warning(cost, pressure, ns_prox)
        bucket = state_bucket(pressure)
        return {
            "ok": ok,
            "blocking_contour": blocking,
            "cost": cost,
            "pressure": pressure,
            "sync_regime": self._current_sync_regime(),
            "strain": strain,
            "bucket": bucket,
        }

    # ── Tasks (V1 goal/task port — Chunk 3) ──────────────────────────────

    def complete_task(self, task_id: int) -> bool:
        """User confirmed task done. Four things land:
          - realized_cost recorded on the node (process.tasks)
          - per-category calibration absorbed (Chunk 5c)
          - 4F attribution if substrate under stress (Chunk 5e — fight)
          - SSE intervention event emitted
        """
        from process.tasks import complete_task as _complete, get_task
        # ⊗⊗⊗⊗ ЗДЕСЬ СТОЯЛО `state=self.loop.state`, И ЗАВЕРШЕНИЕ ЗАДАЧИ ПАДАЛО ВСЕГДА.
        # `process.tasks.complete_task` берёт `(graph, task_id, substrate, now_ts)` — `state` из его
        # сигнатуры ушёл, а вызывающий не поправили. TypeError летел ДО первой строки тела, то есть
        # не записывался ни realized_cost, ни калибровка, ни 4F, ни RPE. Наружу это выходило
        # пятисоткой в `routes/tasks.py:407` и обрывом языкового «готово» (`activity.py:248`).
        # ⊙ Найдено ПОКРЫТИЕМ: тракт задач не прогонялся ни одной пробой — он падает на первом же
        # вызове, и ни один гейт этого не видел, потому что никто туда не ходил.
        # ⚠ И докстринг у callee до сих пор обещал «substrate/state passed» — доки врут чаще кода,
        # включая ту самую функцию, чья сигнатура и разошлась. Поправлен вместе с вызовом.
        ok = _complete(self.graph, task_id, substrate=self.substrate)
        if ok:
            node = get_task(self.graph, task_id)
            self._absorb_task_calibration(node)
            self._attribute_4f("complete", task_id)
            self._attribute_task_rpe(node, "complete")
            try:
                self.daily_chem_log.record_completion()
            except Exception:
                swallowed()
            self._emit_event("intervention", {
                "intervention_kind": "outcome_complete",
                "urgency": 0.4,
                "loop_ts": float(self.loop.ts),
                "source": "outcome",
                "reason": "task_complete",
                "task_id": task_id,
            })
        return ok

    def abandon_task(self, task_id: int, reason: str | None = None) -> bool:
        """User abandoned task. Calibration absorb skipped (abandon = «не
        подходит» signal, not «дольше чем ожидал»). 4F attribution fires
        if substrate under stress (Chunk 5e — flight pattern).
        """
        from process.tasks import abandon_task as _abandon, get_task
        ok = _abandon(
            self.graph, task_id, reason=reason, substrate=self.substrate,
        )
        if ok:
            self._attribute_4f("abandon", task_id)
            # Abandon = actual 0.0 vs expected 0.7 → strong negative RPE,
            # substrate's biology learns «избегать» через anti-attractor.
            node = get_task(self.graph, task_id)
            self._attribute_task_rpe(node, "abandon")
        return ok

    def touch_task(self, task_id: int) -> bool:
        """User paused task с touched_today flag. If the task was ALREADY
        touched_today before this call (repeat pause без progress) AND
        substrate under stress → 4F freeze attribution. Otherwise no-op
        beyond the lifecycle state change.
        """
        from process.tasks import get_task, touch_task as _touch
        node = get_task(self.graph, task_id)
        was_touched = bool(node and node.extras.get("touched_today"))
        ok = _touch(self.graph, task_id)
        if ok and was_touched:
            # Second touch без progress between → freeze pattern.
            self._attribute_4f("touch_no_progress", task_id)
        return ok

    # Stress signal threshold — when sum of overload + burnout proximities
    # crosses this, the substrate is in а stressed config + task outcomes
    # get tagged как fight/flight/freeze patterns. 0.4 ≈ half-overload OR
    # half-burnout (loose enough к catch real distress, tight enough so
    # green/yellow operating doesn't trigger).
    _4F_STRESS_THRESHOLD = 0.4

    def _attribute_task_rpe(
        self, node: "Any", outcome: str,
    ) -> float | None:
        """Multi-source RPE — task outcome feeds the same hybrid_think
        machinery (Chunk 6).

        outcome ∈ {"complete", "abandon"}. Computes:
            expected = node.extras.get("expected_success", 0.7)
            actual   = 1.0 if completed by deadline (or no deadline)
                       0.5 if completed late
                       0.0 if abandoned
            rpe = actual − expected

        Negative RPE drives substrate's biology через existing primitives
        (same as cognitive_engine.hybrid_think) — paradigm-pure:
          - posteriors[axis].absorb(state.chem[i]) per axis → anti-attractor
            pushes chem AWAY от failed configuration next time similar task.
            No magic numbers; kernel-bank saturation handles weight.
          - substrate.negative_rpe_streak counter ramps. ≥3 → frustrated
            event fires for UI surfacing.
          - introspection.maybe_reflect_on_outcome fires single LLM call
            writing meta_reflection graph node (substrate's «what I'd do
            differently» memory — retrieved through standard RAG next time).

        Positive RPE = no action — Hebbian couplings (per-tick) already
        reinforce the successful state pattern structurally.

        Returns the RPE value or None if node missing.
        """
        if node is None:
            return None
        import time as _time
        expected = float(node.extras.get("expected_success", 0.7))
        if outcome == "abandon":
            actual = 0.0
        else:
            deadline = node.extras.get("deadline_ts")
            if deadline is None:
                actual = 1.0
            else:
                try:
                    actual = 1.0 if _time.time() <= float(deadline) else 0.5
                except (TypeError, ValueError):
                    actual = 1.0
        rpe = actual - expected

        # Agency — task outcome is an action→outcome signal too: did my
        # predicted success materialize? Feeds the felt-sense agency axis
        # (effective ↔ helpless), same sparse channel as the dialog reply.
        self.loop._pending_felt_agency = rpe

        # NE bump on task surprise — large |RPE| triggers LocusCoeruleus
        # hub-волна (network reset on prediction mismatch, either polarity).
        if abs(rpe) >= 0.05:
            try:
                self.substrate.locus_coeruleus.trigger(
                    self.loop.state.chem, abs(rpe),
                    gain=self.task_rpe_ne_gain,
                    source="task", ts=self.loop.ts,
                )
            except Exception:
                swallowed()

        if rpe <= -0.05:
            from core.state_vector import CHEM_AXES
            state = self.loop.state
            for i, axis in enumerate(CHEM_AXES):
                p = self.substrate.posteriors.get(axis)
                if p is None:
                    continue
                try:
                    p.absorb(float(state.chem[i]))
                except Exception:
                    swallowed()
            if hasattr(self.substrate, "negative_rpe_streak"):
                self.substrate.negative_rpe_streak += 1
            streak = getattr(self.substrate, "negative_rpe_streak", 0)
            if streak >= 3:
                try:
                    self._emit_event("substrate_frustrated", {
                        "streak": streak,
                        "last_rpe": round(rpe, 4),
                        "source": "task_outcome",
                        "suggestion": (
                            "Серотонин падает — несколько task outcomes "
                            "ниже ожидаемого подряд. Пересмотри scope или "
                            "уменьши volume."
                        ),
                    })
                except Exception:
                    swallowed()
                # F4 (audit 2026-05-28): substrate notices its own meta-error
                # — 3+ negative RPE outcomes in a row — through the SAME hub
                # mechanism as per-event RPE. Closes meta-loop: substrate's
                # own frustration becomes a NE bump → hub-волна → reset of
                # the failing pattern. Without this, frustration only fires
                # SSE for user; substrate keeps grinding с same chem config.
                try:
                    self.substrate.locus_coeruleus.trigger(
                        self.loop.state.chem, abs(rpe),
                        gain=self.task_rpe_ne_gain,
                        source="frustration_streak", ts=self.loop.ts,
                    )
                except Exception:
                    swallowed()
            try:
                from process.introspection import maybe_reflect_on_outcome
                maybe_reflect_on_outcome(
                    self,
                    query=(node.text or "")[:200],
                    mode_id=f"task_{outcome}",
                    rpe=rpe,
                    final_confidence=actual,
                )
            except Exception:
                swallowed()
        elif rpe > 0.05 and hasattr(self.substrate, "negative_rpe_streak"):
            self.substrate.negative_rpe_streak = 0

        try:
            self._emit_event("intervention", {
                "intervention_kind": "task_rpe",
                "urgency": 0.3,
                "loop_ts": float(self.loop.ts),
                "source": "outcome",
                "reason": f"task_{outcome}",
                "task_id": getattr(node, "id", None),
                "rpe": round(rpe, 4),
                "expected": expected,
                "actual": actual,
            })
        except Exception:
            swallowed()
        return rpe

    def _4f_under_stress(self) -> tuple[bool, float, str | None]:
        """Returns (is_stressed, severity, dominant_named_state). Stress =
        named_state proximity к overload OR burnout above threshold.

        (Dropped the `sync_regime ∈ {PROTECT,REST}` arm: PROTECT just re-derives
        overload/burnout from named_state — the proximity check already catches
        it — and REST meant «quietly resting», which is the opposite of stressed.)"""
        try:
            prox = self._smoothed_named_state_proximities()
        except Exception:
            prox = {}
        overload = float(prox.get("overload", 0.0))
        burnout = float(prox.get("burnout", 0.0))
        severity = max(overload, burnout)
        stressed = severity >= self._4F_STRESS_THRESHOLD
        dominant = (
            "burnout" if burnout >= overload and burnout > 0 else
            "overload" if overload > 0 else None
        )
        return stressed, severity, dominant

    def _attribute_4f(self, action: str, task_id: int) -> str | None:
        """Tag а task outcome action with the appropriate 4F response if
        the substrate is under stress.

          action="complete"           under stress → "fight"  (push through)
          action="abandon"            under stress → "flight" (escape)
          action="touch_no_progress"  under stress → "freeze" (return without progress)

        flight + freeze trigger valence anti-attractor absorb — substrate
        learns «when stressed AND that pattern fires, avoid similar config».
        fight = positive outcome under load → Hebbian (от complete_task) и
        action_log entry alone reinforce structurally; no extra push.

        Action_log gets а tagged entry с current phase signature regardless.
        SSE intervention event emitted для UI surfacing. Returns the 4F
        label (fight/flight/freeze) or None if not stressed.
        """
        stressed, severity, dominant = self._4f_under_stress()
        if not stressed:
            return None
        label_map = {
            "complete": "fight",
            "abandon": "flight",
            "touch_no_progress": "freeze",
        }
        label = label_map.get(action)
        if label is None:
            return None

        # action_log entry — phase signature stamps the moment.
        try:
            phases = self.substrate.timewaves.phases() if hasattr(
                self.substrate, "timewaves",
            ) else None
            self.action_log.record(
                tick=self.loop.tick_count,
                ts=self.loop.ts,
                action=f"4f_{label}",
                phase_signature=phases,
                sync_regime=self._current_sync_regime(),
                pattern_health=float(
                    getattr(self, "_last_pattern_health", 1.0)
                ),
            )
        except Exception:
            swallowed()

        # Outcome-recognition absorb on flight/freeze — a kernel at the low
        # end (0.3) NOTES «this config preceded retreat». Recognition only:
        # capacity affect-pressure reads the below-prior mass as learned
        # depletion; aux banks exert no SDE force (deleted 2026-06-11 —
        # the repeller geometry dragged neutral mood down instead of away).
        if label in ("flight", "freeze"):
            try:
                valence_p = self.substrate.posteriors.get("valence")
                if valence_p is not None:
                    valence_p.absorb(0.3)
            except Exception:
                swallowed()

        # SSE event for UI — companion notes the pattern, doesn't ping user.
        try:
            self._emit_event("intervention", {
                "intervention_kind": "4f_attribution",
                "urgency": 0.3,
                "loop_ts": float(self.loop.ts),
                "source": "4f",
                "reason": f"4f_{label}",
                "task_id": task_id,
                "severity": severity,
                "dominant": dominant,
            })
        except Exception:
            swallowed()
        return label

    def _absorb_task_calibration(self, node: "Any") -> None:
        """Feed per-category posteriors после а completion event.

        Three signals:
          - estimation_ratio = (accumulated_minutes / base_minutes), absorbed
            if both > 0. Welford log-space accumulator.
          - contours = realized_cost vector normalized к distribution,
            absorbed via EMA. Skipped if all-zero (unestimated task).
          - overrun_rate per (category, bucket), where bucket = current
            peak-pressure band от task_match.state_bucket. EMA toward
            True if ratio ≥ OVERRUN_RATIO.

        No-op if node missing or calibration unavailable (defensive).
        """
        if node is None:
            return
        cal = getattr(self, "category_calibration", None)
        if cal is None:
            return
        from core.category_calibration import overrun_from_ratio
        from process.task_match import state_bucket
        cat = node.extras.get("category")

        # Estimation ratio + overrun — both need actual + estimated minutes.
        accum_sec = float(node.extras.get("accumulated_seconds") or 0.0)
        base_min_raw = node.extras.get("base_minutes")
        ratio: float | None = None
        if accum_sec > 0.0 and base_min_raw is not None:
            try:
                base_min = float(base_min_raw)
                if base_min > 0:
                    ratio = (accum_sec / 60.0) / base_min
            except (TypeError, ValueError):
                ratio = None
        if ratio is not None and ratio > 0:
            cal.absorb_estimation_ratio(cat, ratio)
            # Overrun keyed by current capacity bucket (substrate's load
            # at completion time — overrun-prone slots emerge naturally).
            try:
                pressure = self._smoothed_capacity_pressure()
                bucket = state_bucket(pressure)
            except Exception:
                bucket = None
            cal.absorb_overrun(cat, bucket, overrun_from_ratio(ratio))

        # Contour distribution — normalize realized_cost к а distribution.
        rc = node.extras.get("realized_cost")
        if isinstance(rc, dict):
            cal.absorb_contours(cat, rc)

        # Per-category readiness (paradigm decision #4) — absorb current
        # chem state as «substrate was ready для this cat» evidence.
        # Canonical-cats only (formula must exist) — skip silently otherwise.
        readiness = getattr(self, "category_readiness", None)
        if readiness is not None and cat is not None:
            try:
                readiness.absorb(cat, self.loop.state.chem)
            except Exception:
                swallowed()

    def task_capacity_check_for_task(self, task_id: int) -> dict[str, Any]:
        """Capacity verdict для a task node — same shape as
        `task_capacity_check` (goal), но gated by task.type. Tasks without
        Power inputs return `ok: True, unestimated: True` so UI знает чтобы
        prompt estimate.

        Surfaces `effective_minutes` (Chunk 5d) когда task has base_minutes
        — fatigue multiplier × per-category mean_ratio.
        """
        from process.task_match import (
            cognitive_strain_warning,
            effective_duration_minutes,
            state_bucket,
        )
        from process.capacity_policy import get_policy
        from process.task_power import can_take_task, estimate_task_cost
        node = self.graph.get_node(task_id)
        if node is None or node.type != "task":
            return {"ok": False, "error": "not a task node"}
        if "V" not in node.extras:
            return {"ok": True, "unestimated": True}
        cost = estimate_task_cost(node)
        pressure = self._smoothed_capacity_pressure()
        headroom = float(get_policy(self.loop.state)["headroom_factor"])
        ok, blocking = can_take_task(cost, pressure, headroom)
        ns_prox = self._smoothed_named_state_proximities()
        strain = cognitive_strain_warning(cost, pressure, ns_prox)
        bucket = state_bucket(pressure)
        # effective_minutes уважает per-cat estimation ratio (Chunk 5d).
        category = node.extras.get("category")
        ratio_mean: float | None = None
        cal = getattr(self, "category_calibration", None)
        if cal is not None and category is not None:
            stats = cal.estimation_ratio_stats(category)
            if stats is not None:
                ratio_mean = float(stats["mean_ratio"])
        eff_min = effective_duration_minutes(
            node.extras.get("base_minutes"),
            cost, pressure, ns_prox,
            category_ratio_mean=ratio_mean,
        )
        # Per-category readiness (paradigm decision #4) — substrate's
        # «am I в right chem state для this cat?». Falls back к 0 for
        # non-canonical / missing category.
        readiness_val: float | None = None
        readiness = getattr(self, "category_readiness", None)
        if readiness is not None and category is not None:
            try:
                readiness_val = readiness.readiness(category, self.loop.state.chem)
            except Exception:
                readiness_val = None
        return {
            "ok": ok,
            "blocking_contour": blocking,
            "cost": cost,
            "pressure": pressure,
            "sync_regime": self._current_sync_regime(),
            "strain": strain,
            "bucket": bucket,
            "effective_minutes": eff_min,
            "category_ratio_mean": ratio_mean,
            "category_readiness": readiness_val,
        }

    def _task_complexity_bias(self) -> dict[str, float]:
        """Per-category multiplier for daily-selection complexity gate.

        Two sources compose:
          - `category_recovery_load` (Chunk 5a) — recently-completed categories
            get bonus → их tasks fall below gate first.
          - `CategoryCalibration.overrun_rate` (Chunk 5d) — categories with
            high historical overrun under the CURRENT bucket get additional
            bonus → «under high-pressure these usually take longer» learning.

        Returns `{category: 1.0 + recovery_w + overrun_bonus}`. Categories
        unseen by both sources default к 1.0 в caller.
        """
        import time as _time
        from process.task_match import state_bucket
        from process.tasks import category_recovery_load
        load = category_recovery_load(self.graph, now_ts=_time.time())
        bias = {cat: 1.0 + w for cat, w in load.items()}
        cal = getattr(self, "category_calibration", None)
        if cal is not None:
            try:
                bucket = state_bucket(self._smoothed_capacity_pressure())
            except Exception:
                bucket = None
            if bucket is not None:
                # Overrun rate ∈ [0, 1] → bonus up к +0.5 of complexity gate.
                # Compounds с recovery_load.
                for (cat, b), rate in cal.overrun.items():
                    if b != bucket:
                        continue
                    bias[cat] = bias.get(cat, 1.0) + 0.5 * float(rate)
        return bias

    def suggest_task_power(
        self, text: str, category: str | None = None,
    ) -> dict[str, Any]:
        """LLM-classified Power inputs (V/U + covers/violates) for an add-task
        UI flow. interest + contours fall back на substrate posteriors /
        median-person prior (Chunk 5 surfaces real per-category posteriors).

        Returns `{ok, V?, U?, reason?, covers?, violates?, interest, contours,
        llm_ok}`. Best-effort — LLM unreachable returns the substrate /
        prior fallback without V/U fields.
        """
        from process.llm_task_power import classify_power_inputs
        from process.goals import list_goals
        from process.task_power import DEFAULT_CONTOURS, DEFAULT_INTEREST

        # Collect active goals — slim payload для LLM prompt.
        open_goals: list[dict] = []
        try:
            for g in list_goals(self.graph, status="active", limit=50):
                open_goals.append({
                    "id": g.id,
                    "text": g.text,
                })
        except Exception:
            swallowed()

        llm = classify_power_inputs(
            self, text, category=category,
            goals=open_goals or None,
        )

        # interest stays median-prior (no per-cat interest namespace —
        # SuppressionPosterior valence kernel already learns from
        # goal outcomes для overall mood, не per-cat motivation).
        interest_val = DEFAULT_INTEREST
        # contours — per-cat EMA от CategoryCalibration (Chunk 5d); falls
        # back к median-person prior когда the category has no completions.
        cal = getattr(self, "category_calibration", None)
        if cal is not None and category is not None:
            contours = cal.contour_distribution(category, prior=DEFAULT_CONTOURS)
        else:
            contours = dict(DEFAULT_CONTOURS)

        out: dict[str, Any] = {
            "ok": True,
            "interest": interest_val,
            "contours": contours,
            "llm_ok": llm is not None,
        }
        # Per-cat estimation calibration hint (если known) — UI surfaces
        # «обычно у тебя X-задачи занимают 1.3× оценки».
        if cal is not None and category is not None:
            stats = cal.estimation_ratio_stats(category)
            if stats is not None:
                out["estimation_ratio_mean"] = stats["mean_ratio"]
                out["estimation_ratio_count"] = stats["count"]
        if llm is not None:
            out["V"] = llm["V"]
            out["U"] = llm["U"]
            if llm.get("reason"):
                out["reason"] = llm["reason"]
            if "covers" in llm:
                out["covers"] = llm["covers"]
            if "violates" in llm:
                out["violates"] = llm["violates"]
        return out

