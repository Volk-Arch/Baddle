"""S2 deliberate-reasoning entry points extracted from the Runtime god-object
(mixin). morning_briefing + scout/pump/collapse convergence loops + think
(cognitive engine) + idea-pool cultivation delegates. Composed back via
`class Runtime(CognitionMixin, ...)`. Only self.* + from-source imports.
"""

from __future__ import annotations

from typing import Any

from process.scout import scout_until_no_novelty as scout_converge_fn
from process.pump import pump_node as pump_fn
from process.consolidate import (
    collapse_until_no_more_clusters as collapse_converge_fn,
)
from process.capacity_policy import policy_max_iter


class CognitionMixin:
    def morning_briefing(self) -> dict[str, Any]:
        """Regime-driven morning briefing (Phase 3f) — which active goals
        to surface, shaped by the substrate's current state. The regime +
        dominant_loop set the posture; `capacity_pressure` gates each goal.
        Returns `{text, regime, skip, tasks}`."""
        from process.briefings import render_briefing, select_tasks_for_briefing
        from process.goals import list_goals
        selection = select_tasks_for_briefing(
            list_goals(self.graph, status="active"),
            self.loop.state,
            self._smoothed_capacity_pressure(),
        )
        return {
            "text": render_briefing(selection),
            "regime": selection["regime"],
            "skip": selection["skip"],
            "tasks": selection["tasks"],
        }

    def scout(self) -> list[int]:
        """V1-style convergence: loop scout() until LLM saturates (no novelty
        для consecutive iterations). Returns list of new node ids.
        """
        self._mark_origin("autonomous")
        # System 2 — manual scout call (multi-iteration LLM)
        self._record_s2("scout_manual")
        new_ids = scout_converge_fn(
            self.graph, self.text_encoder, self.llm_gateway,
            self.substrate, self.loop.state,
        )
        # Substrate's autonomic thoughts enter wave-memory too — recallable
        # by felt-context, не only by semantic cosine.
        self._ingest_autonomic_to_wave(new_ids, source="scout_seed")
        return new_ids

    def pump(self, seed_node_id: int, depth: int = 15) -> list[int]:
        """Pump (elaborate) seed node via iterative LLM с redundancy gate.

        Default depth=15 + internal similarity > 0.95 stop = V1-style
        convergence: continues until LLM repeats itself.
        """
        self._mark_origin("autonomous")
        # System 2 — manual pump call (multi-iteration LLM)
        self._record_s2("pump_manual")
        new_ids = pump_fn(
            self.graph, self.text_encoder, self.llm_gateway,
            self.substrate, self.loop.state,
            seed_node_id=seed_node_id, depth=depth,
        )
        self._ingest_autonomic_to_wave(new_ids, source="pump_thought")
        return new_ids

    def collapse(self, threshold: float = 0.85, min_cluster_size: int = 2) -> list[int]:
        """V1-style convergence: collapse iteratively while clusters still form.

        Каждый pass condenses similar nodes; синтетические могут затем
        cluster again. Returns all new synth ids across passes.
        """
        self._mark_origin("autonomous")
        new_ids = collapse_converge_fn(
            self.graph, self.text_encoder, self.llm_gateway,
            self.substrate, self.loop.state,
            threshold=threshold, min_cluster_size=min_cluster_size,
        )
        # V1 dashboard «Last consolidation» — surface timestamp + summary
        self._last_collapse_ts = float(self.loop.ts)
        self._last_collapse_summary = {
            "new_synth_count": len(new_ids),
            "threshold": float(threshold),
            "min_cluster_size": int(min_cluster_size),
        }
        return new_ids

    def think(
        self, query: str, max_iter: int = 50,
        mode_id: str | None = None, args: dict | None = None,
        ingest_as_reply: bool = True,
    ) -> dict:
        """Cognitive Engine — run a query through the convergence orchestrator.

        V1's «пока не сойдётся» loop: observe the substrate (judge) → pick
        the weakest node → route к a thought_tool → execute → converge. Each
        iteration emits a `think_iteration` SSE event («рождение мысли»
        visible); a `think_complete` event fires at the end. The substrate's
        thought_tools degrade gracefully when the LLM is unavailable (the
        loop then just hits max_iter), so this mirrors scout/pump — no
        explicit _llm_active() gate. См. process/cognitive_engine.py.

        `mode_id` + `args` — V1-port mode dispatch (`process/modes.py`).
        When supplied: seed shape от `seed_thought(mode, args)`, finalize
        strategy от mode descriptor. None → legacy single-query path.
        """
        from process.cognitive_engine import hybrid_think
        self._mark_origin("user_input")
        # System 2 — deliberate multi-iteration LLM-mediated reasoning
        self._record_s2("cognitive_engine")
        self._record_action("think")
        # Capacity policy caps the deliberate-LLM budget по substrate's
        # continuous chem state — defensive states shrink the loop naturally.
        effective_max_iter = policy_max_iter(self.loop.state, max_iter)
        result = hybrid_think(
            self, query, max_iter=effective_max_iter,
            on_iteration=lambda entry: self._emit_event(
                "think_iteration", entry,
            ),
            # User's explicit research request — bypass autonomic budget gate.
            # Substrate's S2 tracking is для background probe rate-limit;
            # deliberate user-initiated think should run к its convergence.
            bypass_budget=True,
            mode_id=mode_id,
            args=args,
        )
        self._emit_event("think_complete", {
            "query": query,
            "mode": result.get("mode"),
            "final_text": result["final_text"],
            "iterations": result["iterations"],
            "stop_reason": result["stop_reason"],
            "rpe": result.get("rpe", 0.0),
            "final_confidence": result.get("final_confidence"),
        })
        # A think result handed back to the user IS a reply — feed its final
        # text into the wave like any chat answer, so the substrate can later
        # re-resonate with what it worked out (not only the graph's cosine RAG).
        # One place covers every user-facing think path (chat escalation,
        # /api/think, mode branch, keyword research). Autonomic callers (idle
        # idea cultivation) pass ingest_as_reply=False — their musings must not
        # masquerade as dialogue in episodic memory.
        if ingest_as_reply:
            try:
                from process.chat import ingest_response_to_wave
                ingest_response_to_wave(self, result.get("final_text") or "")
            except Exception:
                pass
        return result

    # ── Idea cultivation (candidate J) ───────────────────────────────────

    # ── Candidate J — idea pool / cultivation ──────────────────────────
    # Logic lives в `process/idea_pool.py` (extracted 2026-05-15 per
    # logic audit (2026-05-15) finding F). Runtime keeps thin
    # delegates so existing API/tests work без изменения.

    def cultivate_idea(
        self,
        text: str | None = None,
        seed_id: int | None = None,
        max_iter: int = 20,
    ) -> dict:
        """Cultivate an idea — delegates к `process.idea_pool.cultivate`."""
        from process.idea_pool import cultivate
        return cultivate(self, text=text, seed_id=seed_id, max_iter=max_iter)

    def idea_pool(self, pending_only: bool = False) -> list[dict]:
        """List idea-pool seeds — delegates к `process.idea_pool.pool`."""
        from process.idea_pool import pool
        return pool(self, pending_only=pending_only)

    def _pick_pool_seed(self) -> int | None:
        """Oldest pending pool seed — delegates к `process.idea_pool.pick_seed`."""
        from process.idea_pool import pick_seed
        return pick_seed(self)

