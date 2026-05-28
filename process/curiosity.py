"""Curiosity — idle tracker для substrate's autonomous-life signals.

V2 prior had `explore_score()` (6-magic-number formula composing variance
+ idle sigmoid + PE plateau bonus) и `should_explore()` predicate gating
scout / idea_pool drives. Igor 2026-05-27: chem-urge dispatch already
decides «когда substrate explores» (DA → scout_urge, DA×ACh →
idea_pool_urge); the score formula was double-gate с magic constants.

Module now just carries the substrate's idle clock — `last_user_activity_
ts` + `idle_seconds()` — read by drives (wave_search idle threshold,
time_recall pause_when_present), updated on chat / activity router input.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CuriosityState:
    """Substrate's idle clock — last user contact + exploration tally."""
    last_user_activity_ts: float = 0.0
    last_explore_ts: float = -float("inf")
    explore_count: int = 0

    def mark_user_activity(self, ts: float) -> None:
        self.last_user_activity_ts = float(ts)

    def mark_explored(self, ts: float) -> None:
        self.last_explore_ts = float(ts)
        self.explore_count += 1

    def idle_seconds(self, ts: float) -> float:
        return max(0.0, float(ts) - self.last_user_activity_ts)

    def to_dict(self) -> dict:
        return {
            "last_user_activity_ts": self.last_user_activity_ts,
            "last_explore_ts": self.last_explore_ts,
            "explore_count": self.explore_count,
        }


def maybe_scout(rt: "Runtime") -> None:  # noqa: F821 — Runtime-typed at runtime
    """Per-tick autonomous-scout hook (autonomic Drive fire fn).

    LLM-available + System-2 budget gates centralised в process.autonomic.
    run_autonomic; chem-urge dispatch decides when scout wins. This hook
    just fires `scout_until_no_novelty` + ingests outputs к wave memory.
    Silent on failure — tick chain must not break.
    """
    from process.scout import scout_until_no_novelty
    from process.self_goals import behaviour_bias

    bias = behaviour_bias(rt)
    try:
        new_ids = scout_until_no_novelty(
            rt.graph, rt.text_encoder, rt.llm_gateway,
            rt.substrate, rt.loop.state,
            bias_topic=bias.get("arc_topic"),
        )
        # Tag on-topic nodes so an arc's progress counts only real work on it.
        topic = bias.get("arc_topic")
        if topic and new_ids:
            for nid in new_ids:
                node = rt.graph.get_node(nid)
                if node is not None:
                    node.extras["arc_pursuit"] = topic
        # Substrate's autonomic scout thoughts enter wave-memory too —
        # recallable by felt-context later, not only by semantic cosine.
        rt._ingest_autonomic_to_wave(new_ids, source="scout_seed")
        rt.curiosity.mark_explored(rt.loop.ts)
        # NO _record_s2 — autonomic scout is substrate's internal effort,
        # не USER's cognitive task load.
    except Exception:
        pass
