"""Curiosity — unified explore drive (replaces DMN).

V2 prior had separate DMN (idle timer) + G4 wave-event probe + extrinsic
user query — 3 trigger paths. Single physical drive: baddle wants новое
там где знает что не знает. Compose three signals into one epistemic
value score, trigger autonomous scout when above threshold.

Maps к expected-free-energy reduction (Friston FEP active inference):
  EFG ≈ extrinsic value + epistemic value (info gain)
  epistemic value high when posterior wide (substrate uncertain)
                       + idle/stuck (no current task absorbing capacity)

Single predicate `should_explore()`. Caller wires к scout pipeline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from core.suppression_posterior import HALF_SATURATED

if TYPE_CHECKING:  # pragma: no cover
    from api.runtime import Runtime


@dataclass
class CuriosityState:
    """Mutable state — usage timestamps + cooldown tracking."""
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


# Tunable constants — biologically motivated, не magic.
# VARIANCE_FULL_SIGNAL = upper bound для variance signal saturation.
# Default Substrate.fresh() posteriors have max variance ~0.16 (valence) —
# normalized к 0.64 partial signal. As evidence accumulates, variance
# shrinks toward prior_var/N, signal drops, curiosity yields.
VARIANCE_FULL_SIGNAL = 0.25
# Idle sigmoid: 0 at 0s, 0.5 at IDLE_MIDPOINT_S, ~1 at midpoint + 2×slope.
IDLE_MIDPOINT_S = 60.0
IDLE_SLOPE_S = 20.0
# PE plateau bonus when generator.detect_stuck() — additive signal.
PE_PLATEAU_BONUS = 0.3
# Weights for blend.
W_VARIANCE = 0.5
W_IDLE = 0.3


def explore_score(
    substrate,
    generator,
    idle_seconds: float,
) -> float:
    """Compose epistemic value signal [0, 1]. Higher = more reason to scout.

    Components:
      - var_signal: max posterior variance / VARIANCE_FULL_SIGNAL, clamped к 1
      - idle_signal: sigmoid от idle_seconds (relaxation grows curiosity)
      - pe_bonus: PE_PLATEAU_BONUS if generator stuck — additive

    Caller compares to threshold (default 0.6 in should_explore).
    """
    posteriors = getattr(substrate, "posteriors", {}) or {}
    max_var = 0.0
    for p in posteriors.values():
        v = float(getattr(p, "variance", 0.0))
        if v > max_var:
            max_var = v
    var_signal = min(1.0, max_var / VARIANCE_FULL_SIGNAL)

    idle_signal = 1.0 / (
        1.0 + math.exp(-(float(idle_seconds) - IDLE_MIDPOINT_S) / IDLE_SLOPE_S)
    )

    pe_bonus = 0.0
    try:
        if generator is not None and generator.detect_stuck():
            pe_bonus = PE_PLATEAU_BONUS
    except Exception:
        pass

    return min(1.0, W_VARIANCE * var_signal + W_IDLE * idle_signal + pe_bonus)


def should_explore(
    curiosity: CuriosityState,
    substrate,
    generator,
    ts: float,
    threshold: float = HALF_SATURATED,
    cooldown_seconds: float = 120.0,
) -> bool:
    """Single explore predicate.

    Returns True iff:
      - cooldown passed since last_explore_ts
      - explore_score >= threshold

    Caller scouts когда True + calls `curiosity.mark_explored(ts)` after.
    """
    if float(ts) - curiosity.last_explore_ts < cooldown_seconds:
        return False
    idle = curiosity.idle_seconds(ts)
    return explore_score(substrate, generator, idle) >= threshold


def maybe_scout(rt: "Runtime") -> None:
    """Per-tick autonomous-scout hook (extracted 2026-05-15 per logic
    audit finding A).

    Composes the standard gate (LLM available + System 2 has budget +
    explore drive present) and fires `scout_until_no_novelty` if green.
    Mutates curiosity tracker (`mark_explored`) + records System 2 event.
    Silent on failure — tick chain must not break.
    """
    from process.scout import scout_until_no_novelty
    from process.self_goals import behaviour_bias

    # LLM-available + System-2 budget gates are centralised in
    # process.autonomic.run_autonomic (this hook fires only when both pass).
    # Active self-goals bias autonomic behaviour (the BEHAVIOUR step of the
    # self-direction loop): an arc focuses scouting on its topic, a recovery
    # throttles it (longer cooldown) so the substrate can rest. Existing knobs
    # only — seed topic + scout cooldown.
    bias = behaviour_bias(rt)
    cooldown = rt.curiosity_cooldown_seconds * float(
        bias.get("rest_cooldown_factor", 1.0)
    )
    if not should_explore(
        rt.curiosity, rt.substrate, rt.generator, rt.loop.ts,
        threshold=rt.curiosity_threshold,
        cooldown_seconds=cooldown,
    ):
        return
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
        # Rate-limit ATTEMPTS, не only successes (Igor's catch 2026-05-18).
        rt.curiosity.mark_explored(rt.loop.ts)
        # NO _record_s2 — substrate's autonomic scout is internal effort,
        # не USER's cognitive task load. system2/cogload track user state
        # only. Substrate's LLM cost tracked separately via Layer 2 energy.
    except Exception:
        pass
