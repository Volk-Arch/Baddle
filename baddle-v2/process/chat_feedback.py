"""User feedback on baddle_response chat nodes — Bayesian update.

Extracted 2026-05-15 per `planning/logic-audit-20260515.md` finding B.
Function takes Runtime as `rt` param.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from core.posteriors import bayesian_update

if TYPE_CHECKING:  # pragma: no cover
    from api.runtime import Runtime


def submit_feedback(
    rt: "Runtime",
    node_id: int,
    rating: str,
    note: str = "",
) -> dict[str, Any]:
    """Apply user feedback к baddle_response — Bayesian node update +
    valence posterior nudge.

    Rating: 'positive' | 'negative'. Other values treated как negative.
    Positive → reinforce current substrate config (valence target 0.7).
    Negative → drift away (valence target 0.3). Obs_var=0.3 (moderate
    confidence — explicit user signal, single observation per round).
    """
    node = rt.graph.get_node(node_id)
    if node is None or node.type != "baddle_response":
        return {"ok": False, "error": "node not found or wrong type"}

    is_positive = rating == "positive"

    # 1. Graph node confidence (Bayesian)
    rt.graph.bayes_update(node_id, supports=is_positive, strength=1.0)

    # 2. Mark в node.extras для UI display + audit trail
    node.extras["feedback"] = rating
    node.extras["feedback_ts"] = rt.loop.ts
    if note:
        node.extras["feedback_note"] = note

    # 3. Direct valence posterior nudge — bypass sensor pipeline
    # (explicit user signal, не noisy sensor reading)
    target = 0.7 if is_positive else 0.3
    obs_var = 0.3
    valence_p = rt.substrate.posteriors.get("valence")
    if valence_p is not None:
        valence_p.mean, valence_p.variance = bayesian_update(
            valence_p.mean, valence_p.variance, target, obs_var,
        )
        valence_p.evidence_count += 1

    return {
        "ok": True,
        "node_id": node_id,
        "confidence": float(node.confidence),
        "rating": rating,
        "valence_mean": (
            float(valence_p.mean) if valence_p is not None else None
        ),
    }
