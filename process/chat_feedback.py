"""User feedback on baddle_response chat nodes — kernel-bank absorb.

Extracted 2026-05-15 per logic audit finding B. Switched от bayesian_update
к SuppressionPosterior.absorb 2026-05-16 per workstream c.2.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from api.runtime import Runtime


def submit_feedback(
    rt: "Runtime",
    node_id: int,
    rating: str,
    note: str = "",
) -> dict[str, Any]:
    """Apply user feedback к baddle_response — graph node Bayesian update
    + valence posterior kernel-bank absorb.

    Rating: 'positive' | 'negative'. Other values treated как negative.
    Positive → reinforce current substrate config (valence target 0.7).
    Negative → drift away (valence target 0.3). Direct absorb — explicit
    user signal, single observation per round, bypasses sensor pipeline.
    """
    node = rt.graph.get_node(node_id)
    if node is None or node.type != "baddle_response":
        return {"ok": False, "error": "node not found or wrong type"}

    is_positive = rating == "positive"

    # 1. Graph node confidence (Bayesian — graph still additive-Bayesian
    # for confidence, separate paradigm от substrate posteriors)
    rt.graph.bayes_update(node_id, supports=is_positive, strength=1.0)

    # 2. Mark в node.extras для UI display + audit trail
    node.extras["feedback"] = rating
    node.extras["feedback_ts"] = rt.loop.ts
    if note:
        node.extras["feedback_note"] = note

    # 3. Direct valence posterior absorb (kernel-bank — subtractive paradigm)
    target = 0.7 if is_positive else 0.3
    valence_p = rt.substrate.posteriors.get("valence")
    if valence_p is not None:
        valence_p.absorb(target)

    return {
        "ok": True,
        "node_id": node_id,
        "confidence": float(node.confidence),
        "rating": rating,
        "valence_mean": (
            float(valence_p.mean) if valence_p is not None else None
        ),
    }
