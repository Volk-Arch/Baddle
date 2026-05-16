"""Capacity policy — substrate sync_regime → response policy.

V1 kept a `POLICY_TABLE` keyed by **loop label** (R1_Flow / R2_Stress /
B1_Homeostasis / B3_Recovery — its 5-contour loop engine's argmax). V2's
`sync_regime` projection already subsumes that dominant-loop concept:
R1_Flow ≈ FLOW, R2_Stress ≈ PROTECT, B1/B3 ≈ REST/CONFESS. So V2 keys the
table by `sync_regime` directly — no separate loop engine (V1's full
activation-function + lateral-inhibition + Welford machinery is «maybe V4»
per V3 merger plan).

Each policy entry routes LLM behaviour per regime:
  - `tone`        — system-prompt disposition hint (focused / calm / gentle)
  - `budget_mode` — deliberate-LLM budget bracket → BUDGET_MAP → max_iter cap
  - `filter_urgency_floor` — minimum signal urgency to surface (consumer:
    dispatcher / signal emission — wired by a later chunk)

`get_policy` accepts a reserved `dominant_loop` arg for a future finer
sub-key; it is unused for now (sync_regime carries the signal).

Per V3 merger plan Phase 3c + V1 capacity/policy_router.py.
"""

from __future__ import annotations

from core.projections import SYNC_REGIMES

# sync_regime → response policy. Mapped from V1's loop-keyed POLICY_TABLE:
#   FLOW    ← R1_Flow        — substrate amplifying, give it room
#   REST    ← B3_Recovery    — both winding down, surface only the urgent
#   PROTECT ← R2_Stress      — overload / counter-wave, keep it short + gentle
#   CONFESS ← apathy region  — Baddle slows к the user, moderate gentle depth
#
# `filter_urgency_floor` values are domain calibration (per-regime
# monotonic gate), не paradigm threshold. REST > PROTECT > CONFESS > FLOW
# ordering reflects substrate's «curation aggression» per state.
POLICY_TABLE: dict[str, dict] = {
    "FLOW": {
        "tone": "focused",
        "budget_mode": "expanded",
        "filter_urgency_floor": 0.30,
    },
    "REST": {
        "tone": "calm",
        "budget_mode": "recovery",
        "filter_urgency_floor": 0.70,
    },
    "PROTECT": {
        "tone": "gentle",
        "budget_mode": "minimal",
        "filter_urgency_floor": 0.60,
    },
    "CONFESS": {
        "tone": "gentle",
        "budget_mode": "derived",
        "filter_urgency_floor": 0.50,
    },
}

# budget_mode → max iterations for a deliberate-LLM loop (Runtime.think).
# expanded = no cap below the plan's max_iter=50 default; recovery / minimal
# keep the loop short when the substrate is resting / defensive.
BUDGET_MAP: dict[str, int] = {
    "expanded": 50,
    "derived": 16,
    "minimal": 8,
    "recovery": 5,
}


def get_policy(sync_regime: str, dominant_loop: str | None = None) -> dict:
    """Look up the response policy for a substrate `sync_regime`, optionally
    refined by the `dominant_loop`.

    The base policy comes from `sync_regime`. When `dominant_loop` reads
    `R2_Stress` but the regime is the unguarded `FLOW` — e.g. a FLOW
    chem-state sitting over a short_wave HRV carrier, so the body is
    aroused even though the cognitive state looks fine — the policy is
    refined down к PROTECT (V1's R2_STRESS_VARIANTS pattern: the loop
    catches arousal the coarse regime missed). A `refined_from` key marks
    a refined policy. Unknown regimes fall back to FLOW.
    """
    if dominant_loop == "R2_Stress" and sync_regime == "FLOW":
        refined = dict(POLICY_TABLE["PROTECT"])
        refined["refined_from"] = "FLOW"
        return refined
    return dict(POLICY_TABLE.get(sync_regime, POLICY_TABLE["FLOW"]))


def policy_max_iter(
    sync_regime: str, requested: int, dominant_loop: str | None = None,
) -> int:
    """Cap a deliberate-LLM iteration budget by the regime's policy.

    The (optionally `dominant_loop`-refined) policy's `budget_mode` →
    BUDGET_MAP → a hard cap; the effective budget is `min(requested, cap)`.
    PROTECT / REST keep the loop short (the substrate is defensive /
    resting — don't grind); FLOW lets the caller's full request through.
    """
    policy = get_policy(sync_regime, dominant_loop)
    cap = BUDGET_MAP.get(policy["budget_mode"], BUDGET_MAP["expanded"])
    return max(1, min(int(requested), cap))
