"""Starter personas — an optional cold-start POSTURE, not lived experience.

A fresh substrate is honestly flat: empty kernel banks → no lean, «we've only just
met» (bootstrap-honesty). That is the right default, but it's also a brutal first-run
funnel. A *persona* gives the cold substrate a starting POSTURE — a gentle chem-lean
toward a named-state — by seeding a few MODEST inhibition kernels at the chem regions
the posture AVOIDS (subtractive: inhibition there → the SDE drifts toward the
complement). It then washes out as real observations accumulate: the seed is light
(weight ≈ a handful of absorbs), so within a session of use the lived signal dominates.

⊙ Honesty boundary (why this doesn't violate bootstrap-honesty): a persona biases ONLY
the chem posture — `phase_memory` (episodic) and `action_log` stay empty, so the
substrate has no fabricated experience to claim. It starts *leaning a certain way*, not
*remembering a past it never had*. The user picks one at first boot (or «чистый лист» =
no seed, the honest cold-start).

This is the «per-profile kernel-bank seeds (Аналитик / Творец)» item from
diffusion-paradigm.md (was paused). Mechanism = the existing posterior `absorb`; no new
dynamics. Verify with `scripts/persona_probe.py` (each persona drifts to its named-state).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from core.soul import Substrate


# A persona = the chem positions it AVOIDS; an inhibition kernel there makes the
# subtractive SDE drift toward the opposite (the posture's preferred region). Read each
# against the named-state formulas (core/projections._named_state_memberships):
#   focus   = near(aperture,0.85)·(1−hyst)·near(plasticity,0.4)   → high NE, low-mid ACh
#   explore = plasticity·(1−aperture)·near(gain,0.6)              → high ACh, low NE
#   stable  = hyst·damping·(1−aperture)                           → high 5HT, high GABA
# axes: gain(DA) · hyst(5HT) · aperture(NE) · plasticity(ACh) · damping(GABA), range [0,1.5].
PERSONAS: dict[str, dict] = {
    "analyst": {        # «Аналитик» — focus / precision: sharp, narrow, low-plastic
        "label": "Аналитик",
        "blurb": "сфокусированный, точный — узкий конус, держит частоту",
        "avoid": {"aperture": 0.20, "plasticity": 1.05},   # push NE up, ACh down → focus
    },
    "creator": {        # «Творец» — explore / insight: open, divergent, plastic
        "label": "Творец",
        "blurb": "открытый, ассоциативный — широкий конус, легко уходит вбок",
        "avoid": {"plasticity": 0.20, "aperture": 1.05},   # push ACh up, NE down → explore
    },
    "calm": {           # «Спокойный» — stable / rest: grounded, low-arousal
        "label": "Спокойный",
        "blurb": "устойчивый, неспешный — длинная несущая, низкий арузал",
        "avoid": {"hyst": 0.20, "damping": 0.20},          # push 5HT + GABA up → stable
    },
}

# Absorbs per avoided position. Saturating weight ≈ 1−(1−1/30)^N; N=20 → ≈0.49 — a real
# lean, but well under a learned conviction, so lived observations overtake it with use.
_SEED_ABSORBS: int = 20


def list_personas() -> list[dict]:
    """UI-facing catalogue — id + label + blurb (no chem internals)."""
    return [{"id": pid, "label": p["label"], "blurb": p["blurb"]}
            for pid, p in PERSONAS.items()]


def seed_persona(substrate: "Substrate", persona_id: str) -> bool:
    """Seed `substrate`'s chem posteriors with a persona's posture. Returns False for an
    unknown id. Idempotent-ish: absorbing at the same centre strengthens the one kernel
    (merge), so re-seeding deepens rather than duplicates. Only the chem axes are touched;
    episodic memory stays empty (honesty). Best applied to a COLD substrate — on a warm
    one it just nudges, the lived banks dominate."""
    p = PERSONAS.get(str(persona_id))
    if p is None:
        return False
    for axis, avoid_pos in p["avoid"].items():
        post = substrate.posteriors.get(axis)
        if post is None:
            continue
        for _ in range(_SEED_ABSORBS):
            post.absorb(float(avoid_pos))
    return True
