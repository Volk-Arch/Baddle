"""Per-category fuzzy readiness — substrate's «am I ready for this work?»

Paradigm-fit port of V1 per-category default contours decision (decision
#4 in `planning/v1-goals-task-port-notes.md`). Mirrors the named_state
pattern (`core/projections._named_state_memberships`) — Sugeno-style
fuzzy product over chem axes defining «what state is needed для this
task type».

Two parts compose per category:

  1. **Prior formula** — fuzzy product over chem axes. Substrate's
     intrinsic «work-ready» / «social-ready» / etc. function. Cold-start
     answer (no observations yet).

  2. **Observed kernels** — chem vectors captured at the moment of
     successful completion in this category (refines the prior with
     personal data). Cap N per category; oldest evicted at capacity.

  Readiness at current state = blend of prior formula evaluation +
  Gaussian KDE over observed kernels. Blend weight transitions от
  pure-prior (cold start) к prior+observed mix as observations
  accumulate.

NEVER plant kernel at init — observations create kernels organically
(matches SuppressionPosterior cold-start semantic).

Companion paradigm: surface readiness как **substrate's own awareness**
(«я сейчас в work-ready state» chip), не «substrate diagnoses you should
work now». User chooses; substrate just knows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


# Per-category fuzzy formulas over 5-d chem axes.
# Indexes: [0] DA (gain/drive), [1] 5HT (hyst/stability), [2] NE (aperture/
# arousal), [3] ACh (plasticity/learning), [4] GABA (damping/inhibition).
#
# Each formula returns ∈ [0, 1] as fuzzy product. Semantics human-readable —
# domain experts can edit / argue per axis.
def _near(x: float, target: float, width: float = 0.5) -> float:
    """Sugeno-style triangle peak — 1.0 at target, linear falloff
    к 0 over `width` в either direction. Mirrors core/projections._near."""
    return max(0.0, 1.0 - abs(x - target) / width)


def _formula_work(c) -> float:
    """work: focused engagement — high DA + high 5HT + focused NE +
    low GABA (substrate productive, not retreating)."""
    return c[0] * c[1] * _near(c[2], 0.65) * (1.0 - c[4])


def _formula_creative(c) -> float:
    """creative: exploration — high DA + high plasticity + lower 5HT
    (loosened priors) + mid NE."""
    return c[0] * c[3] * (1.0 - c[1]) * _near(c[2], 0.45)


def _formula_social(c) -> float:
    """social: engaged outward — high NE arousal + DA reward + low
    GABA (open, не withdrawn)."""
    return c[2] * c[0] * (1.0 - c[4])


def _formula_physical(c) -> float:
    """physical: embodied energy — high NE + high DA + stable 5HT (no
    overload, sustained drive)."""
    return c[2] * c[0] * c[1]


def _formula_routine(c) -> float:
    """routine: autopilot mode — high 5HT (stable belief) + high GABA
    (calm) + low NE (no urgency needed)."""
    return c[1] * c[4] * (1.0 - c[2])


def _formula_food(c) -> float:
    """food: rest / nourishment — high GABA + low NE (calm body)."""
    return c[4] * (1.0 - c[2])


def _formula_learning(c) -> float:
    """learning: focused absorption — high plasticity + high 5HT (hold
    belief while updating) + focused NE."""
    return c[3] * c[1] * _near(c[2], 0.65)


def _formula_health(c) -> float:
    """health: exercise/wellness — high NE + high DA + lower 5HT
    (engaged effort, не overly cautious)."""
    return c[2] * c[0] * (1.0 - c[1])


CATEGORY_FORMULAS = {
    "work":     _formula_work,
    "creative": _formula_creative,
    "social":   _formula_social,
    "physical": _formula_physical,
    "routine":  _formula_routine,
    "food":     _formula_food,
    "learning": _formula_learning,
    "health":   _formula_health,
}


CANONICAL_CATEGORIES = tuple(CATEGORY_FORMULAS.keys())


# Defaults — picked structurally, не magic-tuned.
DEFAULT_MAX_PER_CAT = 30      # cap observed kernels per category
DEFAULT_KDE_WIDTH = 0.18      # Gaussian σ для each kernel в chem space
# Blend transition — pure prior at 0 obs → prior+observed mix at full.
# Prior contribution = prior_weight_min + (prior_weight_max - prior_weight_min)
# * exp(-obs_count / prior_decay). Cold start prior=1.0, saturated prior=0.4.
DEFAULT_PRIOR_WEIGHT_MIN = 0.4
DEFAULT_PRIOR_WEIGHT_MAX = 1.0
DEFAULT_PRIOR_DECAY_OBS = 8.0


def _kde_score(observed: list, chem: np.ndarray, width: float) -> float:
    """Mean Gaussian similarity (chem, observed_kernel) over kernels.
    Returns 0 если no observations."""
    if not observed:
        return 0.0
    arr = np.asarray(observed, dtype=float)  # shape (N, 5)
    diffs = arr - chem  # broadcast
    sq = np.sum(diffs * diffs, axis=1)
    sims = np.exp(-sq / (2.0 * width * width))
    return float(np.mean(sims))


@dataclass
class CategoryReadiness:
    """Substrate's «am I ready для this category?» per canonical cat.

    Each category has а prior fuzzy formula evaluated на current chem state,
    blended с KDE over chem vectors observed at successful completion
    moments. Cold start = pure formula; saturates к prior+observed mix.

    Sibling primitive к CategoryCalibration (which captures OUTPUT side —
    contour cost distribution); this is INPUT side — substrate's chem
    readiness signal.
    """

    observed: dict[str, list] = field(default_factory=dict)
    max_per_cat: int = DEFAULT_MAX_PER_CAT
    kde_width: float = DEFAULT_KDE_WIDTH
    prior_weight_min: float = DEFAULT_PRIOR_WEIGHT_MIN
    prior_weight_max: float = DEFAULT_PRIOR_WEIGHT_MAX
    prior_decay_obs: float = DEFAULT_PRIOR_DECAY_OBS

    def absorb(self, category: str | None, chem: np.ndarray | list) -> None:
        """Record current chem state as «substrate was ready during this
        completion» evidence. Drops kernel if no canonical category formula."""
        if category is None:
            return
        if category not in CATEGORY_FORMULAS:
            return
        arr = np.asarray(chem, dtype=float).ravel()[:5]
        if arr.size < 5:
            return
        bucket = self.observed.setdefault(category, [])
        bucket.append(arr.tolist())
        if len(bucket) > self.max_per_cat:
            del bucket[0:len(bucket) - self.max_per_cat]

    def readiness(self, category: str, chem: np.ndarray | list) -> float:
        """Substrate's readiness ∈ [0, 1] для category at given chem state.

        Returns 0.0 для unknown category. Cold-start = pure prior formula;
        as observations accumulate, blended с KDE over observed kernels.
        """
        formula = CATEGORY_FORMULAS.get(category)
        if formula is None:
            return 0.0
        chem_arr = np.asarray(chem, dtype=float).ravel()[:5]
        if chem_arr.size < 5:
            return 0.0
        prior_val = float(formula(chem_arr))
        observed = self.observed.get(category, [])
        n_obs = len(observed)
        # Blend weight — prior dominates cold-start, decays к min.
        prior_w = (
            self.prior_weight_min
            + (self.prior_weight_max - self.prior_weight_min)
            * math.exp(-n_obs / max(1e-9, self.prior_decay_obs))
        )
        observed_w = 1.0 - prior_w
        kde_val = _kde_score(observed, chem_arr, self.kde_width)
        return max(0.0, min(1.0, prior_w * prior_val + observed_w * kde_val))

    def readiness_all(
        self, chem: np.ndarray | list,
        normalize: bool = False,
    ) -> dict[str, float]:
        """Readiness for всех canonical categories at given chem.

        normalize=True → softmax-like rescale к sum 1.0 (drops absolute
        scale; useful когда caller wants share-distribution over
        categories). normalize=False (default) preserves absolute readiness.
        """
        out = {cat: self.readiness(cat, chem) for cat in CANONICAL_CATEGORIES}
        if normalize:
            total = sum(out.values())
            if total > 1e-9:
                out = {k: v / total for k, v in out.items()}
        return out

    def observation_count(self, category: str | None = None) -> int:
        """N observations seen для given cat (or total если None)."""
        if category is None:
            return sum(len(v) for v in self.observed.values())
        return len(self.observed.get(category, []))

    def to_dict(self) -> dict:
        return {
            "max_per_cat": self.max_per_cat,
            "kde_width": self.kde_width,
            "prior_weight_min": self.prior_weight_min,
            "prior_weight_max": self.prior_weight_max,
            "prior_decay_obs": self.prior_decay_obs,
            "observed": {
                k: [list(v) for v in obs_list]
                for k, obs_list in self.observed.items()
            },
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CategoryReadiness":
        d = d or {}
        inst = cls(
            max_per_cat=int(d.get("max_per_cat", DEFAULT_MAX_PER_CAT)),
            kde_width=float(d.get("kde_width", DEFAULT_KDE_WIDTH)),
            prior_weight_min=float(d.get("prior_weight_min", DEFAULT_PRIOR_WEIGHT_MIN)),
            prior_weight_max=float(d.get("prior_weight_max", DEFAULT_PRIOR_WEIGHT_MAX)),
            prior_decay_obs=float(d.get("prior_decay_obs", DEFAULT_PRIOR_DECAY_OBS)),
        )
        for cat, obs_list in (d.get("observed") or {}).items():
            if cat not in CATEGORY_FORMULAS:
                continue
            inst.observed[cat] = [list(v) for v in obs_list if len(v) >= 5]
        return inst
