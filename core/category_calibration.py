"""Per-category calibration namespaces — substrate's learned per-cat priors.

Holds three keyed running statistics that emerge от user task history:

  1. **Estimation ratio Welford** — `log(actual_minutes / estimated_minutes)`
     online mean+M2 per category. Surfaces «routine usually 1.3× estimate»
     calibration. Used by `task_match.effective_duration_minutes` multiplier
     (currently identity until this lands).

  2. **Contour distribution EMA** — per-category {phys, affect, cogload}
     normalized weight averages. Slow exponential smoothing converges к the
     user's actual «what these tasks cost» distribution. Used by
     `Runtime.suggest_task_power` for contours field auto-fill (currently
     placeholder hardcoded prior).

  3. **Overrun rate EMA** — per-(category, bucket) rolling boolean rate of
     «actual > estimated × overrun_threshold». bucket = peak capacity-pressure
     band от `task_match.state_bucket` (green/yellow/red). Surfaces «under
     high-pressure these task types take longer» learning. Plugs into
     `_task_complexity_bias` (Chunk 5c wiring).

Persisted as one block в the baddle.json bundle alongside ActionLog /
HrvSurpriseTracker — sibling running-state primitives. Pure data; Runtime
calls absorb_* on task complete (Chunk 5c) and queries the projections
when needed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from core.projections import CAPACITY_CONTOURS


# EMA smoothing constant — α=0.05 means «new observation contributes 5%,
# prior 95%». ~20 observations к ≈63% convergence; ~60 к ≈95%. Slow on
# purpose — substrate's «kind of task» distribution shouldn't whip
# на single completion.
DEFAULT_ALPHA = 0.05

# Overrun threshold — `actual > estimated × this` counts as overrun.
# 1.2 = 20% over; tighter than V1's 1.5 (V1 surfaced rare extreme events;
# V2 wants a softer signal that drives bias steadily).
OVERRUN_RATIO = 1.2


@dataclass
class Welford:
    """Online mean + variance accumulator (Welford 1962). Single-pass,
    numerically stable. M2 = Σ(x − mean)² updated incrementally."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def absorb(self, x: float) -> None:
        self.count += 1
        delta = float(x) - self.mean
        self.mean += delta / self.count
        delta2 = float(x) - self.mean
        self.m2 += delta * delta2

    def variance(self) -> float | None:
        if self.count < 2:
            return None
        return self.m2 / (self.count - 1)

    def stdev(self) -> float | None:
        var = self.variance()
        return math.sqrt(var) if var is not None and var >= 0 else None

    def to_dict(self) -> dict:
        return {"count": self.count, "mean": self.mean, "m2": self.m2}

    @classmethod
    def from_dict(cls, d: dict) -> "Welford":
        return cls(
            count=int(d.get("count", 0)),
            mean=float(d.get("mean", 0.0)),
            m2=float(d.get("m2", 0.0)),
        )


@dataclass
class CategoryCalibration:
    """Substrate's per-category learned priors. Three namespaces."""

    # Per-category log-ratio Welford для estimation accuracy.
    estimation_ratio: dict[str, Welford] = field(default_factory=dict)
    # Per-category exponential moving average of {phys, affect, cogload}.
    contours: dict[str, dict[str, float]] = field(default_factory=dict)
    # Per-(category, bucket) rolling overrun rate ∈ [0, 1].
    overrun: dict[tuple[str, str], float] = field(default_factory=dict)

    alpha: float = DEFAULT_ALPHA

    # ── Absorb (called on task complete — Runtime hooks Chunk 5c) ────────

    def absorb_estimation_ratio(
        self, category: str | None, ratio: float,
    ) -> None:
        """Record observed actual/estimated ratio для а category. ratio
        must be > 0 (else dropped — log undefined). Stores в log-space —
        handles asymmetric «1.5× over» vs «0.67× under» symmetrically."""
        try:
            r = float(ratio)
        except (TypeError, ValueError):
            return
        if r <= 0:
            return
        key = category or "_none"
        log_r = math.log(r)
        w = self.estimation_ratio.setdefault(key, Welford())
        w.absorb(log_r)

    def absorb_contours(
        self, category: str | None, contours: dict | None,
    ) -> None:
        """Record observed per-contour distribution. EMA toward observation;
        normalized contour sum required > 0 (else dropped)."""
        if not isinstance(contours, dict):
            return
        try:
            total = sum(
                max(0.0, float(contours.get(c, 0.0))) for c in CAPACITY_CONTOURS
            )
        except (TypeError, ValueError):
            return
        if total <= 0:
            return
        observation = {
            c: max(0.0, float(contours.get(c, 0.0))) / total
            for c in CAPACITY_CONTOURS
        }
        key = category or "_none"
        prior = self.contours.get(key)
        if prior is None:
            # Cold-start: seed directly от observation (avoids slow ramp
            # от arbitrary 0/0/0 init).
            self.contours[key] = dict(observation)
            return
        a = self.alpha
        self.contours[key] = {
            c: (1.0 - a) * float(prior.get(c, 0.0)) + a * observation[c]
            for c in CAPACITY_CONTOURS
        }

    def absorb_overrun(
        self, category: str | None, bucket: str | None, overrun: bool,
    ) -> None:
        """Record overrun (bool) для (category, bucket) slot. EMA toward
        1.0 if True else 0.0."""
        key = (category or "_none", bucket or "_none")
        a = self.alpha
        prior = self.overrun.get(key, 0.0)
        target = 1.0 if overrun else 0.0
        self.overrun[key] = (1.0 - a) * prior + a * target

    # ── Projections (called by suggest_task_power / select / task_match) ─

    def estimation_ratio_stats(self, category: str | None) -> dict | None:
        """{count, mean_log, mean_ratio, stdev_log} or None if not seen.

        mean_ratio = exp(mean_log) — multiplicative «typical» ratio. Use
        in `effective_duration_minutes` to scale base estimate.
        """
        key = category or "_none"
        w = self.estimation_ratio.get(key)
        if w is None or w.count == 0:
            return None
        stdev = w.stdev()
        return {
            "count": w.count,
            "mean_log": w.mean,
            "mean_ratio": math.exp(w.mean),
            "stdev_log": stdev,
        }

    def contour_distribution(
        self, category: str | None, prior: dict | None = None,
        min_samples_for_lean: int = 5,
    ) -> dict[str, float]:
        """Return per-cat contour distribution. Falls back к `prior` if
        no observations yet. `min_samples_for_lean` is а readability
        hint, не hard threshold — even first observation seeds the EMA.
        """
        key = category or "_none"
        seen = self.contours.get(key)
        if seen is None:
            return dict(prior) if prior else {c: 0.0 for c in CAPACITY_CONTOURS}
        return dict(seen)

    def overrun_rate(
        self, category: str | None, bucket: str | None,
    ) -> float:
        """Rolling overrun rate ∈ [0, 1] для slot. 0.0 if not seen."""
        key = (category or "_none", bucket or "_none")
        return float(self.overrun.get(key, 0.0))

    # ── Persistence ──────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return {
            "alpha": self.alpha,
            "estimation_ratio": {
                k: w.to_dict() for k, w in self.estimation_ratio.items()
            },
            "contours": {
                k: dict(v) for k, v in self.contours.items()
            },
            # Tuple keys serialized as «cat|bucket» strings для JSON.
            "overrun": {
                f"{k[0]}|{k[1]}": float(v) for k, v in self.overrun.items()
            },
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CategoryCalibration":
        d = d or {}
        inst = cls(alpha=float(d.get("alpha", DEFAULT_ALPHA)))
        for k, w in (d.get("estimation_ratio") or {}).items():
            inst.estimation_ratio[k] = Welford.from_dict(w)
        for k, v in (d.get("contours") or {}).items():
            if isinstance(v, dict):
                inst.contours[k] = {
                    c: float(v.get(c, 0.0)) for c in CAPACITY_CONTOURS
                }
        for k, v in (d.get("overrun") or {}).items():
            if "|" not in k:
                continue
            cat, bucket = k.split("|", 1)
            try:
                inst.overrun[(cat, bucket)] = float(v)
            except (TypeError, ValueError):
                continue
        return inst


def overrun_from_ratio(ratio: float, threshold: float = OVERRUN_RATIO) -> bool:
    """Convenience: classify а ratio как overrun. ratio = actual/estimated."""
    try:
        return float(ratio) >= float(threshold)
    except (TypeError, ValueError):
        return False
