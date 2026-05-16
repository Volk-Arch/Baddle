"""Posteriors module — public API after workstream c.2 rewrite.

**As of 2026-05-16:** `BaddleAxisPosterior` (additive Bayesian
mean/variance per axis) DELETED. Replaced by `SuppressionPosterior`
(kernel-bank inhibition field) per `docs/diffusion-paradigm.md` § c.2
+ `docs/fep-subtractive-derivation.md` § 7.4.

This module now hosts only paradigm-agnostic primitives:
- prior loader (`median_baddle.json` → axis priors + sensor weights)
- sensor correlation tracker (Welford online Pearson r)
- multi-source aggregation (sensor → weighted observation)
- `make_default_posteriors` → SuppressionPosterior bank
- `bias_from_posteriors` → bias-field projection (reads `.mean` compat)

Removed:
- `BaddleAxisPosterior` class — replaced by SuppressionPosterior
- `_AXIS_FLOORS` / `_AXIS_CEILINGS` / `_axis_bounds` — Layer 1 anti-
  attractor floor (additive frame need); subtractive paradigm makes
  attractors structurally hard к form, floors redundant
- `personal_threshold` — derived от BaddleAxisPosterior.safe_ci_width,
  use direct `posterior.safe_ci_width()` instead
- `bayesian_update` — Gaussian conjugate, callers refactored к
  `SuppressionPosterior.absorb(target)` directly
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


# CLT minimum для switch с literature prior на observed correlation.
# До 30 paired observations Pearson r estimate ненадёжный.
_CORRELATION_CLT_MIN = 30


# ── Median-person prior loader ────────────────────────────────────────────
#
# Public norms shipped в `core/median_baddle.json` рядом с этим модулем.

_PRIOR_FILE = Path(__file__).parent / "median_baddle.json"
_PRIOR_CACHE: Optional[dict] = None


def _load_prior() -> dict:
    """Load median_baddle.json once. Returns dict с axes + sensor_reliability."""
    global _PRIOR_CACHE
    if _PRIOR_CACHE is not None:
        return _PRIOR_CACHE
    if not _PRIOR_FILE.exists():
        return {"axes": {}, "sensor_reliability": {}}
    _PRIOR_CACHE = json.loads(_PRIOR_FILE.read_text(encoding="utf-8"))
    return _PRIOR_CACHE


def reset_prior_cache() -> None:
    """Test hook — заставить _load_prior() перечитать файл."""
    global _PRIOR_CACHE
    _PRIOR_CACHE = None


def set_prior_cache(data: dict) -> None:
    """Test hook — override prior с custom dict (избегает file I/O в тестах)."""
    global _PRIOR_CACHE
    _PRIOR_CACHE = data


def get_axis_prior(axis_name: str) -> tuple[float, float]:
    """Returns (mean, variance) cold-start prior для axis.

    Default (0.5, 1.0) — wide CI посередине unit interval — если axis не
    зарегистрирован в файле.
    """
    data = _load_prior()
    entry = (data.get("axes") or {}).get(axis_name)
    if not entry:
        return 0.5, 1.0
    return float(entry.get("mean", 0.5)), float(entry.get("variance", 1.0))


def get_sensor_weight(sensor_name: str, axis_name: str) -> float:
    """Reliability weight sensor'а для конкретного axis (literature prior).

    1.0 — primary, 0.3-0.6 — proxy, 0.0 — irrelevant. Default 0.0 если sensor
    или axis не в файле — sensor игнорируется в aggregator.
    """
    data = _load_prior()
    sensor = (data.get("sensor_reliability") or {}).get(sensor_name) or {}
    return float(sensor.get(axis_name, 0.0))


def get_primary_sensor(axis_name: str) -> Optional[str]:
    """Return sensor с наибольшим literature-prior weight для axis (= primary)."""
    data = _load_prior()
    sensor_rel = data.get("sensor_reliability") or {}
    best: Optional[str] = None
    best_w = 0.0
    for sensor, mapping in sensor_rel.items():
        if not isinstance(mapping, dict):
            continue
        w = float(mapping.get(axis_name, 0.0))
        if w > best_w:
            best_w = w
            best = sensor
    return best


def effective_sensor_weight(
    sensor_name: str,
    axis_name: str,
    tracker: Optional["SensorCorrelationTracker"] = None,
) -> float:
    """Open Q #6: weight = max(literature_prior, |observed_correlation|).

    Если `tracker` provided и observed correlation между sensor и primary
    axis sensor sufficient samples (>= CLT minimum) — использует
    max(prior, |corr|). Иначе fallback на literature prior.
    """
    prior = get_sensor_weight(sensor_name, axis_name)
    if tracker is None or prior <= 0:
        return prior
    primary = get_primary_sensor(axis_name)
    if primary is None or sensor_name == primary:
        return prior
    corr = tracker.correlation(sensor_name, primary)
    if corr is None:
        return prior
    return max(prior, abs(corr))


# ── Online correlation tracker (Open Q #6) ────────────────────────────────


@dataclass
class SensorCorrelationTracker:
    """Welford online Pearson correlation между всеми sensor pairs.

    Resolution Open Q #6: proxy weights derived from observed correlation
    вместо free literature prior. Paradigm-agnostic — survives c rewrite.
    """
    n: dict = field(default_factory=dict)
    mean_a: dict = field(default_factory=dict)
    mean_b: dict = field(default_factory=dict)
    M2_a: dict = field(default_factory=dict)
    M2_b: dict = field(default_factory=dict)
    M2_ab: dict = field(default_factory=dict)

    @staticmethod
    def _key(a: str, b: str) -> tuple[str, str]:
        return (a, b) if a < b else (b, a)

    def update(self, observations: dict) -> None:
        """Update running moments для всех sensor pairs в this observation set."""
        sensors = sorted(observations.keys())
        for i, a in enumerate(sensors):
            va = float(observations[a])
            for b in sensors[i + 1:]:
                vb = float(observations[b])
                key = (a, b)  # already sorted
                n = self.n.get(key, 0) + 1
                self.n[key] = n
                ma_old = self.mean_a.get(key, 0.0)
                mb_old = self.mean_b.get(key, 0.0)
                delta_a = va - ma_old
                delta_b = vb - mb_old
                ma_new = ma_old + delta_a / n
                mb_new = mb_old + delta_b / n
                self.mean_a[key] = ma_new
                self.mean_b[key] = mb_new
                self.M2_a[key] = self.M2_a.get(key, 0.0) + delta_a * (va - ma_new)
                self.M2_b[key] = self.M2_b.get(key, 0.0) + delta_b * (vb - mb_new)
                self.M2_ab[key] = self.M2_ab.get(key, 0.0) + delta_a * (vb - mb_new)

    def correlation(self, a: str, b: str) -> Optional[float]:
        """Pearson r ∈ [-1, 1] для sensor pair, или None если < CLT minimum."""
        key = self._key(a, b)
        n = self.n.get(key, 0)
        if n < _CORRELATION_CLT_MIN:
            return None
        m2a = self.M2_a.get(key, 0.0)
        m2b = self.M2_b.get(key, 0.0)
        if m2a <= 0 or m2b <= 0:
            return None
        return self.M2_ab.get(key, 0.0) / ((m2a * m2b) ** 0.5)

    def to_dict(self) -> dict:
        def encode(d):
            return {f"{k[0]}||{k[1]}": v for k, v in d.items()}
        return {
            "n": encode(self.n),
            "mean_a": encode(self.mean_a),
            "mean_b": encode(self.mean_b),
            "M2_a": encode(self.M2_a),
            "M2_b": encode(self.M2_b),
            "M2_ab": encode(self.M2_ab),
        }

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "SensorCorrelationTracker":
        if not d:
            return cls()

        def decode(raw: dict) -> dict:
            out = {}
            for k, v in (raw or {}).items():
                parts = k.split("||")
                if len(parts) == 2:
                    out[(parts[0], parts[1])] = v
            return out
        return cls(
            n=decode(d.get("n", {})),
            mean_a=decode(d.get("mean_a", {})),
            mean_b=decode(d.get("mean_b", {})),
            M2_a=decode(d.get("M2_a", {})),
            M2_b=decode(d.get("M2_b", {})),
            M2_ab=decode(d.get("M2_ab", {})),
        )


# ── Multi-source aggregation ──────────────────────────────────────────────


def aggregate_multi_source(
    observations: dict,
    axis_name: str,
    correlation_tracker: Optional[SensorCorrelationTracker] = None,
) -> Optional[tuple[float, float]]:
    """Weighted aggregate observations → (obs, obs_var) for SuppressionPosterior.

    Returns:
        (obs_mean, obs_var) если хотя бы один sensor с positive weight для axis;
        None иначе (posterior не обновляется).

    Math:
        obs_mean = Σ w_i × value_i / Σ w_i
        obs_var  = 1 / Σ w_i
    """
    if not observations:
        return None
    weighted_sum = 0.0
    total_weight = 0.0
    for sensor_name, value in observations.items():
        w = effective_sensor_weight(sensor_name, axis_name, correlation_tracker)
        if w <= 0:
            continue
        weighted_sum += float(value) * w
        total_weight += w
    if total_weight <= 0:
        return None
    return weighted_sum / total_weight, 1.0 / total_weight


# ── Posteriors → Bias field (для energy landscape) ────────────────────────


def bias_from_posteriors(posteriors: dict) -> np.ndarray:
    """Map posterior means to bias vector matching StateVector layout.

    Layout: chem (5) + aux (3) → posterior means (in CHEM_AXES + AUX_AXES order);
    body cos/sin (6) → 0 (oscillator phases have no Bayesian bias).

    Returns array shape (StateVector.n_units(),).
    Posteriors dict keys что отсутствуют → 0 для that slot.

    Reads `posterior.mean` compat property — works с SuppressionPosterior
    (weighted-mean of kernel bank) so no change needed на projection side
    после c.2 rewrite. c.5 may rewrite this fundamentally если subtractive
    «bias» concept differs.
    """
    from .state_vector import CHEM_AXES, AUX_AXES, StateVector
    bias = np.zeros(StateVector.n_units())
    for i, name in enumerate(CHEM_AXES + AUX_AXES):
        if name in posteriors:
            bias[i] = posteriors[name].mean
    return bias


def make_default_posteriors() -> dict:
    """Build dict с posteriors для всех chem + aux axes, cold-start от prior.

    Workstream c.2: returns SuppressionPosterior bank (kernel-bank inhibition
    field per axis), replacing the old BaddleAxisPosterior (additive
    Bayesian mean/variance). Same dict shape; same `.mean` / `.variance` /
    `.evidence_count` external read API; absorb-semantic для observations.
    """
    from .state_vector import CHEM_AXES, AUX_AXES
    from .suppression_posterior import SuppressionPosterior
    return {
        name: SuppressionPosterior.from_prior(name)
        for name in CHEM_AXES + AUX_AXES
    }
