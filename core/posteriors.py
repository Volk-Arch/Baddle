"""Posteriors module — public API after workstream c.2 + c.3 rewrite.

**As of 2026-05-16:** `BaddleAxisPosterior` (additive Bayesian
mean/variance per axis) DELETED. Replaced by `SuppressionPosterior`
(kernel-bank inhibition field) per `docs/diffusion-paradigm.md` § c.2
+ `docs/fep-subtractive-derivation.md` § 7.4.

This module now hosts only paradigm-agnostic primitives:
- prior loader (`median_baddle.json` → axis priors + sensor weights)
- sensor correlation tracker (Welford online Pearson r)
- multi-source aggregation (sensor → weighted observation)
- `make_default_posteriors` → SuppressionPosterior bank

Removed:
- `BaddleAxisPosterior` class — replaced by SuppressionPosterior
- `_AXIS_FLOORS` / `_AXIS_CEILINGS` / `_axis_bounds` — Layer 1 anti-
  attractor floor (additive frame need); subtractive paradigm makes
  attractors structurally hard к form, floors redundant
- `personal_threshold` — derived от BaddleAxisPosterior.safe_ci_width,
  use direct `posterior.safe_ci_width()` instead
- `bayesian_update` — Gaussian conjugate, callers refactored к
  `SuppressionPosterior.absorb(target)` directly
- `bias_from_posteriors` — additive-frame bias field projection.
  Subtractive frame (c.3): substrate dynamics consume posteriors directly
  via inhibition gradients в `core.diffusion_dynamics.denoising_step`.
"""
from __future__ import annotations

import json
import math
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


# ── Sensor value normalisation ────────────────────────────────────────────
#
# Sensor readings emit в native units (raw ms, ratios, counts). Posteriors
# expect normalised values в chem-axis range [0, 1]. Pre-aggregation
# normalisation prevents kernels from forming at out-of-range positions
# (e.g. hrv_rmssd=30ms leaked к kernel @ chem=30 — out of [0, 1.5] clamp).
# Per-sensor functions defined for those with non-[0,1] native ranges;
# unknown sensors default к clamp01 (assume already normalised).


def _normalise_hrv_rmssd(v: float) -> float:
    """HRV RMSSD raw ms (10-80 typical adults) → [0, 1] axis position.
    Linear cap at 80ms (Shaffer & Ginsberg 2017 upper inter-quartile)."""
    return max(0.0, min(1.0, float(v) / 80.0))


def _normalise_hrv_stress(v: float) -> float:
    """LF/HF ratio (0-5+ typical) → [0, 1]. tanh(v/2) — parasympathetic
    (v≈0) maps к 0, balanced (v≈1) к ~0.46, sympathetic (v≥3) к ~0.9+."""
    return max(0.0, min(1.0, math.tanh(float(v) / 2.0))) if v > 0 else 0.0


_SENSOR_NORMALISATION = {
    "hrv_rmssd": _normalise_hrv_rmssd,
    "hrv_stress": _normalise_hrv_stress,
    # Other sensors emit native [0, 1] values: hrv_coherence (HeartMath
    # convention), event-rate proxies (engagement_signal / feedback_accept_
    # rate / etc.), sentiment values, etc. Default normaliser clamps к
    # [0, 1] — graceful if a value drifts outside.
}


def normalise_sensor_value(sensor_name: str, value: float) -> float:
    """Map raw sensor reading к axis [0, 1] range. Per-sensor transforms
    for non-normalised native units (HRV ms, LF/HF ratio); default = clamp01.
    """
    fn = _SENSOR_NORMALISATION.get(sensor_name)
    if fn is not None:
        return fn(value)
    return max(0.0, min(1.0, float(value)))


# ── Multi-source aggregation ──────────────────────────────────────────────


def aggregate_multi_source(
    observations: dict,
    axis_name: str,
    correlation_tracker: Optional[SensorCorrelationTracker] = None,
) -> Optional[tuple[float, float]]:
    """Weighted aggregate observations → (obs, obs_var) for SuppressionPosterior.

    Sensor values normalised к [0, 1] axis range via `normalise_sensor_value`
    before weighting. Prevents kernel positions от leaking out of chem-axis
    bounds (раньше hrv_rmssd raw ms feeds → kernel @ chem=30+).

    Returns:
        (obs_mean, obs_var) если хотя бы один sensor с positive weight для axis;
        None иначе (posterior не обновляется).

    Math:
        obs_mean = Σ w_i × normalise(value_i) / Σ w_i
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
        normalised = normalise_sensor_value(sensor_name, value)
        weighted_sum += normalised * w
        total_weight += w
    if total_weight <= 0:
        return None
    return weighted_sum / total_weight, 1.0 / total_weight


# ── Default posteriors bank ────────────────────────────────────────────────


def make_default_posteriors() -> dict:
    """Build dict с posteriors для всех chem + aux axes, cold-start от prior.

    Workstream c.2: returns SuppressionPosterior bank (kernel-bank inhibition
    field per axis), replacing the old BaddleAxisPosterior (additive
    Bayesian mean/variance). Same dict shape; same `.mean` / `.variance` /
    `.evidence_count` external read API; absorb-semantic для observations.
    """
    from .state_vector import CHEM_AXES, AUX_AXES
    from .suppression_posterior import SuppressionPosterior
    # ⚠ Footgun: the aux posteriors («valence»/«agency») live in the SENSOR domain
    # — median-person sentiment normalised к [0,1], prior centre 0.5, observations
    # clamped к [0,1] (`normalise_sensor_value`). They are NOT the substrate's FELT
    # aux (`state.aux[0]` ∈ [−1,1], governed by felt_sense): same name, DIFFERENT
    # subsystem (user-input estimate vs substrate self-state). Don't «fix» the [0,1]
    # scale to match aux — they're deliberately separate (cf. the three coherences).
    # Since 2026-06-11 aux banks exert NO SDE force (recognition/readout only:
    # capacity affect-pressure, Q precision, diary) — the [0,1]-domain kernels were
    # being consumed as repellents AT [−1,1] aux positions, dragging neutral mood
    # down (the c.2 absorb swap had inverted the additive-era «nudge toward»).
    return {
        name: SuppressionPosterior.from_prior(name)
        for name in CHEM_AXES + AUX_AXES
    }
