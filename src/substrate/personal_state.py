"""BaddleAxisPosterior — Bayesian posterior для substrate primitives (Rule 9).

См. [docs/architecture-rules.md § Правило 9](../docs/architecture-rules.md) +
[docs/continuous-substrate.md § Personal substrate layer](../docs/continuous-substrate.md).

Substrate axis = `(mean, variance, evidence_count)` — distribution, не
stored constant. Cold start = median-person prior из
`data/median_baddle.json`; convergence к personal через online Bayesian
update пропорциональный evidence quality.

System знает variance → знает где не уверена. Compensation triggers
держатся conservative при wide CI; tight gate когда posterior сошёлся.

## Math

Gaussian conjugate update (один observation):

    posterior_precision = prior_precision + obs_precision
    posterior_var       = 1 / posterior_precision
    posterior_mean      = posterior_var × (prior_mean × prior_prec + obs × obs_prec)

Multi-source aggregation (несколько available sensors → один pseudo-obs):

    obs_mean = Σ w_i × value_i / Σ w_i
    obs_var  = 1 / Σ w_i

Высокая reliability primary sensor'а (weight ~1.0) → низкая obs_var →
posterior сужается быстро. Только proxies (weights 0.3-0.6) → высокая
obs_var → wider CI, evidence накапливается медленнее.
"""
from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional


# Recovery tracking constants (Slice 0g): how много recovery events
# нужно для valid personal_τ estimate; max буфер.
_RECOVERY_MIN_SAMPLES = 3
_RECOVERY_BUFFER_SIZE = 20
# Deviation detection — sustained-signal approach (counts consecutive obs):
_DEVIATION_OBS_SIGMA_HIGH = 2.0    # obs > 2σ from posterior_mean = deviating
_DEVIATION_OBS_SIGMA_LOW = 1.0     # obs < 1σ = calm
_DEVIATION_PERSIST_COUNT = 3       # 3 consecutive deviating → entry
_RECOVERY_PERSIST_COUNT = 3        # 3 consecutive calm → exit

# CLT minimum для switch с prior floor на pure posterior σ.
# До 30 observations posterior variance estimate ненадёжный (Central Limit
# Theorem requires ≥30 для normal approximation). Open Q #7 resolution.
_CLT_MIN_EVIDENCE = 30


# ── Anti-attractor structural floors (Wave 4 Layer 1) ─────────────────────
#
# Architectural floors на posterior mean per axis. Posterior cannot drift
# below floor regardless of input. Defends against pathological attractor
# capture — e.g. sustained depressive input pulling DA → 0 permanently.
#
# Floors apply только к axes где низкое значение = pathological collapse.
# aperture/hyst/plasticity не floored — natural attractors могут require
# low values (focus state = narrow aperture, etc.).
#
# Spec: docs/wave-paradigm.md § Anti-attractor invariants Layer 1.
#
_AXIS_FLOORS = {
    "gain": 0.15,           # DA — minimum engagement (anti-depression)
    "damping": 0.15,        # GABA capacity for novelty
}


# ── Median-person prior loader ────────────────────────────────────────────
#
# Public norms (HRV, RT, etc.) shipped в `src/substrate/median_baddle.json`
# рядом с этим модулем (read-only, version-controlled). Структура:
#
#   {
#     "axes": {
#       "<axis_name>": {
#         "mean": float [0, 1],
#         "variance": float (>0),
#         "source": "<citation note>"
#       }
#     },
#     "sensor_reliability": {
#       "<sensor_name>": {
#         "<axis_name>": float [0, 1]   # weight 1.0 = primary, 0.3-0.6 = proxy
#       }
#     }
#   }
#
# Tests могут override через monkey-patching `_PRIOR_CACHE` напрямую.

from pathlib import Path
from ..utils import clamp01

_PRIOR_FILE = Path(__file__).parent / "median_baddle.json"
_PRIOR_CACHE: Optional[dict] = None


def _load_prior() -> dict:
    """Load median_baddle.json once. Returns dict с axes + sensor_reliability."""
    global _PRIOR_CACHE
    if _PRIOR_CACHE is not None:
        return _PRIOR_CACHE
    if not _PRIOR_FILE.exists():
        # Fallback — wide-prior на всех axes, no sensor weights. Не должно
        # хапнуть в production где файл shipped с пакетом.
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
    зарегистрирован в файле. Это conservative fallback: posterior dominates
    quickly с любой evidence.
    """
    data = _load_prior()
    entry = (data.get("axes") or {}).get(axis_name)
    if not entry:
        return 0.5, 1.0
    return float(entry.get("mean", 0.5)), float(entry.get("variance", 1.0))


def get_sensor_weight(sensor_name: str, axis_name: str) -> float:
    """Reliability weight sensor'а для конкретного axis (literature prior).

    1.0 — primary (HRV coherence для hyst), 0.3-0.6 — proxy (response
    latency для hyst), 0.0 — irrelevant. Default 0.0 если sensor или axis
    не в файле — sensor игнорируется в aggregator.

    Open Q #6 resolution: для observed-correlation-derived weights см.
    `effective_sensor_weight(sensor, axis, tracker)`.
    """
    data = _load_prior()
    sensor = (data.get("sensor_reliability") or {}).get(sensor_name) or {}
    return float(sensor.get(axis_name, 0.0))


def get_primary_sensor(axis_name: str) -> Optional[str]:
    """Return sensor с наибольшим literature-prior weight для axis (= primary).

    Используется correlation-derived weighting (Open Q #6): proxy sensor
    weight адаптируется по observed correlation с primary sensor.
    """
    data = _load_prior()
    sensor_rel = data.get("sensor_reliability") or {}
    best: Optional[str] = None
    best_w = 0.0
    for sensor, mapping in sensor_rel.items():
        # Skip non-dict entries (e.g. `_meta` string explanation в json).
        if not isinstance(mapping, dict):
            continue
        w = float(mapping.get(axis_name, 0.0))
        if w > best_w:
            best_w = w
            best = sensor
    return best


def effective_sensor_weight(sensor_name: str, axis_name: str,
                              tracker: Optional["SensorCorrelationTracker"] = None,
                              ) -> float:
    """Open Q #6 resolution: weight = max(literature_prior, |observed_correlation|).

    Если `tracker` provided и observed correlation между sensor и primary
    axis sensor sufficient samples (`>= CLT minimum`) — использует
    `max(prior, |corr|)`. Иначе fallback на literature prior. Floor от
    prior гарантирует что proxy не disable'ится noisy correlation на
    маленькой выборке.

    Primary sensor (weight=1.0) → возвращает prior unchanged (он сам себе
    correlation, тривиально 1.0).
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


# ── Bayesian update primitive ──────────────────────────────────────────────

def bayesian_update(prior_mean: float, prior_var: float,
                    obs: float, obs_var: float) -> tuple[float, float]:
    """Gaussian conjugate update. Posterior precision = sum of precisions.

    Args:
        prior_mean / prior_var: текущий posterior до update.
        obs / obs_var: новое observation + его noise variance.
                       Reliability sensor'а ↑ → obs_var ↓.

    Returns:
        (new_mean, new_var) — обновлённый posterior. При degenerate
        variance (≤0) возвращает prior unchanged.
    """
    if prior_var <= 0 or obs_var <= 0:
        return prior_mean, prior_var
    prior_prec = 1.0 / prior_var
    obs_prec = 1.0 / obs_var
    new_prec = prior_prec + obs_prec
    new_var = 1.0 / new_prec
    new_mean = new_var * (prior_mean * prior_prec + obs * obs_prec)
    return new_mean, new_var


# ── Online correlation tracker (Open Q #6) ────────────────────────────────

# CLT minimum для switch с literature prior на observed correlation.
# До 30 paired observations Pearson r estimate ненадёжный.
_CORRELATION_CLT_MIN = 30


@dataclass
class SensorCorrelationTracker:
    """Welford online Pearson correlation между всеми sensor pairs.

    На каждое multi-sensor observation update'ит running moments для всех
    `(a, b)` pair. Correlation derived from accumulated moments по запросу.

    Resolution Open Q #6 (docs/continuous-substrate.md): proxy weights
    derived from observed correlation вместо free literature prior.
    """
    n: dict = field(default_factory=dict)            # (a, b) → count
    mean_a: dict = field(default_factory=dict)       # (a, b) → running mean a
    mean_b: dict = field(default_factory=dict)       # (a, b) → running mean b
    M2_a: dict = field(default_factory=dict)         # (a, b) → Σ (xa - μa)²
    M2_b: dict = field(default_factory=dict)         # (a, b) → Σ (xb - μb)²
    M2_ab: dict = field(default_factory=dict)        # (a, b) → Σ (xa - μa)(xb - μb)

    @staticmethod
    def _key(a: str, b: str) -> tuple[str, str]:
        """Canonical ordering для symmetric pair lookup."""
        return (a, b) if a < b else (b, a)

    def update(self, observations: dict) -> None:
        """Update running moments для всех sensor pairs в this observation set.

        Welford's online algorithm — numerically stable для streaming data.
        """
        sensors = sorted(observations.keys())
        for i, a in enumerate(sensors):
            va = float(observations[a])
            for b in sensors[i + 1:]:
                vb = float(observations[b])
                key = (a, b)  # already sorted
                n = self.n.get(key, 0) + 1
                self.n[key] = n
                # Welford update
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
        """Pearson r ∈ [-1, 1] для sensor pair, или None если < CLT minimum.

        Returns None также если одна из variance выродилась (constant signal).
        """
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
        """Serialize для persistence — keys как «a||b» (JSON-friendly)."""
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
        """Restore из serialized dict. None / empty → fresh tracker."""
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


# ── Personal threshold derivation (Slice 5h) ──────────────────────────────


def personal_threshold(posterior: "BaddleAxisPosterior",
                        fallback: float,
                        direction: str = "below",
                        min_evidence: int = _CLT_MIN_EVIDENCE,
                        spread_k: float = 0.5) -> float:
    """Personal-derived "below/above typical" threshold для capacity gates.

    Open Q #6/#7 pattern (auto-calibration): hardcoded median-person
    `CAPACITY_PHYS_COHERENCE_MIN = 0.5` etc. — это «below 50% baseline = pressure»
    для среднего человека. Personal version — `below personal baseline =
    pressure`. Identity (returns `fallback`) до evidence_count >= CLT minimum.

    Args:
        posterior: BaddleAxisPosterior с personal_baseline (mean) + uncertainty (var).
        fallback: hardcoded prior threshold (cold start).
        direction:
            "below" — low values bad (e.g. coherence, dopamine).
                      Threshold = mean - spread_k × safe_ci_width
                      (current value below this → pressure).
            "above" — high values bad (e.g. burnout, cogload).
                      Threshold = mean + spread_k × safe_ci_width
                      (current value above this → pressure).
        min_evidence: CLT minimum для switch на personal (Open Q #7 pattern).
        spread_k: множитель safe_ci_width для derive threshold от mean.
                   0.5 default = «полу-σ от типичного» (умеренно sensitive).

    Returns:
        Threshold ∈ [0, 1] для использования в sigmoid pressure compute.
    """
    if posterior is None or posterior.evidence_count < min_evidence:
        return float(fallback)
    spread = float(spread_k) * posterior.safe_ci_width()
    if direction == "above":
        threshold = posterior.mean + spread
    else:  # 'below' (default)
        threshold = posterior.mean - spread
    return clamp01(threshold)


# ── Estimation ratio stats (Welford log-ratio) ────────────────────────────

# CLT-light minimum для switch с literature-prior bounds на personal-derived
# bounds. Same pattern как DistributionPosterior / SensorCorrelationTracker.
_RATIO_MIN_SAMPLES = 5


@dataclass
class RatioStats:
    """Welford running log-ratio stats (geometric mean / std).

    Use case: per-category task estimation ratios (`actual / estimated`).
    Geometric framing — multiplicative bias factors symmetric в log space.
    `derived_bounds(fallback_min, fallback_max)` возвращает personal
    `[bias_min, bias_max]` clamp range = `exp(±k × σ_log)`.

    Identity behavior до min_samples (returns fallback bounds).
    """
    n: int = 0
    log_mean: float = 0.0
    log_M2: float = 0.0

    def update(self, ratio: float) -> None:
        """Add observation. Skip non-positive (log undefined)."""
        try:
            r = float(ratio)
        except (TypeError, ValueError):
            return
        if r <= 0:
            return
        log_r = math.log(r)
        self.n += 1
        delta = log_r - self.log_mean
        self.log_mean += delta / self.n
        self.log_M2 += delta * (log_r - self.log_mean)

    @property
    def log_std(self) -> float:
        """Sample std в log space (Bessel-corrected). 0 при n<2."""
        if self.n < 2:
            return 0.0
        return math.sqrt(self.log_M2 / (self.n - 1))

    def derived_bounds(self, fallback_min: float = 0.5,
                         fallback_max: float = 2.0,
                         min_samples: int = _RATIO_MIN_SAMPLES,
                         sigma_k: float = 2.0,
                         hard_max: float = 5.0) -> tuple:
        """Geometric ±k-σ bounds на bias factor.

        `bias_max = clamp(exp(k × σ_log), 1.5, hard_max)`. Symmetric:
        `bias_min = 1 / bias_max`. Identity fallback до min_samples.

        `hard_max=5.0` — sanity ceiling даже на personal-derived (даже
        самый шумный user не должен иметь bias 10×).
        """
        if self.n < min_samples:
            return (fallback_min, fallback_max)
        bound = math.exp(sigma_k * self.log_std)
        bias_max = max(1.5, min(hard_max, bound))
        return (1.0 / bias_max, bias_max)

    def to_dict(self) -> dict:
        return {"n": self.n, "log_mean": self.log_mean, "log_M2": self.log_M2}

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "RatioStats":
        if not d:
            return cls()
        return cls(
            n=int(d.get("n", 0)),
            log_mean=float(d.get("log_mean", 0.0)),
            log_M2=float(d.get("log_M2", 0.0)),
        )


# ── Distribution posterior (вектор Welford) ──────────────────────────────

# Identity behavior до min — same pattern как SensorCorrelationTracker /
# LoopCalibration / category_recovery — fresh data noisy, prior dominates.
_DISTRIBUTION_MIN_SAMPLES = 5


@dataclass
class DistributionPosterior:
    """Welford running mean per component для normalized distribution.

    Use case: per-category contour distribution (`{phys, affect, cogload}`,
    sum=1.0) — каждое complete_task с explicit contours updates posterior.
    `estimate(prior, min_samples)` returns prior до accumulation, normalized
    posterior после.

    Generic — может использоваться для любого fixed-key normalized vector.
    """
    n: int = 0
    means: dict = field(default_factory=dict)   # component → running mean
    M2: dict = field(default_factory=dict)       # component → running M2 (variance accumulator)

    def update(self, sample: dict) -> None:
        """Add observation. Sample auto-normalized к sum=1.0."""
        if not sample:
            return
        total = sum(float(v) for v in sample.values() if v is not None)
        if total <= 0:
            return
        normalized = {k: float(v) / total for k, v in sample.items()
                      if v is not None}
        self.n += 1
        for k, v in normalized.items():
            old_mean = self.means.get(k, 0.0)
            delta = v - old_mean
            new_mean = old_mean + delta / self.n
            self.means[k] = new_mean
            self.M2[k] = self.M2.get(k, 0.0) + delta * (v - new_mean)

    def estimate(self, prior: dict,
                  min_samples: int = _DISTRIBUTION_MIN_SAMPLES) -> dict:
        """Posterior estimate normalized к sum=1.0; identity (prior) до min."""
        if self.n < min_samples or not self.means:
            return dict(prior)
        # Posterior may not sum to 1.0 (Welford means independent per component);
        # renormalize.
        total = sum(self.means.get(k, 0.0) for k in prior) or 1.0
        return {k: self.means.get(k, 0.0) / total for k in prior}

    def to_dict(self) -> dict:
        return {"n": self.n, "means": dict(self.means), "M2": dict(self.M2)}

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "DistributionPosterior":
        if not d:
            return cls()
        return cls(
            n=int(d.get("n", 0)),
            means=dict(d.get("means", {})),
            M2=dict(d.get("M2", {})),
        )


# ── Multi-source aggregation ──────────────────────────────────────────────

def aggregate_multi_source(
    observations: dict,
    axis_name: str,
    correlation_tracker: Optional[SensorCorrelationTracker] = None,
) -> Optional[tuple[float, float]]:
    """Weighted aggregate observations → (obs, obs_var) для Bayesian update.

    Args:
        observations: `{sensor_name: value}` только для available каналов.
                      Missing sensor просто отсутствует — graceful
                      degradation без HRV / любого другого источника.
        axis_name: target substrate axis (определяет sensor reliability
                   weights через median_baddle.json).
        correlation_tracker: optional Open Q #6 derivation — proxy weight =
                             `max(literature_prior, |observed_correlation|)`
                             если tracker накопил CLT minimum samples.

    Returns:
        `(obs_mean, obs_var)` если хотя бы один sensor с positive weight
        для axis; иначе `None` (posterior не обновляется).

    Math:
        obs_mean = Σ w_i × value_i / Σ w_i
        obs_var  = 1 / Σ w_i

    Один primary sensor (weight=1.0) → obs_var=1.0. Несколько proxies
    (weights 0.4+0.3+0.3) → total=1.0, obs_var=1.0. High-weight single
    (weight=2.0 в файле) → obs_var=0.5 — sharper update.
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


# ── BaddleAxisPosterior — substrate primitive с posterior ──────────────────────

@dataclass
class BaddleAxisPosterior:
    """Substrate primitive держит Bayesian posterior `(mean, var, evidence)`.

    Cold start: `BaddleAxisPosterior.from_prior(axis_name)` — median-person из
    `data/median_baddle.json`. Update: `state.update(observations)` —
    online Bayesian с multi-source weighted aggregation.

    Self-knowledge: `state.is_confident(threshold)` показывает сходимость
    posterior'а — system знает где не уверена.

    Slice 0g: tracks recovery τ — медианное время от deviation event
    (|mean - prior_mean| > 2σ) до возврата (< 1σ). `personal_tau_s` →
    seconds, observable. Replaces hardcoded `Decays.X` концептуально:
    отражает реальную inertia этого юзера на этой оси.
    """
    mean: float
    variance: float
    evidence_count: int = 0
    axis_name: str = ""
    # Slice 0g: recovery tracking. Frozen prior reference + state machine
    # с sustained-signal counters (отлавливает persistent shift, не outliers).
    _prior_mean: float = 0.5
    _prior_var: float = 1.0
    _is_deviated: bool = False
    _deviation_start_ts: Optional[float] = None
    _consecutive_deviating: int = 0
    _consecutive_calm: int = 0
    _recovery_durations: deque = field(
        default_factory=lambda: deque(maxlen=_RECOVERY_BUFFER_SIZE)
    )

    @classmethod
    def from_prior(cls, axis_name: str) -> "BaddleAxisPosterior":
        """Cold-start с median-person prior. Posterior wide; работает с
        первого тика, сужается с evidence."""
        m, v = get_axis_prior(axis_name)
        return cls(mean=m, variance=v, evidence_count=0, axis_name=axis_name,
                   _prior_mean=m, _prior_var=v)

    def update(self, observations: dict, ts: Optional[float] = None,
                tracker: Optional["SensorCorrelationTracker"] = None) -> bool:
        """Online Bayesian update от multi-source observations.

        Args:
            observations: `{sensor_name: value}` available channels.
            ts: optional timestamp для recovery tracking. Default time.time().
            tracker: optional Open Q #6 — observed-correlation-derived
                     proxy weights (`max(prior, |corr|)`) когда tracker
                     накопил CLT minimum samples.

        Returns:
            True если хотя бы один sensor применился (positive weight для
            этого axis); False иначе (posterior unchanged).
        """
        agg = aggregate_multi_source(observations, self.axis_name, tracker)
        if agg is None:
            return False
        obs_mean, _obs_var = agg
        wall_ts = ts if ts is not None else time.time()
        # Slice 0g: track recovery on incoming observation (before update).
        # Sharp obs > 2σ from posterior → deviation start; close obs → recovery.
        self._track_recovery(obs_mean, wall_ts)
        # Wave 4 meta-mechanism: asymmetric coupling. Modulate obs_var by
        # pattern health — unhealthy state (overconfident / floor-pinned)
        # → weak coupling (noisier effective obs → slower update). Baddle
        # resists capture; healthy state → full coupling.
        health = self.pattern_health_score()
        effective_obs_var = _obs_var / max(health, 0.1)
        self.mean, self.variance = bayesian_update(
            self.mean, self.variance, obs_mean, effective_obs_var,
        )
        # Wave 4 Layer 1: anti-attractor structural floor. Posterior cannot
        # drift below floor regardless of input — defends against pathological
        # attractor capture (sustained depressive/apathy input pulling axis
        # → 0 permanently). См. wave-paradigm.md § Anti-attractor invariants.
        self._enforce_floor()
        self.evidence_count += 1
        return True

    def pattern_health_score(self) -> float:
        """Wave 4 meta: per-axis pattern health ∈ [0.1, 1.0].

        Modulates Hebbian coupling strength в update. Healthy posterior →
        strong coupling (Baddle learns fast from input). Unhealthy
        (overconfident, floor-pinned) → weak coupling (Baddle stays own
        dynamics, resists capture в pathological attractor).

        Components:
          - **confidence_quality**: posterior не overconfident — penalized
            если variance < 0.001 (shrunk posterior locked в single value)
          - **not_floor_pinned**: penalized если mean stuck near Layer 1
            floor (axis collapsed)

        Returns:
            float ∈ [0.1, 1.0]. Minimum 0.1 ensures Baddle never fully
            disables learning (escape velocity via healthy new input
            preserved). Maximum 1.0 = full coupling.

        Spec: docs/wave-paradigm.md § Anti-attractor invariants meta.
        """
        confidence_quality = 1.0
        if self.variance < 0.001:
            confidence_quality = max(0.1, self.variance / 0.001)
        not_floor = 1.0
        floor = _AXIS_FLOORS.get(self.axis_name)
        if floor is not None and self.mean <= floor + 0.02:
            not_floor = 0.3
        return max(0.1, confidence_quality * not_floor)

    def _enforce_floor(self) -> None:
        """Layer 1 helper: clamp mean к axis floor если below."""
        floor = _AXIS_FLOORS.get(self.axis_name)
        if floor is not None and self.mean < floor:
            self.mean = floor

    def drift_toward_prior(self, rate: float = 0.01) -> None:
        """Wave 4 Layer 2: slow gravitational pull toward median baseline.

        Posterior mean drifts: `new = (1 - rate) × mean + rate × _prior_mean`.
        Variance unchanged — posterior tightness preserved; posterior position
        relaxed toward prior («forgetting» when pattern не reinforced).

        Caller responsible для time-based scheduling (e.g. nightly call от
        loop_engine или consolidation cycle). Rate 0.01 = 1% pull per call;
        ~63% of distance bridged toward prior после 100 calls без updates
        (exponential decay constant).

        Layer 1 floor still enforced — drift cannot pull mean below floor
        even if `_prior_mean < floor` (shouldn't happen с reasonable priors).

        Args:
            rate: pull strength ∈ (0, 1). Default 0.01 — gentle. Recommended
                  range 0.005-0.05; higher rates risk fighting genuine
                  pattern changes.

        Spec: docs/wave-paradigm.md § Anti-attractor invariants Layer 2.
        """
        if rate <= 0 or rate >= 1:
            return
        self.mean = (1.0 - rate) * self.mean + rate * self._prior_mean
        self._enforce_floor()

    def _track_recovery(self, obs_value: float, ts: float) -> None:
        """Sustained-signal state machine: calm → deviated → calm.

        Uses **prior sigma** как fixed reference scale (не posterior sigma
        который shrinks с evidence). Deviation от prior baseline detected
        consistently regardless того сколько evidence накопилось.

        Counts consecutive observations:
        - |obs - prior_mean| > 2σ_prior → consecutive_deviating++
        - |obs - prior_mean| < 1σ_prior → consecutive_calm++
        - Между (1σ-2σ) — ambiguous, oba counter не растут

        Entry: 3 consecutive deviating obs (sustained perturbation).
        Exit: 3 consecutive calm obs (sustained recovery).

        Эта logic robust к outliers и не affected variance shrinkage.
        """
        sigma = self._prior_var ** 0.5
        if sigma <= 1e-9:
            return
        obs_dev = abs(obs_value - self._prior_mean) / sigma
        if obs_dev > _DEVIATION_OBS_SIGMA_HIGH:
            self._consecutive_deviating += 1
            self._consecutive_calm = 0
        elif obs_dev < _DEVIATION_OBS_SIGMA_LOW:
            self._consecutive_calm += 1
            self._consecutive_deviating = 0
        # Между порогами — counters stay (no progress, no reset).
        if (not self._is_deviated and
                self._consecutive_deviating >= _DEVIATION_PERSIST_COUNT):
            self._is_deviated = True
            self._deviation_start_ts = ts
        elif (self._is_deviated and
              self._consecutive_calm >= _RECOVERY_PERSIST_COUNT):
            if self._deviation_start_ts is not None:
                duration = ts - self._deviation_start_ts
                if duration > 0:
                    self._recovery_durations.append(duration)
            self._is_deviated = False
            self._deviation_start_ts = None

    @property
    def personal_tau_s(self) -> Optional[float]:
        """Median recovery time in seconds. None пока меньше N samples.

        Replaces concept «`Decays.X = 0.9` тik-window»: actual inertia
        этого юзера на этой оси. Бабушкин τ может быть 600s, парня 60s.
        """
        if len(self._recovery_durations) < _RECOVERY_MIN_SAMPLES:
            return None
        sorted_durs = sorted(self._recovery_durations)
        return sorted_durs[len(sorted_durs) // 2]

    @property
    def ci_width(self) -> float:
        """95% CI width ≈ 2 × √variance (raw posterior). Для consumer-facing
        decision gates предпочитайте `safe_ci_width()` — учитывает CLT
        floor от prior до 30 observations."""
        return 2.0 * (self.variance ** 0.5)

    def safe_ci_width(self, k: float = 2.0,
                       clt_min_evidence: int = _CLT_MIN_EVIDENCE) -> float:
        """Compensation gate δ = max(k × σ_personal, k × σ_prior) до CLT minimum.

        Open Q #7 resolution (docs/continuous-substrate.md): первые ~30
        observations posterior variance estimate ненадёжный (CLT requires
        ≥30 для normal approximation). Без floor early variance может
        случайно shrink → overconfident decisions на маленькой выборке.

        После `evidence_count >= clt_min_evidence` — pure posterior σ
        (personal scale trustable). До — `max(posterior, prior)` floor.

        Args:
            k: σ multiplier — `2.0` (default) ≈ 95% baseline tolerance.
            clt_min_evidence: CLT minimum для switch на pure posterior.
        """
        posterior_ci = k * (self.variance ** 0.5)
        if self.evidence_count >= clt_min_evidence:
            return posterior_ci
        prior_ci = k * (self._prior_var ** 0.5)
        return max(posterior_ci, prior_ci)

    def is_confident(self, threshold: float = 0.1) -> bool:
        """CI узкий enough для personal-aware decisions?

        threshold default 0.1 — биологический tolerance ВНС ~10% baseline.
        Использует `safe_ci_width()` (CLT floor) — система не считает себя
        confident пока evidence_count меньше 30, даже если posterior variance
        случайно мала.

        При safe CI < threshold posterior сошёлся достаточно для confident
        compensation triggers; до этого system держится консервативно на prior.
        """
        return self.safe_ci_width() < threshold

    def deviation(self, current: float) -> float:
        """dev = (current - posterior_mean), signed. Compensation triggers
        compare против `2σ_personal` (см. `normalized_deviation`)."""
        return float(current) - self.mean

    def normalized_deviation(self, current: float) -> float:
        """dev в единицах personal σ. `|normalized_deviation| > 2` = outlier
        (≈95% baseline tolerance). Возвращает 0 при degenerate variance."""
        sigma = self.variance ** 0.5
        if sigma <= 1e-9:
            return 0.0
        return (float(current) - self.mean) / sigma

    def to_dict(self) -> dict:
        out = {
            "mean": self.mean,
            "variance": self.variance,
            "evidence_count": self.evidence_count,
            "axis_name": self.axis_name,
            "_prior_mean": self._prior_mean,
            "_prior_var": self._prior_var,
        }
        if self._recovery_durations:
            out["_recovery_durations"] = list(self._recovery_durations)
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "BaddleAxisPosterior":
        state = cls(
            mean=float(d.get("mean", 0.5)),
            variance=float(d.get("variance", 1.0)),
            evidence_count=int(d.get("evidence_count", 0)),
            axis_name=str(d.get("axis_name", "")),
            _prior_mean=float(d.get("_prior_mean", 0.5)),
            _prior_var=float(d.get("_prior_var", 1.0)),
        )
        recovery = d.get("_recovery_durations") or []
        if isinstance(recovery, list):
            for dur in recovery[-_RECOVERY_BUFFER_SIZE:]:
                try:
                    state._recovery_durations.append(float(dur))
                except (TypeError, ValueError):
                    continue
        return state
