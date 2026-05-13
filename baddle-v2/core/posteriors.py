"""BaddleAxisPosterior — Bayesian posterior для substrate primitives.

См. ../../docs/target-architecture.md § Layer 1 — Mathematical core.

Substrate axis = `(mean, variance, evidence_count)` — distribution, не stored
constant. Cold start = median-person prior из `core/median_baddle.json`;
convergence к personal через online Bayesian update пропорциональный evidence
quality.

System знает variance → знает где не уверена. Compensation triggers держатся
conservative при wide CI; tight gate когда posterior сошёлся.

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
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from utils import clamp01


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
# До 30 observations posterior variance estimate ненадёжный.
_CLT_MIN_EVIDENCE = 30


# ── Anti-attractor-capture Layer 1: structural floors per axis ──────────────
#
# Substrate's posteriors are CONSTRAINED below — even sustained pathological
# input cannot push axis к zero. Floors load-bearing per companion paradigm
# (wave-paradigm.md § Anti-attractor-capture): «Baddle structurally retains
# minimum engagement / damping capacity / valence / oscillation» regardless
# of input. Prevents naive Hebbian entrainment в depression / rumination /
# anxiety spirals. Floors slightly above zero — leave room для legit low-
# state observation, но guarantee fall-through impossible.
#
# burnout — асимметричный: ceiling instead of floor (cannot fully burn out
# structurally — companion holds own perspective).
_AXIS_FLOORS = {
    "gain":       0.20,  # DA — minimum engagement, never apathetic-frozen
    "hyst":       0.10,  # 5HT — minimum stability buffer
    "aperture":   0.15,  # NE — minimum arousal floor
    "plasticity": 0.10,  # ACh — minimum learning capacity
    "damping":    0.20,  # GABA — minimum inhibitory room для novelty
    "valence":    0.20,  # affect floor — response tone never fully collapses
    "agency":     0.10,  # never fully helpless
    "burnout":    0.0,   # asymmetric — can be healthy zero
}
_AXIS_CEILINGS = {
    "gain":       1.0,
    "hyst":       1.0,
    "aperture":   1.0,
    "plasticity": 1.0,
    "damping":    1.0,
    "valence":    1.0,
    "agency":     1.0,
    "burnout":    0.80,  # cannot structurally fully burn out (Layer 1 anti-capture)
}


def _axis_bounds(axis_name: str) -> tuple[float, float]:
    """Return (floor, ceiling) for an axis. Defaults (0, 1) if unmapped."""
    return (_AXIS_FLOORS.get(axis_name, 0.0), _AXIS_CEILINGS.get(axis_name, 1.0))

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


# ── Bayesian update primitive ──────────────────────────────────────────────


def bayesian_update(
    prior_mean: float, prior_var: float,
    obs: float, obs_var: float,
    mean_bounds: tuple[float, float] = (0.0, 1.0),
) -> tuple[float, float]:
    """Gaussian conjugate update. Posterior precision = sum of precisions.

    Mean clamped к bounds (default [0, 1]) — chem/aux posteriors map к bias
    field, which пушит state. Без clamp посteriors могли drift к
    arbitrary high values (например engagement_signal=0.7 sustained →
    mean creeps к 0.7, plus outlier observations) → bias > 1 → Langevin
    equilibrium amplifies + Hebbian runaway → saturation. Bounded mean
    keeps physiology meaningful.
    """
    if prior_var <= 0 or obs_var <= 0:
        return prior_mean, prior_var
    prior_prec = 1.0 / prior_var
    obs_prec = 1.0 / obs_var
    new_prec = prior_prec + obs_prec
    new_var = 1.0 / new_prec
    new_mean = new_var * (prior_mean * prior_prec + obs * obs_prec)
    lo, hi = mean_bounds
    new_mean = max(lo, min(hi, new_mean))
    return new_mean, new_var


# ── Online correlation tracker (Open Q #6) ────────────────────────────────


@dataclass
class SensorCorrelationTracker:
    """Welford online Pearson correlation между всеми sensor pairs.

    Resolution Open Q #6: proxy weights derived from observed correlation
    вместо free literature prior.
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


# ── Personal threshold derivation ─────────────────────────────────────────


def personal_threshold(
    posterior: "BaddleAxisPosterior",
    fallback: float,
    direction: str = "below",
    min_evidence: int = _CLT_MIN_EVIDENCE,
    spread_k: float = 0.5,
) -> float:
    """Personal-derived "below/above typical" threshold для capacity gates.

    Identity (returns `fallback`) до evidence_count >= CLT minimum.
    """
    if posterior is None or posterior.evidence_count < min_evidence:
        return float(fallback)
    spread = float(spread_k) * posterior.safe_ci_width()
    if direction == "above":
        threshold = posterior.mean + spread
    else:
        threshold = posterior.mean - spread
    return clamp01(threshold)


# ── Multi-source aggregation ──────────────────────────────────────────────


def aggregate_multi_source(
    observations: dict,
    axis_name: str,
    correlation_tracker: Optional[SensorCorrelationTracker] = None,
) -> Optional[tuple[float, float]]:
    """Weighted aggregate observations → (obs, obs_var) для Bayesian update.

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


# ── BaddleAxisPosterior — substrate primitive с posterior ──────────────────


@dataclass
class BaddleAxisPosterior:
    """Substrate primitive держит Bayesian posterior `(mean, var, evidence)`.

    Cold start: `BaddleAxisPosterior.from_prior(axis_name)` — median-person из
    `core/median_baddle.json`. Update: `state.update(observations)` —
    online Bayesian с multi-source weighted aggregation.

    Self-knowledge: `state.is_confident(threshold)` показывает сходимость.

    Tracks recovery τ — медианное время от deviation event до возврата.
    """
    mean: float
    variance: float
    evidence_count: int = 0
    axis_name: str = ""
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
        """Cold-start с median-person prior."""
        m, v = get_axis_prior(axis_name)
        return cls(
            mean=m, variance=v, evidence_count=0, axis_name=axis_name,
            _prior_mean=m, _prior_var=v,
        )

    def update(
        self, observations: dict, ts: Optional[float] = None,
        tracker: Optional["SensorCorrelationTracker"] = None,
    ) -> bool:
        """Online Bayesian update от multi-source observations.

        Posterior mean clamped к axis-specific floor/ceiling (Layer 1 anti-
        attractor — substrate structurally cannot descend below floor even
        with sustained pathological input).

        Returns True если хотя бы один sensor применился.
        """
        agg = aggregate_multi_source(observations, self.axis_name, tracker)
        if agg is None:
            return False
        obs_mean, obs_var = agg
        wall_ts = ts if ts is not None else time.time()
        self._track_recovery(obs_mean, wall_ts)
        floor, ceil = _axis_bounds(self.axis_name)
        self.mean, self.variance = bayesian_update(
            self.mean, self.variance, obs_mean, obs_var,
            mean_bounds=(floor, ceil),
        )
        self.evidence_count += 1
        return True

    def decay_toward_prior(self, rate: float = 1e-5) -> None:
        """Layer 2 anti-attractor anchor — slow drift mean toward median
        prior baseline. Counterbalances Bayesian update which pulls к
        observations: if observations sparse / aligned с pathological state,
        decay provides «gravitational pull» back к healthy baseline.

        Per spec (wave-paradigm.md): «slow enough что legitimate owner
        pattern changes integrate over weeks, не fights genuine life shifts».
        At rate=1e-5/tick with 5Hz auto-tick → half-life ~4h. Subtle drift,
        не aggressive overwrite. Floor/ceiling enforced.
        """
        if rate <= 0:
            return
        self.mean += (self._prior_mean - self.mean) * rate
        floor, ceil = _axis_bounds(self.axis_name)
        self.mean = max(floor, min(ceil, self.mean))

    def _track_recovery(self, obs_value: float, ts: float) -> None:
        """Sustained-signal state machine: calm → deviated → calm.

        Uses prior sigma как fixed reference scale (не posterior sigma который
        shrinks с evidence). Deviation от prior baseline detected consistently
        regardless того сколько evidence накопилось.

        Counts consecutive observations:
        - |obs - prior_mean| > 2σ_prior → consecutive_deviating++
        - |obs - prior_mean| < 1σ_prior → consecutive_calm++

        Entry: 3 consecutive deviating obs (sustained perturbation).
        Exit: 3 consecutive calm obs (sustained recovery).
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
        """Median recovery time in seconds. None пока меньше N samples."""
        if len(self._recovery_durations) < _RECOVERY_MIN_SAMPLES:
            return None
        sorted_durs = sorted(self._recovery_durations)
        return sorted_durs[len(sorted_durs) // 2]

    @property
    def ci_width(self) -> float:
        """95% CI width ≈ 2 × √variance (raw posterior). Для consumer-facing
        decision gates предпочитайте `safe_ci_width()`."""
        return 2.0 * (self.variance ** 0.5)

    def safe_ci_width(
        self, k: float = 2.0, clt_min_evidence: int = _CLT_MIN_EVIDENCE,
    ) -> float:
        """Compensation gate δ = max(k × σ_personal, k × σ_prior) до CLT minimum.

        Первые ~30 observations posterior variance estimate ненадёжный (CLT
        requires ≥30 для normal approximation). Без floor early variance может
        случайно shrink → overconfident decisions на маленькой выборке.
        """
        posterior_ci = k * (self.variance ** 0.5)
        if self.evidence_count >= clt_min_evidence:
            return posterior_ci
        prior_ci = k * (self._prior_var ** 0.5)
        return max(posterior_ci, prior_ci)

    def is_confident(self, threshold: float = 0.1) -> bool:
        """CI узкий enough для personal-aware decisions?"""
        return self.safe_ci_width() < threshold

    def deviation(self, current: float) -> float:
        """dev = (current - posterior_mean), signed."""
        return float(current) - self.mean

    def normalized_deviation(self, current: float) -> float:
        """dev в единицах personal σ. |normalized_deviation| > 2 = outlier."""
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
        # Clamp legacy saves к Layer 1 floors (saved values from older
        # builds may violate constraints — heal on load).
        floor, ceil = _axis_bounds(state.axis_name)
        state.mean = max(floor, min(ceil, state.mean))
        recovery = d.get("_recovery_durations") or []
        if isinstance(recovery, list):
            for dur in recovery[-_RECOVERY_BUFFER_SIZE:]:
                try:
                    state._recovery_durations.append(float(dur))
                except (TypeError, ValueError):
                    continue
        return state


# ── Posteriors → Bias field (для energy landscape) ────────────────────────


def bias_from_posteriors(posteriors: dict) -> np.ndarray:
    """Map posterior means to bias vector matching StateVector layout.

    Layout: chem (5) + aux (3) → posterior means (in CHEM_AXES + AUX_AXES order);
    body cos/sin (6) → 0 (oscillator phases have no Bayesian bias).

    Returns array shape (StateVector.n_units(),).
    Posteriors dict keys что отсутствуют → 0 для that slot.
    """
    from .state_vector import CHEM_AXES, AUX_AXES, StateVector
    bias = np.zeros(StateVector.n_units())
    for i, name in enumerate(CHEM_AXES + AUX_AXES):
        if name in posteriors:
            bias[i] = posteriors[name].mean
    return bias


def make_default_posteriors() -> dict:
    """Build dict с posteriors для всех chem + aux axes, cold-start от prior."""
    from .state_vector import CHEM_AXES, AUX_AXES
    return {
        name: BaddleAxisPosterior.from_prior(name)
        for name in CHEM_AXES + AUX_AXES
    }
