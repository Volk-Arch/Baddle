"""PersonalState — Bayesian posterior для substrate primitives (Rule 9).

См. [docs/architecture-rules.md § Правило 9](../docs/architecture-rules.md) +
[docs/continuous-substrate.md § Personal substrate layer](../docs/continuous-substrate.md).

Substrate axis = `(mean, variance, evidence_count)` — distribution, не
stored constant. Cold start = median-person prior из
`data/median_person.json`; convergence к personal через online Bayesian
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


# ── Median-person prior loader ────────────────────────────────────────────
#
# Public norms (HRV, RT, etc.) shipped в `src/substrate/median_person.json`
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

_PRIOR_FILE = Path(__file__).parent / "median_person.json"
_PRIOR_CACHE: Optional[dict] = None


def _load_prior() -> dict:
    """Load median_person.json once. Returns dict с axes + sensor_reliability."""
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
    """Reliability weight sensor'а для конкретного axis.

    1.0 — primary (HRV coherence для hyst), 0.3-0.6 — proxy (response
    latency для hyst), 0.0 — irrelevant. Default 0.0 если sensor или axis
    не в файле — sensor игнорируется в aggregator.
    """
    data = _load_prior()
    sensor = (data.get("sensor_reliability") or {}).get(sensor_name) or {}
    return float(sensor.get(axis_name, 0.0))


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


# ── Multi-source aggregation ──────────────────────────────────────────────

def aggregate_multi_source(
    observations: dict,
    axis_name: str,
) -> Optional[tuple[float, float]]:
    """Weighted aggregate observations → (obs, obs_var) для Bayesian update.

    Args:
        observations: `{sensor_name: value}` только для available каналов.
                      Missing sensor просто отсутствует — graceful
                      degradation без HRV / любого другого источника.
        axis_name: target substrate axis (определяет sensor reliability
                   weights через median_person.json).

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
        w = get_sensor_weight(sensor_name, axis_name)
        if w <= 0:
            continue
        weighted_sum += float(value) * w
        total_weight += w
    if total_weight <= 0:
        return None
    return weighted_sum / total_weight, 1.0 / total_weight


# ── PersonalState — substrate primitive с posterior ──────────────────────

@dataclass
class PersonalState:
    """Substrate primitive держит Bayesian posterior `(mean, var, evidence)`.

    Cold start: `PersonalState.from_prior(axis_name)` — median-person из
    `data/median_person.json`. Update: `state.update(observations)` —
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
    def from_prior(cls, axis_name: str) -> "PersonalState":
        """Cold-start с median-person prior. Posterior wide; работает с
        первого тика, сужается с evidence."""
        m, v = get_axis_prior(axis_name)
        return cls(mean=m, variance=v, evidence_count=0, axis_name=axis_name,
                   _prior_mean=m, _prior_var=v)

    def update(self, observations: dict, ts: Optional[float] = None) -> bool:
        """Online Bayesian update от multi-source observations.

        Args:
            observations: `{sensor_name: value}` available channels.
            ts: optional timestamp для recovery tracking. Default time.time().

        Returns:
            True если хотя бы один sensor применился (positive weight для
            этого axis); False иначе (posterior unchanged).
        """
        agg = aggregate_multi_source(observations, self.axis_name)
        if agg is None:
            return False
        obs_mean, _obs_var = agg
        wall_ts = ts if ts is not None else time.time()
        # Slice 0g: track recovery on incoming observation (before update).
        # Sharp obs > 2σ from posterior → deviation start; close obs → recovery.
        self._track_recovery(obs_mean, wall_ts)
        self.mean, self.variance = bayesian_update(
            self.mean, self.variance, obs_mean, _obs_var,
        )
        self.evidence_count += 1
        return True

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
        """95% CI width ≈ 2 × √variance."""
        return 2.0 * (self.variance ** 0.5)

    def is_confident(self, threshold: float = 0.1) -> bool:
        """CI узкий enough для personal-aware decisions?

        threshold default 0.1 — биологический tolerance ВНС ~10% baseline.
        При CI < threshold posterior сошёлся достаточно для confident
        compensation triggers; до этого system держится консервативно
        на prior.
        """
        return self.ci_width < threshold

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
    def from_dict(cls, d: dict) -> "PersonalState":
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
