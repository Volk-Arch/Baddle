"""LongPeriodObserver — biological antenna (companion's outside view).

Substrate как **внешний резонатор** для длинных волн что user's biology
не ловит (week trends, month drifts). Per `docs/paradigm.md`
§ «Биологическая антенна»:

> Десятилетние паттерны — климатические, экономические, собственные
> многомесячные смещения сна и энергии — имеют длину волны, которая
> превышает любой биологический предел. Человек физически слеп к этим
> частотам... Baddle — это внешний резонатор, настроенный на длинные волны.

Mechanism:
- Per-tick sampling (gated by `sample_interval_seconds` — default 60s) captures
  posterior means/variances + balance at sample rate.
- Periodic analysis (gated by `analysis_interval_seconds` — default 3600s)
  scans rolling buffer для drift / variance-shrink signals over week-scale window.
- Detected signal → textual observation in Russian, surfaced via `_emit_event`
  → frontend renders в thinking-stream с 👁 icon.

Observation kinds:
- `balance_drift` — chem balance trending outside neutral
- `axis_drift` — single posterior axis mean shifted significantly
- `variance_shrink` — posterior tightening (substrate more confident)

«Outside view» framing: emissions are substrate's perspective («я замечаю
что balance растёт второй день»), not alerts. Non-intrusive — single short
sentence per emission, throttled to avoid noise.

Spec: `docs/wave-paradigm.md` § «Companion's outside view» +
`docs/paradigm.md` § «Биологическая антенна».
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional

from core.suppression_posterior import CLT_MIN_EVIDENCE
from utils.swallow import swallowed


# Statistics convention — 2σ outlier (≈ 5% rare). Universal, не magic.
_DRIFT_OUTLIER_SIGMA = 2.0


@dataclass
class _DriftStats:
    """Welford online stats для drift-delta magnitudes (per-axis + balance).

    Tracks |delta| values seen across past analyses. After CLT_MIN_EVIDENCE
    samples, returns adaptive `mean + 2σ` threshold; before, returns the
    `fallback` value (substrate's identity-before-data).
    """
    n: int = 0
    mean: float = 0.0
    M2: float = 0.0

    def update(self, delta: float) -> None:
        """Welford one-pass."""
        self.n += 1
        d = abs(float(delta))
        old_mean = self.mean
        self.mean = old_mean + (d - old_mean) / self.n
        self.M2 = self.M2 + (d - old_mean) * (d - self.mean)

    def std(self) -> float:
        if self.n < 2:
            return 0.0
        return math.sqrt(self.M2 / (self.n - 1))

    def adaptive_threshold(self, fallback: float) -> float:
        """`mean + 2σ` после CLT_MIN observations; else fallback."""
        if self.n < CLT_MIN_EVIDENCE:
            return fallback
        return self.mean + _DRIFT_OUTLIER_SIGMA * self.std()


# Human-readable RU labels for chem + aux axes (used in emission text).
_AXIS_LABELS_RU: dict[str, str] = {
    "gain": "фокус",          # DA
    "hyst": "стабильность",   # 5HT
    "aperture": "возбуждение",# NE
    "plasticity": "обучаемость", # ACh
    "damping": "инерция",     # GABA
    "valence": "настроение",
    "agency": "контроль",
    "burnout": "выгорание",
}


def _label(axis: str) -> str:
    return _AXIS_LABELS_RU.get(axis, axis)


@dataclass
class _PeriodSample:
    """One trajectory snapshot."""
    ts: float
    means: dict[str, float]      # posterior means per axis
    variances: dict[str, float]  # posterior variances per axis
    balance: float


@dataclass
class _Observation:
    """Detected long-period signal."""
    kind: str                 # 'balance_drift' | 'axis_drift' | 'variance_shrink'
    text: str                 # Russian-language observation (companion's voice)
    ts: float
    details: dict[str, Any] = field(default_factory=dict)


class LongPeriodObserver:
    """Week-scale trajectory analyzer; emits companion's outside view.

    Defaults sized для 5Hz substrate с typical multi-day use:
    - 60s sampling → ~10080 samples/week (well under buffer cap 20000)
    - 1h analysis interval → hourly check, throttle prevents noise
    - 7-day window → captures weekly drift, ignores sub-day noise

    Tests may shrink intervals для fast assertion.
    """

    def __init__(
        self,
        sample_interval_seconds: float = 60.0,
        analysis_interval_seconds: float = 3600.0,
        window_seconds: float = 7 * 86400.0,  # 7 days
        min_samples_for_analysis: int = 10,
        # Drift «identity-before-data» fallback values (used до CLT_MIN
        # historical drift samples accumulated, then adaptive mean+2σ
        # takes over via _DriftStats). Per feedback_auto_calibration_pattern.
        drift_threshold: float = 0.15,        # axis mean shift fallback
        balance_drift_threshold: float = 0.3, # balance shift fallback
        variance_shrink_ratio: float = 0.5,   # cur_var < ratio × initial_var
        variance_floor: float = 1e-4,         # ignore var changes below floor
        emit_cooldown_seconds: float = 1800.0, # 30min between any emissions
        max_buffer: int = 20000,
        max_observations_history: int = 50,
    ):
        self.sample_interval_seconds = sample_interval_seconds
        self.analysis_interval_seconds = analysis_interval_seconds
        self.window_seconds = window_seconds
        self.min_samples_for_analysis = min_samples_for_analysis
        self.drift_threshold = drift_threshold
        self.balance_drift_threshold = balance_drift_threshold
        self.variance_shrink_ratio = variance_shrink_ratio
        self.variance_floor = variance_floor
        self.emit_cooldown_seconds = emit_cooldown_seconds

        self._samples: deque[_PeriodSample] = deque(maxlen=max_buffer)
        self._observations: deque[_Observation] = deque(
            maxlen=max_observations_history,
        )
        self._last_sample_ts: float = -float("inf")
        self._last_analysis_ts: float = -float("inf")
        self._last_emit_ts: float = -float("inf")

        # Welford drift-magnitude stats — populated per analysis run.
        # Adaptive «mean + 2σ» replaces fallback после CLT_MIN samples.
        self._balance_drift_stats = _DriftStats()
        self._axis_drift_stats: dict[str, _DriftStats] = {}

    # ── Public read (for the emissions feed — § Emission) ──────────────

    def observations(self) -> list[_Observation]:
        """Snapshot of the bounded observation history (oldest first)."""
        return list(self._observations)

    # ── Sampling ─────────────────────────────────────────────────────────

    def maybe_sample(
        self,
        ts: float,
        posteriors: dict,
        balance: float,
    ) -> bool:
        """Called per tick. Records sample if interval elapsed. Returns True
        if sampled."""
        if ts - self._last_sample_ts < self.sample_interval_seconds:
            return False
        means: dict[str, float] = {}
        variances: dict[str, float] = {}
        for name, p in (posteriors or {}).items():
            if p is None:
                continue
            means[name] = float(p.mean)
            variances[name] = float(p.variance)
        self._samples.append(_PeriodSample(
            ts=float(ts), means=means, variances=variances,
            balance=float(balance),
        ))
        self._last_sample_ts = ts
        return True

    # ── Analysis ─────────────────────────────────────────────────────────

    def maybe_analyze(self, ts: float) -> Optional[_Observation]:
        """Called per tick. Returns observation if analysis interval elapsed
        + signal detected + cooldown OK.

        Most-significant signal wins (balance_drift > axis_drift > variance_shrink
        by precedence, within each by magnitude). Single emission per analysis.
        """
        if ts - self._last_analysis_ts < self.analysis_interval_seconds:
            return None
        self._last_analysis_ts = ts
        # Cooldown gate prevents emission spam even on transient signals
        if ts - self._last_emit_ts < self.emit_cooldown_seconds:
            return None
        observation = self._analyze(ts)
        if observation is not None:
            self._last_emit_ts = ts
            self._observations.append(observation)
        return observation

    def _analyze(self, ts: float) -> Optional[_Observation]:
        if len(self._samples) < self.min_samples_for_analysis:
            return None
        window_start = ts - self.window_seconds
        in_window = [s for s in self._samples if s.ts >= window_start]
        if len(in_window) < self.min_samples_for_analysis:
            return None
        first = in_window[0]
        last = in_window[-1]
        elapsed = max(1.0, last.ts - first.ts)
        days = elapsed / 86400.0
        days_int = int(round(days)) if days >= 1 else 1
        days_str = (
            f"{days_int} дн" if days >= 1
            else f"{int(round(elapsed / 3600.0))} ч"
        )

        # 1. balance drift — adaptive mean+2σ from historical drifts
        # (fallback к `balance_drift_threshold` до CLT_MIN samples).
        balance_drift = last.balance - first.balance
        balance_gate = self._balance_drift_stats.adaptive_threshold(
            fallback=self.balance_drift_threshold,
        )
        self._balance_drift_stats.update(balance_drift)  # always learn
        if abs(balance_drift) >= balance_gate:
            direction = "растёт" if balance_drift > 0 else "снижается"
            text = (
                f"баланс {direction} за последние {days_str}: "
                f"{first.balance:.2f} → {last.balance:.2f}"
            )
            return _Observation(
                kind="balance_drift", text=text, ts=ts,
                details={
                    "from_value": first.balance,
                    "to_value": last.balance,
                    "delta": balance_drift,
                    "days": days,
                    "gate": balance_gate,
                    "stats_n": self._balance_drift_stats.n,
                },
            )

        # 2. axis drift — single chem/aux posterior mean shifted.
        # Per-axis adaptive threshold (mean+2σ от history, fallback to
        # `drift_threshold` до CLT_MIN). Update all axis stats with current
        # drifts, then pick the best (max ratio к its own gate).
        best_axis: Optional[str] = None
        best_drift = 0.0
        best_ratio = 0.0
        best_gate = self.drift_threshold
        for axis in first.means:
            if axis not in last.means:
                continue
            drift = last.means[axis] - first.means[axis]
            stats = self._axis_drift_stats.setdefault(axis, _DriftStats())
            axis_gate = stats.adaptive_threshold(
                fallback=self.drift_threshold,
            )
            stats.update(drift)  # always learn
            # Rank by «how far over the gate» (ratio) — paradigm-clean
            # vs picking absolute-largest (which would bias к loud axes).
            ratio = abs(drift) / axis_gate if axis_gate > 0 else 0.0
            if ratio > best_ratio:
                best_ratio = ratio
                best_drift = drift
                best_axis = axis
                best_gate = axis_gate
        if best_axis is not None and abs(best_drift) >= best_gate:
            label = _label(best_axis)
            direction = "вырос" if best_drift > 0 else "снизился"
            text = (
                f"{label} {direction} за последние {days_str}: "
                f"{first.means[best_axis]:.2f} → {last.means[best_axis]:.2f}"
            )
            return _Observation(
                kind="axis_drift", text=text, ts=ts,
                details={
                    "axis": best_axis,
                    "label": label,
                    "from_value": first.means[best_axis],
                    "to_value": last.means[best_axis],
                    "delta": best_drift,
                    "days": days,
                    "gate": best_gate,
                    "stats_n": self._axis_drift_stats[best_axis].n,
                },
            )

        # 3. variance shrink — substrate more confident на одной оси
        for axis in first.variances:
            if axis not in last.variances:
                continue
            v0 = first.variances[axis]
            v1 = last.variances[axis]
            if v0 <= self.variance_floor or v1 <= self.variance_floor:
                continue
            if v1 / v0 < self.variance_shrink_ratio:
                label = _label(axis)
                text = (
                    f"{label} стабилизируется — substrate увереннее этого паттерна "
                    f"({v0:.3f} → {v1:.3f} за {days_str})"
                )
                return _Observation(
                    kind="variance_shrink", text=text, ts=ts,
                    details={
                        "axis": axis,
                        "label": label,
                        "from_var": v0,
                        "to_var": v1,
                        "days": days,
                    },
                )

        return None

    # ── Public introspection ─────────────────────────────────────────────

    @property
    def buffer_size(self) -> int:
        return len(self._samples)

    def recent_observations(self, limit: int = 10) -> list[dict]:
        """Last N observations as JSON-safe dicts (newest first)."""
        items: list[dict] = []
        for obs in reversed(self._observations):
            if len(items) >= limit:
                break
            items.append({
                "kind": obs.kind,
                "text": obs.text,
                "ts": obs.ts,
                "details": dict(obs.details),
            })
        return items

    def reset(self) -> None:
        self._samples.clear()
        self._observations.clear()
        self._last_sample_ts = -float("inf")
        self._last_analysis_ts = -float("inf")
        self._last_emit_ts = -float("inf")
        # Drift stats also reset — fresh substrate has no historical drifts
        self._balance_drift_stats = _DriftStats()
        self._axis_drift_stats = {}


def maybe_tick(rt: "Any") -> None:  # noqa: F821
    """Per-tick biological-antenna hook (extracted 2026-05-15 per logic
    audit finding A).

    Long-period (week-scale) trajectory check. Sampling gated к 1/min by
    default, analysis к 1/h — cheap calls every tick, work only when
    intervals elapsed. New observations emit `biological_antenna` SSE +
    stage workspace draft (user-approvable). Silent on failure — tick
    chain must not break.
    """
    from core.projections import balance
    try:
        rt.long_period_observer.maybe_sample(
            ts=rt.loop.ts,
            posteriors=rt.substrate.posteriors,
            balance=balance(rt.loop.state),
        )
        obs = rt.long_period_observer.maybe_analyze(ts=rt.loop.ts)
        if obs is None:
            return
        rt._emit_event("biological_antenna", {
            "observation_kind": obs.kind,
            "text": obs.text,
            "loop_ts": float(obs.ts),
            "details": dict(obs.details),
        })
        # variance_shrink = the substrate's OWN week-scale rigidity — posteriors
        # over-tightening on one axis. The slow sibling of fragility→converge_K:
        # a gentle perturb_K shakes the coupling just enough to stay foolish at
        # week scale (counter over-confidence), fired ONCE on detection (the
        # observer's emit-cooldown sets the cadence). Magnitude ∝ the measured
        # shrink fraction, reusing the structural converge_K_gain — no new
        # constant. Influence-side of the antenna observable (gap B).
        # Probe: scripts/variance_perturb_probe.py.
        if obs.kind == "variance_shrink":
            v0 = float(obs.details.get("from_var", 0.0))
            v1 = float(obs.details.get("to_var", 0.0))
            shrink = (v0 - v1) / v0 if v0 > 0.0 else 0.0  # ∈ (0.5, 1] when fired
            if shrink > 0.0:
                rt.substrate.phase_dynamics.perturb_K(
                    magnitude=rt.converge_K_gain * shrink)
        # Outside-view observation → user-approvable workspace draft
        # (Phase 3d). User confirms it into the graph as a memory, or
        # discards.
        draft_id = rt._stage_observation_draft(obs)
        if draft_id is not None:
            rt._emit_event("workspace_draft", {
                "draft_id": draft_id,
                "text": obs.text,
                "draft_kind": "observation_suggestion",
                "reason": f"biological_antenna:{obs.kind}",
                "loop_ts": float(obs.ts),
            })
    except Exception:
        swallowed()  # observer failure isolated — never breaks tick
