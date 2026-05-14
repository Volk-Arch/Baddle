"""HRV event-based compression — log only meaningful events, не raw RR.

Mirrors прицип `[8]` ontology «время = счётчик стабилизаций»: на диск
попадает только то что **меняет state** (transitions, anomalies, drift),
а raw RR держится в RAM rolling buffer для онлайн-метрик. Это сокращает
sensor log в 100-1000× — за счёт того что 99%+ RR readings repeat
recent norm и не несут новой информации.

## Event kinds

| Kind | Trigger | Detail |
|---|---|---|
| `transition`         | Zone changes (recovery↔stress↔overload) | `from_zone`, `to_zone`, `rmssd`, `coh`, `hr` |
| `anomaly_spike`      | Single RR delta > 2σ relative recent window | `rr_ms`, `delta_ms`, `sigma`, `z` |
| `autonomic_strain`   | Sustained high stress (>20 min above threshold) | `duration_s`, `mean_stress`, `max_stress` |
| `baseline_update`    | Personal RMSSD baseline shifts > 5ms (TD #5) | `before_ms`, `after_ms`, `delta_ms` |

## Storage

`data/hrv_events.jsonl` append-only. Каждое event ~80-120 bytes vs ~80 bytes
per raw RR + write throttle 1/sec. Net reduction: ~100-1000× в long term
(events ~ 5-50/day vs RR ~50000/day at 1Hz Polar).

## Не перетаскиваем raw RR через события

Если нужны raw RR за окно — `manager.get_rr_intervals()` возвращает rolling
buffer (~2-10 минут в памяти). Для post-hoc analytics долгого окна — events
+ aggregated `hrv_snapshot` ones (5-min cadence) достаточно.
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, asdict
from typing import Optional

from ..storage.paths import HRV_EVENTS_FILE

log = logging.getLogger(__name__)


# ── Event kinds ─────────────────────────────────────────────────────────────

KIND_TRANSITION = "transition"
KIND_ANOMALY_SPIKE = "anomaly_spike"
KIND_AUTONOMIC_STRAIN = "autonomic_strain"
KIND_BASELINE_UPDATE = "baseline_update"


# ── Zone derivation ─────────────────────────────────────────────────────────

ZONE_RECOVERY = "recovery"   # low stress, baseline-aligned
ZONE_NORMAL = "normal"        # mid range
ZONE_STRESS = "stress"        # elevated stress
ZONE_OVERLOAD = "overload"   # severe stress sustained


def derive_zone(stress: Optional[float]) -> str:
    """Discrete zone от continuous stress ∈ [0, 1]. None → 'unknown'."""
    if stress is None:
        return "unknown"
    if stress < 0.2:
        return ZONE_RECOVERY
    if stress < 0.5:
        return ZONE_NORMAL
    if stress < 0.75:
        return ZONE_STRESS
    return ZONE_OVERLOAD


# ── Event data model ────────────────────────────────────────────────────────

@dataclass
class HRVEvent:
    """One compressed HRV event. Persisted к hrv_events.jsonl."""
    ts: float
    kind: str
    detail: dict
    confidence: float = 1.0

    def to_json(self) -> str:
        return json.dumps({
            "ts": round(self.ts, 3),
            "kind": self.kind,
            "detail": self.detail,
            "confidence": round(self.confidence, 2),
        }, ensure_ascii=False)


# ── Detector ────────────────────────────────────────────────────────────────

class HRVEventDetector:
    """Stateful detector — RR + snapshots → events. Thread-safe singleton.

    Feed methods:
        feed_rr(rr_ms)  — каждый RR interval (high freq)
        feed_snapshot(rmssd, coherence, stress, ...)  — periodic aggregate
        feed_baseline(new_baseline_ms)  — TD #5 baseline EMA update

    Emits HRVEvent через `_emit()` → memory deque + append к hrv_events.jsonl.
    """

    # Anomaly detection thresholds
    RR_HISTORY_SIZE = 30  # rolling window для z-score sigma estimate
    ANOMALY_Z_THRESHOLD = 2.5  # σ multiplier для spike detection

    # Strain thresholds
    STRAIN_STRESS_THRESHOLD = 0.6   # stress level above which to count
    STRAIN_DURATION_SEC = 1200       # 20 min minimum sustained
    STRAIN_COOLDOWN_SEC = 1800       # 30 min cooldown между событиями

    # Baseline drift
    BASELINE_DELTA_THRESHOLD_MS = 5.0  # min change для emit event

    # In-memory event buffer для quick query без чтения файла
    MEMORY_LIMIT = 500

    def __init__(self):
        self._lock = threading.Lock()
        # RR rolling history для anomaly z-score
        self._rr_history: deque[float] = deque(maxlen=self.RR_HISTORY_SIZE)
        # Last observed zone (для transition detection)
        self._last_zone: str = "unknown"
        # Strain accumulator
        self._strain_started_ts: Optional[float] = None
        self._strain_max: float = 0.0
        self._strain_sum: float = 0.0
        self._strain_n: int = 0
        self._last_strain_emit_ts: float = 0.0
        # Baseline tracking (для drift event)
        self._last_baseline_ms: Optional[float] = None
        # Event memory buffer
        self._events: deque[HRVEvent] = deque(maxlen=self.MEMORY_LIMIT)

    # ── Feed methods ────────────────────────────────────────────────────

    def feed_rr(self, rr_ms: float, *, ts: Optional[float] = None) -> Optional[HRVEvent]:
        """One RR interval. Detects anomaly_spike via rolling z-score."""
        ts = ts or time.time()
        with self._lock:
            # Anomaly check needs minimum history для meaningful sigma
            if len(self._rr_history) >= self.RR_HISTORY_SIZE - 1:
                mean = sum(self._rr_history) / len(self._rr_history)
                var = sum((x - mean) ** 2 for x in self._rr_history) / max(len(self._rr_history) - 1, 1)
                sigma = math.sqrt(var)
                if sigma > 0:
                    z = (rr_ms - mean) / sigma
                    if abs(z) >= self.ANOMALY_Z_THRESHOLD:
                        ev = HRVEvent(
                            ts=ts, kind=KIND_ANOMALY_SPIKE,
                            detail={
                                "rr_ms": round(rr_ms, 1),
                                "mean_ms": round(mean, 1),
                                "sigma_ms": round(sigma, 1),
                                "z": round(float(z), 2),
                            },
                        )
                        self._rr_history.append(rr_ms)
                        return self._emit_locked(ev)
            self._rr_history.append(rr_ms)
            return None

    def feed_snapshot(self, *, rmssd: Optional[float] = None,
                       coherence: Optional[float] = None,
                       stress: Optional[float] = None,
                       heart_rate: Optional[float] = None,
                       ts: Optional[float] = None) -> list[HRVEvent]:
        """Periodic HRV aggregate. Detects transitions + autonomic_strain."""
        ts = ts or time.time()
        emitted: list[HRVEvent] = []
        with self._lock:
            # Zone transition
            new_zone = derive_zone(stress)
            if new_zone != "unknown" and new_zone != self._last_zone \
                    and self._last_zone != "unknown":
                ev = HRVEvent(
                    ts=ts, kind=KIND_TRANSITION,
                    detail={
                        "from_zone": self._last_zone,
                        "to_zone": new_zone,
                        "rmssd_ms": round(rmssd, 1) if rmssd is not None else None,
                        "coherence": round(coherence, 3) if coherence is not None else None,
                        "stress": round(stress, 3) if stress is not None else None,
                        "heart_rate_bpm": round(heart_rate, 1) if heart_rate is not None else None,
                    },
                )
                emitted.append(self._emit_locked(ev))
            if new_zone != "unknown":
                self._last_zone = new_zone

            # Strain accumulation: stress sustained above threshold
            if stress is not None:
                if stress >= self.STRAIN_STRESS_THRESHOLD:
                    if self._strain_started_ts is None:
                        self._strain_started_ts = ts
                        self._strain_max = stress
                        self._strain_sum = stress
                        self._strain_n = 1
                    else:
                        self._strain_max = max(self._strain_max, stress)
                        self._strain_sum += stress
                        self._strain_n += 1
                        duration = ts - self._strain_started_ts
                        cooldown_ok = (ts - self._last_strain_emit_ts) >= self.STRAIN_COOLDOWN_SEC
                        if duration >= self.STRAIN_DURATION_SEC and cooldown_ok:
                            ev = HRVEvent(
                                ts=ts, kind=KIND_AUTONOMIC_STRAIN,
                                detail={
                                    "duration_s": round(duration, 0),
                                    "mean_stress": round(self._strain_sum / self._strain_n, 3),
                                    "max_stress": round(self._strain_max, 3),
                                    "samples": self._strain_n,
                                },
                            )
                            emitted.append(self._emit_locked(ev))
                            self._last_strain_emit_ts = ts
                else:
                    # stress dropped — reset accumulator
                    self._strain_started_ts = None
                    self._strain_max = 0.0
                    self._strain_sum = 0.0
                    self._strain_n = 0
        return emitted

    def feed_baseline(self, new_baseline_ms: float,
                       *, ts: Optional[float] = None) -> Optional[HRVEvent]:
        """TD #5 personal baseline updated. Emit если drift > threshold."""
        ts = ts or time.time()
        with self._lock:
            if self._last_baseline_ms is None:
                self._last_baseline_ms = new_baseline_ms
                return None
            delta = new_baseline_ms - self._last_baseline_ms
            if abs(delta) < self.BASELINE_DELTA_THRESHOLD_MS:
                return None
            ev = HRVEvent(
                ts=ts, kind=KIND_BASELINE_UPDATE,
                detail={
                    "before_ms": round(self._last_baseline_ms, 1),
                    "after_ms": round(new_baseline_ms, 1),
                    "delta_ms": round(delta, 1),
                },
            )
            self._last_baseline_ms = new_baseline_ms
            return self._emit_locked(ev)

    # ── Persistence + memory ────────────────────────────────────────────

    def _emit_locked(self, event: HRVEvent) -> HRVEvent:
        """Append к memory + jsonl. Caller holds lock."""
        self._events.append(event)
        try:
            HRV_EVENTS_FILE.parent.mkdir(parents=True, exist_ok=True)
            with HRV_EVENTS_FILE.open("a", encoding="utf-8") as f:
                f.write(event.to_json() + "\n")
        except OSError as e:
            log.debug(f"[hrv_events] persist failed: {e}")
        log.info("hrv event [%s] %s", event.kind, event.detail)
        return event

    def recent(self, limit: int = 50,
               kinds: Optional[list[str]] = None) -> list[HRVEvent]:
        """In-memory recent events (newest last). Optional kind filter."""
        kinds_set = set(kinds) if kinds else None
        with self._lock:
            out = [e for e in self._events
                    if kinds_set is None or e.kind in kinds_set]
            return out[-limit:]

    def reset(self) -> None:
        """Clear все state. Только для tests."""
        with self._lock:
            self._rr_history.clear()
            self._last_zone = "unknown"
            self._strain_started_ts = None
            self._strain_max = 0.0
            self._strain_sum = 0.0
            self._strain_n = 0
            self._last_baseline_ms = None
            self._events.clear()


# ── Singleton ───────────────────────────────────────────────────────────────

_detector: Optional[HRVEventDetector] = None


def get_detector() -> HRVEventDetector:
    global _detector
    if _detector is None:
        _detector = HRVEventDetector()
    return _detector


def reset_detector_for_test() -> None:
    """Test-only: drop singleton. Производственный code не использует."""
    global _detector
    if _detector is not None:
        _detector.reset()
    _detector = None
