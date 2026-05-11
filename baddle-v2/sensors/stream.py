"""SensorStream — in-memory rolling buffer of sensor readings.

См. ../../docs/target-architecture.md § Layer 2 — Input channels.

Reading.metrics = `{sensor_name: value}` — directly feedable в
`BaddleAxisPosterior.update()` или `aggregate_multi_source()`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class SensorReading:
    """One observation event от sensor source."""
    ts: float
    source: str  # "polar_h10", "apple_watch", "manual", "simulator"
    kind: str    # "hrv_snapshot", "checkin", "engagement", "rr_event", etc.
    metrics: dict = field(default_factory=dict)  # {sensor_name: value}
    confidence: float = 1.0


class SensorStream:
    """Bounded rolling buffer. Не singleton; pass through dependency.

    Threading: NOT thread-safe by design. Если нужна concurrency — wrap
    в outer lock (в v2 single-threaded SDE loop предполагается).
    """

    def __init__(self, max_size: int = 2000):
        self._readings: deque[SensorReading] = deque(maxlen=max_size)

    def push(self, reading: SensorReading) -> None:
        self._readings.append(reading)

    def recent(
        self,
        kinds: set[str] | None = None,
        sources: set[str] | None = None,
        since_seconds: float | None = None,
        now: float | None = None,
    ) -> list[SensorReading]:
        result = list(self._readings)
        if kinds is not None:
            result = [r for r in result if r.kind in kinds]
        if sources is not None:
            result = [r for r in result if r.source in sources]
        if since_seconds is not None and now is not None:
            cutoff = now - since_seconds
            result = [r for r in result if cutoff <= r.ts <= now]
        return result

    def clear(self) -> None:
        self._readings.clear()

    def __len__(self) -> int:
        return len(self._readings)
