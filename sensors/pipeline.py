"""Sensor → posteriors update pipeline.

Path B (slow metrics) from HRV hybrid (см. blueprint § Layer 2 HRV pipeline):
observations → posteriors → coupling weights через Hebbian (long-term learning).

Path A (direct phase channels) — отдельный путь (sensor → fast oscillator units
в state vector). Не в этом модуле.
"""

from __future__ import annotations

from collections.abc import Iterable

from core.posteriors import SensorCorrelationTracker
from core.suppression_posterior import SuppressionPosterior

from .stream import SensorReading


def update_posteriors_from_reading(
    reading: SensorReading,
    posteriors: dict[str, SuppressionPosterior],
    tracker: SensorCorrelationTracker | None = None,
) -> dict[str, bool]:
    """Apply one reading через aggregate_multi_source к each posterior.

    Returns {axis_name: applied} — True если sensor had positive weight для axis.
    """
    if tracker is not None and reading.metrics:
        tracker.update(reading.metrics)
    results: dict[str, bool] = {}
    for axis_name, posterior in posteriors.items():
        applied = posterior.update(reading.metrics, ts=reading.ts, tracker=tracker)
        results[axis_name] = applied
    return results


def update_posteriors_from_stream(
    readings: Iterable[SensorReading],
    posteriors: dict[str, SuppressionPosterior],
    tracker: SensorCorrelationTracker | None = None,
) -> int:
    """Process iterable of readings. Returns count where any axis updated."""
    total_applied = 0
    for r in readings:
        results = update_posteriors_from_reading(r, posteriors, tracker)
        if any(results.values()):
            total_applied += 1
    return total_applied
