"""Stateful state-metric trackers — the ones a pure projection can't be.

`core/projections.py` holds projections that are «computed per tick, never
stored». A few V1 state metrics need persistent state — this module holds
those trackers.

  - HrvSurpriseTracker — a time-of-day-keyed HRV-coherence baseline. The
    «physical prediction error of the body» is `|hrv_coherence −
    baseline[time_of_day]|`, so the baseline must be learned + persisted.

(Phase 3c chunk 3 adds FocusResidue here too.)

Per planning/v3-merger-plan.md § Phase 3c + V1 substrate/rgk.py.
"""

from __future__ import annotations

# HRV-coherence baseline EMA decay. V1 used 0.99 — at one HRV snapshot every
# ~15s that is roughly a multi-day half-life: the baseline tracks «what is
# normal for this time of day» slowly, so a fast deviation reads as surprise.
HRV_BASELINE_DECAY = 0.99


def tod_bucket(hour: float) -> str:
    """Wall-clock hour → coarse time-of-day bucket.

    morning [5, 12) · day [12, 18) · evening [18, 23) · night otherwise.
    Per V1 rgk.py `_current_tod`.
    """
    h = int(hour) % 24
    if 5 <= h < 12:
        return "morning"
    if 12 <= h < 18:
        return "day"
    if 18 <= h < 23:
        return "evening"
    return "night"


class HrvSurpriseTracker:
    """Time-of-day-keyed HRV-coherence baseline → physical prediction error.

    Per V1 rgk.py — `hrv_surprise = |hrv_coherence − baseline[time_of_day]|`.
    Each of the four TOD buckets holds an EMA baseline, seeded on first
    sample and decayed by HRV_BASELINE_DECAY thereafter. `surprise` is 0
    until a bucket has been seeded — no baseline, no prediction error.

    Stateful — `feed` once per HRV snapshot, persisted in the data bundle.
    """

    def __init__(self) -> None:
        # bucket → EMA baseline; lazily seeded on the first sample per bucket
        self._baseline: dict[str, float] = {}

    def feed(self, hrv_coherence: float, hour: float) -> None:
        """Fold one HRV-coherence sample into its time-of-day baseline."""
        bucket = tod_bucket(hour)
        value = float(hrv_coherence)
        prior = self._baseline.get(bucket)
        if prior is None:
            self._baseline[bucket] = value  # seed
        else:
            self._baseline[bucket] = (
                HRV_BASELINE_DECAY * prior
                + (1.0 - HRV_BASELINE_DECAY) * value
            )

    def surprise(self, hrv_coherence: float, hour: float) -> float:
        """`|hrv_coherence − baseline[tod]|`. 0.0 if the bucket is unseeded."""
        bucket = tod_bucket(hour)
        baseline = self._baseline.get(bucket)
        if baseline is None:
            return 0.0
        return abs(float(hrv_coherence) - baseline)

    def baseline(self, hour: float) -> float | None:
        """Current baseline for the hour's bucket, or None if unseeded."""
        return self._baseline.get(tod_bucket(hour))

    def to_dict(self) -> dict:
        return {"baseline": dict(self._baseline)}

    @classmethod
    def from_dict(cls, d: dict) -> "HrvSurpriseTracker":
        inst = cls()
        for bucket, value in (d.get("baseline") or {}).items():
            inst._baseline[str(bucket)] = float(value)
        return inst
