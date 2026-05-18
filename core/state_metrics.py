"""Stateful state-metric trackers — the ones a pure projection can't be.

`core/projections.py` holds projections that are «computed per tick, never
stored». A few V1 state metrics need persistent state — this module holds
those trackers.

  - HrvSurpriseTracker — a time-of-day-keyed HRV-coherence baseline. The
    «physical prediction error of the body» is `|hrv_coherence −
    baseline[time_of_day]|`, so the baseline must be learned + persisted.
  - FocusResidue — a cognitive-noise carry-over scalar. Decays per tick,
    bumped by unresolved dissonance + sync_regime switches.

Per V3 merger plan Phase 3c + V1 substrate/rgk.py.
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


# FocusResidue — cognitive-noise carry-over.
FOCUS_DECAY_PER_SECOND = 0.05 / 60.0   # V1 default — -0.05 per model minute
                                       # idle decay. Not magically tuned;
                                       # the «overload» issue Igor caught
                                       # was substrate-internal events
                                       # leaking into user-state, not slow
                                       # decay. See below — bumps now
                                       # user-only, accumulation rare.
FOCUS_DISSONANCE_BUMP = 0.05           # unused now — substrate's wave
                                       # dissonance is internal-state, не
                                       # user's cognitive load. Bump call
                                       # removed in runtime.py.
FOCUS_REGIME_SWITCH_BUMP = 0.15        # unused now — substrate's regime
                                       # flicker is internal chem dynamic,
                                       # NOT user's cognitive load. Bump
                                       # call removed in sync_regime_watcher.
FOCUS_TASK_COST_SCALE = 0.5            # V1 default — task completion's
                                       # cognitive cost leaves residue.
                                       # User-initiated → user-facing OK.


class FocusResidue:
    """Cognitive-noise carry-over scalar ∈ [0, 1].

    Decays slowly toward 0 (the mind settling); bumped up by unresolved
    dissonance and by sync_regime switches (V1's mode-switch analog — a
    context shift leaves residue behind). High residue → terser responses
    (a policy_router consumer) + a breathing-mode trigger.

    Per V1 rgk.py focus_residue. Stateful — `decay` per tick, `bump_*` on
    the trigger events; persisted in the data bundle.
    """

    def __init__(self, value: float = 0.0) -> None:
        self.value = max(0.0, min(1.0, float(value)))

    def decay(self, dt_seconds: float) -> None:
        """Relax toward 0 over `dt_seconds` of elapsed substrate time."""
        self.value = max(
            0.0, self.value - FOCUS_DECAY_PER_SECOND * max(0.0, dt_seconds),
        )

    def bump_dissonance(self) -> None:
        """One unresolved-dissonance event leaves cognitive noise behind."""
        self.value = min(1.0, self.value + FOCUS_DISSONANCE_BUMP)

    def bump_regime_switch(self) -> None:
        """A sync_regime transition is a context shift — leaves residue."""
        self.value = min(1.0, self.value + FOCUS_REGIME_SWITCH_BUMP)

    def bump_task_cost(self, cogload_cost: float) -> None:
        """A completed task's cognitive cost leaves carry-over residue.

        `cogload_cost` ∈ [0, 1] is the task's cogload-contour Power cost
        (process/task_power); a fraction persists as cognitive noise —
        closes the capacity loop (do costly cogwork → cogload pressure
        rises → the next task is gated harder).
        """
        self.value = min(
            1.0,
            self.value + FOCUS_TASK_COST_SCALE * max(0.0, float(cogload_cost)),
        )

    def to_dict(self) -> dict:
        return {"value": self.value}

    @classmethod
    def from_dict(cls, d: dict) -> "FocusResidue":
        return cls(value=float(d.get("value", 0.0)))
