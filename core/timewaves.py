"""TimeWaves — the body's day as a phase: the circadian rhythm (24 h is a biological constant, not tuning).

It runs on world time (`MainLoop.tick` steps it each moment). With `sync_to_now` it sets itself from the wall clock at
birth and on waking from a bundle, so the phase matches the real hour; time between sessions is not lived.
"""

from __future__ import annotations

import datetime as _dt
import os

import numpy as np


class TimeWaves:
    PERIODS_SEC = {"circadian": 24 * 3600}

    def __init__(self, sync_to_now: bool = True):
        self.sync_to_now = sync_to_now
        self.t_seconds = self._wall_clock_secs() if sync_to_now else 0.0

    @staticmethod
    def _wall_clock_secs() -> float:
        """The wall clock's time of day, s (midnight = 0) — or the time of day the run declares (`BADDLE_DAY_S`: a pinned
        run, `utils.determinism.pin`, is born at a declared hour, so two runs of a judge live the same day)."""
        day = os.environ.get("BADDLE_DAY_S")
        if day is not None:
            return float(day)
        now = _dt.datetime.now()
        return float(now.hour * 3600 + now.minute * 60 + now.second + now.microsecond / 1e6)

    def step(self, dt_seconds: float) -> None:
        self.t_seconds += dt_seconds

    @classmethod
    def phases_at(cls, t_seconds: float) -> np.ndarray:
        """Phases at any moment — a pure function of time, so a timestamp is its own address (nothing stored)."""
        t = float(t_seconds)
        return np.array([
            (2 * np.pi * t / period) % (2 * np.pi)
            for period in cls.PERIODS_SEC.values()
        ])

    def phases(self) -> np.ndarray:
        """The body's phases now: [circadian]."""
        return self.phases_at(self.t_seconds)

    def to_dict(self) -> dict:
        return {
            "t_seconds": float(self.t_seconds),
            "sync_to_now": bool(self.sync_to_now),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TimeWaves":
        """Waking from a bundle: with `sync_to_now` the clock comes back at the real hour (the gap is not lived)."""
        instance = cls.__new__(cls)
        instance.sync_to_now = bool(d["sync_to_now"])
        instance.t_seconds = instance._wall_clock_secs() if instance.sync_to_now else float(d["t_seconds"])
        return instance
