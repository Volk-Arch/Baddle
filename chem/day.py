"""TimeWaves — the body's day as a phase (circadian 24 h, a biological constant, not tuning), on world time;
`sync_to_now` sets it from the wall clock at birth and waking — time between sessions is not lived."""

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
        """Time of day, s (midnight = 0), or `BADDLE_DAY_S` — the hour a pinned run declares."""
        day = os.environ.get("BADDLE_DAY_S")
        if day is not None:
            return float(day)
        now = _dt.datetime.now()
        return float(now.hour * 3600 + now.minute * 60 + now.second + now.microsecond / 1e6)

    def step(self, dt_seconds: float) -> None:
        self.t_seconds += dt_seconds

    @classmethod
    def phases_at(cls, t_seconds: float) -> np.ndarray:
        """Phases, rad — a pure function of time (a timestamp is its own address, nothing stored)."""
        t = float(t_seconds)
        return np.array([
            (2 * np.pi * t / period) % (2 * np.pi)
            for period in cls.PERIODS_SEC.values()
        ])

    def phases(self) -> np.ndarray:
        return self.phases_at(self.t_seconds)

    def to_dict(self) -> dict:
        return {
            "t_seconds": float(self.t_seconds),
            "sync_to_now": bool(self.sync_to_now),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TimeWaves":
        instance = cls.__new__(cls)
        instance.sync_to_now = bool(d["sync_to_now"])
        instance.t_seconds = instance._wall_clock_secs() if instance.sync_to_now else float(d["t_seconds"])
        return instance
