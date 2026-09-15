"""TimeWaves — circadian / ultradian / infradian rhythms as three phases.

Periods (24 h, 90 min, a week) are biological constants, not tuning. `sync_to_now=True` sets the phases from the
wall clock, so the circadian phase matches the real hour.
"""

from __future__ import annotations

import datetime as _dt

import numpy as np


class TimeWaves:
    PERIODS_SEC = {
        "circadian": 24 * 3600,
        "ultradian": 90 * 60,
        "infradian": 7 * 24 * 3600,
    }

    def __init__(self, sync_to_now: bool = True):
        self.sync_to_now = sync_to_now
        if sync_to_now:
            self.t_seconds = self._wall_clock_secs_week()
        else:
            self.t_seconds = 0.0

    @staticmethod
    def _wall_clock_secs_week() -> float:
        """Current wall-clock time as week-relative offset (Monday 0:00 = 0)."""
        import datetime as _dt
        now = _dt.datetime.now()
        secs_today = (now.hour * 3600 + now.minute * 60 + now.second
                      + now.microsecond / 1e6)   # sub-second → continuous time
        return float(now.weekday() * 86400 + secs_today)

    def resync_to_wall_clock(self) -> None:
        """Re-sync `t_seconds` to the wall clock when sync_to_now: idle time between sessions is not ticked."""
        if self.sync_to_now:
            self.t_seconds = self._wall_clock_secs_week()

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
        """Returns 3 channel phases [circadian, ultradian, infradian]."""
        return self.phases_at(self.t_seconds)

    def decoded_clock(self) -> dict:
        """Wall clock decoded back from the phases: circadian → HH:MM, infradian → weekday, ultradian → 0..1 of 90 min."""
        days_ru = ["пн", "вт", "ср", "чт", "пт", "сб", "вс"]
        phs = self.phases()
        circ, ultra, infra = float(phs[0]), float(phs[1]), float(phs[2])
        secs_in_day = (circ / (2 * np.pi)) * (24 * 3600)
        hour_dec = secs_in_day / 3600.0
        hour = int(hour_dec) % 24
        minute = int((hour_dec - hour) * 60) % 60
        day_idx = int((infra / (2 * np.pi)) * 7) % 7
        ultra_pos = ultra / (2 * np.pi)  # 0..1 в 90-min cycle
        return {
            "hour": hour,
            "minute": minute,
            "hour_decimal": round(hour_dec, 3),
            "day_of_week": days_ru[day_idx],
            "day_idx": day_idx,
            "ultradian_pos": round(ultra_pos, 3),
            "clock_str": f"{hour:02d}:{minute:02d}",
            "day_str": days_ru[day_idx],
        }

    def to_dict(self) -> dict:
        return {
            "t_seconds": float(self.t_seconds),
            "sync_to_now": bool(self.sync_to_now),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TimeWaves":
        instance = cls.__new__(cls)
        instance.sync_to_now = bool(d["sync_to_now"])
        instance.t_seconds = float(d["t_seconds"])
        instance.resync_to_wall_clock()  # no-op если sync_to_now=False
        return instance
