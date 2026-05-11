"""TimeWaves — circadian / ultradian / infradian биологические rhythms.

Periods (24h day cycle, 90min focus/rest, weekly rhythm) — physical
constants биологии, не tuning. Delivered как phase channels к substrate,
feed Layer 2 input pipeline.

`sync_to_now=True` initializes phases from wall-clock — circadian phase
отвечает реальному часу дня.
"""

from __future__ import annotations

import numpy as np


class TimeWaves:
    PERIODS_SEC = {
        "circadian": 24 * 3600,
        "ultradian": 90 * 60,
        "infradian": 7 * 24 * 3600,
    }
    N_CHANNELS = len(PERIODS_SEC)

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
        secs_today = now.hour * 3600 + now.minute * 60 + now.second
        return float(now.weekday() * 86400 + secs_today)

    def resync_to_wall_clock(self) -> None:
        """Re-sync `t_seconds` к real wall-clock когда sync_to_now=True.

        Без resync TimeWaves drifts между sessions (idle periods не tick'аются).
        """
        if self.sync_to_now:
            self.t_seconds = self._wall_clock_secs_week()

    def step(self, dt_seconds: float) -> None:
        self.t_seconds += dt_seconds

    def phases(self) -> np.ndarray:
        """Returns 3 channel phases [circadian, ultradian, infradian]."""
        return np.array([
            (2 * np.pi * self.t_seconds / period) % (2 * np.pi)
            for period in self.PERIODS_SEC.values()
        ])

    def to_dict(self) -> dict:
        return {
            "t_seconds": float(self.t_seconds),
            "sync_to_now": bool(self.sync_to_now),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TimeWaves":
        instance = cls.__new__(cls)
        instance.sync_to_now = bool(d.get("sync_to_now", True))
        instance.t_seconds = float(d.get("t_seconds", 0.0))
        instance.resync_to_wall_clock()  # no-op если sync_to_now=False
        return instance
