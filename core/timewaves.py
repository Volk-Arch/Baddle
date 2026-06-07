"""TimeWaves — circadian / ultradian / infradian биологические rhythms.

Periods (24h day cycle, 90min focus/rest, weekly rhythm) — physical
constants биологии, не tuning. Delivered как phase channels к substrate,
feed Layer 2 input pipeline.

`sync_to_now=True` initializes phases from wall-clock — circadian phase
отвечает реальному часу дня.
"""

from __future__ import annotations

import datetime as _dt

import numpy as np


def week_seconds_from_iso(iso_ts: str) -> float | None:
    """Week-relative seconds (Monday 0:00 = 0) from an ISO-8601 timestamp.

    The week-offset coordinate `TimeWaves` runs in — lets any timestamped
    item (graph node `created_at`, …) be placed on the timewave cycles so
    its signature is recoverable от the timestamp alone. Returns None on
    unparseable input.
    """
    try:
        dt = _dt.datetime.fromisoformat(str(iso_ts))
    except (ValueError, TypeError):
        return None
    secs_today = (dt.hour * 3600 + dt.minute * 60 + dt.second
                  + dt.microsecond / 1e6)   # sub-second → continuous time
    return float(dt.weekday() * 86400 + secs_today)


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
        secs_today = (now.hour * 3600 + now.minute * 60 + now.second
                      + now.microsecond / 1e6)   # sub-second → continuous time
        return float(now.weekday() * 86400 + secs_today)

    def resync_to_wall_clock(self) -> None:
        """Re-sync `t_seconds` к real wall-clock когда sync_to_now=True.

        Без resync TimeWaves drifts между sessions (idle periods не tick'аются).
        """
        if self.sync_to_now:
            self.t_seconds = self._wall_clock_secs_week()

    def step(self, dt_seconds: float) -> None:
        self.t_seconds += dt_seconds

    @classmethod
    def phases_at(cls, t_seconds: float) -> np.ndarray:
        """Timewave phases at an arbitrary moment — pure function of time.

        `phases()` is `phases_at(self.t_seconds)`. Lets any timestamped
        item recover its 3-channel timewave signature без storing it —
        time itself is the address (см. tools/time_reverse_experiment.py).
        """
        t = float(t_seconds)
        return np.array([
            (2 * np.pi * t / period) % (2 * np.pi)
            for period in cls.PERIODS_SEC.values()
        ])

    def phases(self) -> np.ndarray:
        """Returns 3 channel phases [circadian, ultradian, infradian]."""
        return self.phases_at(self.t_seconds)

    def decoded_clock(self) -> dict:
        """Reconstruct wall-clock from 3 phases (v1 parity).

        Circadian phase → seconds in day → HH:MM. Infradian phase → day-of-
        week. Ultradian → 90-min sub-cycle position (0..1). Это substrate's
        sense of time, encoded в waves и read обратно.

        Returns {hour, minute, hour_decimal, day_of_week, ultradian_pos,
                 clock_str, day_str}.
        """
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
        instance.sync_to_now = bool(d.get("sync_to_now", True))
        instance.t_seconds = float(d.get("t_seconds", 0.0))
        instance.resync_to_wall_clock()  # no-op если sync_to_now=False
        return instance
