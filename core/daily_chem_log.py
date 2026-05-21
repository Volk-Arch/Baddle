"""Daily chem-axis aggregates — substrate's «week trend» source-of-truth.

Per-tick instant chem snapshots aren't useful for «what happened за
неделю» — too noisy. This primitive accumulates substrate-axis means
per calendar day (local date) so trend lines can render без storing
every tick's state.

Stored fields per day:
  date (YYYY-MM-DD)
  chem_means [DA, 5HT, NE, plasticity, GABA] — running mean over samples
  energy_mean — Layer 2 autonomic reservoir mean
  valence_mean — Layer 3 mood weather mean
  balance_mean — (DA·NE·ACh)/(5HT·GABA) projection mean
  sample_count — number of accumulated samples
  completed_count — done goal/task tally for the day (filled by Runtime)

Ring buffer capped at DEFAULT_MAX_DAYS (60). Persisted в baddle.json
bundle as sibling к ActionLog / CategoryCalibration.

Rollover: when `record(today)` sees а new date, the previous day's
accumulator is finalized + pushed к entries, новый день starts с
fresh sum.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from typing import Any

import numpy as np


DEFAULT_MAX_DAYS = 60


@dataclass
class _DayAccumulator:
    """Running sum для one day's samples. Mean = sum / count при finalize."""

    date: str  # YYYY-MM-DD
    chem_sum: list = field(default_factory=lambda: [0.0] * 5)
    energy_sum: float = 0.0
    valence_sum: float = 0.0
    balance_sum: float = 0.0
    sample_count: int = 0
    completed_count: int = 0

    def add_sample(
        self, chem: list | np.ndarray,
        energy: float, valence: float, balance: float,
    ) -> None:
        for i, v in enumerate(list(chem)[:5]):
            self.chem_sum[i] += float(v)
        self.energy_sum += float(energy)
        self.valence_sum += float(valence)
        self.balance_sum += float(balance)
        self.sample_count += 1

    def finalize(self) -> dict:
        n = max(1, self.sample_count)
        return {
            "date": self.date,
            "chem_means": [round(s / n, 4) for s in self.chem_sum],
            "energy_mean": round(self.energy_sum / n, 4),
            "valence_mean": round(self.valence_sum / n, 4),
            "balance_mean": round(self.balance_sum / n, 4),
            "sample_count": self.sample_count,
            "completed_count": self.completed_count,
        }

    def to_dict(self) -> dict:
        return {
            "date": self.date,
            "chem_sum": list(self.chem_sum),
            "energy_sum": self.energy_sum,
            "valence_sum": self.valence_sum,
            "balance_sum": self.balance_sum,
            "sample_count": self.sample_count,
            "completed_count": self.completed_count,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "_DayAccumulator":
        return cls(
            date=str(d.get("date", "")),
            chem_sum=list(d.get("chem_sum") or [0.0] * 5),
            energy_sum=float(d.get("energy_sum", 0.0)),
            valence_sum=float(d.get("valence_sum", 0.0)),
            balance_sum=float(d.get("balance_sum", 0.0)),
            sample_count=int(d.get("sample_count", 0)),
            completed_count=int(d.get("completed_count", 0)),
        )


def _today_iso() -> str:
    return _dt.date.today().isoformat()


@dataclass
class DailyChemLog:
    """Per-day chem-aggregate ringbuffer.

    Records samples via `record_sample()` — accumulator handles rollover
    automatically когда calendar date changes. Finalized entries surfaced
    через `recent(days)` for trend rendering.
    """

    entries: list[dict] = field(default_factory=list)
    current: _DayAccumulator | None = None
    max_days: int = DEFAULT_MAX_DAYS

    def record_sample(
        self,
        chem: list | np.ndarray,
        energy: float = 0.5,
        valence: float = 0.0,
        balance: float = 1.0,
        today: str | None = None,
    ) -> None:
        """Add one sample к the live day's accumulator. Triggers rollover
        if today differs от current accumulator's date."""
        today = today or _today_iso()
        if self.current is None or self.current.date != today:
            self._rollover(today)
        assert self.current is not None
        self.current.add_sample(chem, energy, valence, balance)

    def record_completion(self, today: str | None = None) -> None:
        """Bump today's completed_count. Called от Runtime hooks on goal/
        task complete — surfaces «done count» в the daily entry."""
        today = today or _today_iso()
        if self.current is None or self.current.date != today:
            self._rollover(today)
        assert self.current is not None
        self.current.completed_count += 1

    def _rollover(self, new_date: str) -> None:
        if self.current is not None and self.current.sample_count > 0:
            self.entries.append(self.current.finalize())
            if len(self.entries) > self.max_days:
                self.entries = self.entries[-self.max_days:]
        self.current = _DayAccumulator(date=new_date)

    def recent(self, days: int = 7, today: str | None = None) -> list[dict]:
        """Newest-first list of finalized day entries within last `days`,
        plus the live (in-progress) day если has samples. Gaps NOT filled —
        caller renders empty days from date arithmetic."""
        today = today or _today_iso()
        try:
            cutoff = (_dt.date.fromisoformat(today)
                      - _dt.timedelta(days=days - 1)).isoformat()
        except ValueError:
            cutoff = today
        out: list[dict] = []
        if self.current is not None and self.current.sample_count > 0:
            out.append(self.current.finalize())
        for e in reversed(self.entries):
            if e.get("date", "") < cutoff:
                break
            if not out or out[-1].get("date") != e.get("date"):
                out.append(e)
        return out

    def to_dict(self) -> dict:
        return {
            "max_days": self.max_days,
            "entries": list(self.entries),
            "current": self.current.to_dict() if self.current else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DailyChemLog":
        d = d or {}
        inst = cls(max_days=int(d.get("max_days", DEFAULT_MAX_DAYS)))
        inst.entries = list(d.get("entries") or [])
        cur = d.get("current")
        if cur:
            inst.current = _DayAccumulator.from_dict(cur)
        return inst
