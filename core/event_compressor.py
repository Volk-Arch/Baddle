"""Event compressor — two-tier substrate event history (week+ retention).

V2's `_recent_events` (wave recall/focus/dissonance) + `_recent_inter-
ventions` are hot FIFO buffers capped ~100/50 — they hold maybe hours of
history then evict. For «what did substrate do this week» we need bounded
long-term retention.

Principle ported от V1 `event_compressor.py`: keep meaningful, compress
the rest. Here = two tiers:

  - **Hot tier** (caller's existing FIFO buffers) — recent events full
    detail. Unchanged.
  - **Cold tier** (this primitive) — per-day compressed summaries. When
    the hot buffer evicts, the dropped events fold into the current day's
    bucket: kind tallies + mean coherence + intervention reasons + а
    top-K «notable» list (high-salience events kept verbatim).

Daily bucket shape:
    date              YYYY-MM-DD (local, stamped at fold time)
    events_total      count of wave events folded
    events_by_kind    {recall: N, focus: M, dissonance: K, ...}
    coherence_mean    mean coherence over folded events с а value
    interventions_total
    interventions_by_reason  {outcome_miss: N, 4f_flight: M, ...}
    notable           top-K events by salience (recall с high similarity +
                      text, strong interventions) — kept verbatim

Ring buffer cap DEFAULT_MAX_DAYS (60). Persisted в baddle.json bundle
alongside DailyChemLog — sibling cold-storage primitives.

Fold-time approximation: бuckets keyed by wall-clock date at the moment
of eviction, не the event's internal sim-time ts. In normal use events
evict within minutes-к-hours of creation, so fold-date ≈ event-date at
daily granularity. Acceptable for week-trend reading.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from typing import Any
from utils.swallow import swallowed


DEFAULT_MAX_DAYS = 60
DEFAULT_NOTABLE_PER_DAY = 5

# Intervention reasons that are inherently high-salience (substrate's
# significant moments — keep verbatim в notable list regardless of urgency).
_SALIENT_INTERVENTION_REASONS = frozenset({
    "outcome_miss", "task_abandon", "4f_fight", "4f_flight", "4f_freeze",
    "frustrated",
})


def _today_iso() -> str:
    return _dt.date.today().isoformat()


@dataclass
class EventCompressor:
    """Per-day compressed event summaries — cold tier of substrate's event
    history. Folded от hot FIFO buffers on eviction."""

    days: list[dict] = field(default_factory=list)  # oldest first
    max_days: int = DEFAULT_MAX_DAYS
    notable_per_day: int = DEFAULT_NOTABLE_PER_DAY

    # ── Bucket management ───────────────────────────────────────────────

    def _bucket(self, day_iso: str) -> dict:
        """Find or create the bucket for day_iso. New day evicts oldest
        beyond max_days. Buckets carry internal _coh_sum/_coh_n + _notable
        (heap-ish list of (salience, payload)) finalized on read."""
        for b in reversed(self.days):
            if b["date"] == day_iso:
                return b
        bucket = {
            "date": day_iso,
            "events_total": 0,
            "events_by_kind": {},
            "_coh_sum": 0.0,
            "_coh_n": 0,
            "interventions_total": 0,
            "interventions_by_reason": {},
            "_notable": [],  # list of {salience, kind, text, ts, meta}
        }
        self.days.append(bucket)
        self.days.sort(key=lambda b: b["date"])
        if len(self.days) > self.max_days:
            self.days = self.days[-self.max_days:]
        return bucket

    # ── Salience ────────────────────────────────────────────────────────

    @staticmethod
    def _event_salience(e: dict) -> float:
        """How «notable» а wave event is. recall с high similarity + text
        ranks highest; bare focus/dissonance near zero."""
        kind = e.get("kind", "")
        if kind == "recall":
            sim = e.get("similarity")
            base = 0.5 + (float(sim) if sim is not None else 0.0)
            if (e.get("text") or "").strip():
                base += 0.3
            return base
        # dissonance / focus — salient only at coherence extremes.
        coh = e.get("coherence")
        if coh is not None:
            c = float(coh)
            if c > 0.85 or c < 0.2:
                return 0.4
        return 0.0

    @staticmethod
    def _intervention_salience(itv: dict) -> float:
        """Only salient-reason interventions enter notable; urgency ranks
        within. Plain outcomes (task_complete etc.) tally but не surfaced
        verbatim — substrate's notable moments are the significant ones."""
        reason = itv.get("reason", "")
        if reason not in _SALIENT_INTERVENTION_REASONS:
            return 0.0
        urg = itv.get("urgency")
        return 0.5 + (float(urg) if urg is not None else 0.0)

    def _consider_notable(self, bucket: dict, payload: dict, salience: float) -> None:
        notable = bucket["_notable"]
        notable.append({"salience": round(salience, 3), **payload})
        notable.sort(key=lambda n: n["salience"], reverse=True)
        if len(notable) > self.notable_per_day:
            del notable[self.notable_per_day:]

    # ── Fold (called on hot-buffer eviction) ────────────────────────────

    def fold_events(
        self, evicted: list[dict], day_iso: str | None = None,
    ) -> None:
        """Fold evicted wave events into the day bucket."""
        if not evicted:
            return
        day_iso = day_iso or _today_iso()
        bucket = self._bucket(day_iso)
        for e in evicted:
            kind = str(e.get("kind", "unknown"))
            bucket["events_total"] += 1
            bucket["events_by_kind"][kind] = (
                bucket["events_by_kind"].get(kind, 0) + 1
            )
            coh = e.get("coherence")
            if coh is not None:
                try:
                    bucket["_coh_sum"] += float(coh)
                    bucket["_coh_n"] += 1
                except (TypeError, ValueError):
                    swallowed()
            sal = self._event_salience(e)
            if sal > 0:
                self._consider_notable(bucket, {
                    "kind": kind,
                    "text": (e.get("text") or "")[:120],
                    "ts": e.get("ts"),
                    "similarity": e.get("similarity"),
                }, sal)

    def fold_interventions(
        self, evicted: list[dict], day_iso: str | None = None,
    ) -> None:
        """Fold evicted interventions into the day bucket."""
        if not evicted:
            return
        day_iso = day_iso or _today_iso()
        bucket = self._bucket(day_iso)
        for itv in evicted:
            reason = str(itv.get("reason") or itv.get("kind") or "unknown")
            bucket["interventions_total"] += 1
            bucket["interventions_by_reason"][reason] = (
                bucket["interventions_by_reason"].get(reason, 0) + 1
            )
            sal = self._intervention_salience(itv)
            if sal > 0:
                self._consider_notable(bucket, {
                    "kind": f"intervention:{reason}",
                    "text": "",
                    "ts": itv.get("ts"),
                    "urgency": itv.get("urgency"),
                }, sal)

    # ── Query ───────────────────────────────────────────────────────────

    def recent_days(self, days: int = 7, today: str | None = None) -> list[dict]:
        """Newest-first finalized day summaries within last `days`.
        Finalizes coherence_mean от internal sums, drops private fields."""
        today = today or _today_iso()
        try:
            cutoff = (
                _dt.date.fromisoformat(today) - _dt.timedelta(days=days - 1)
            ).isoformat()
        except ValueError:
            cutoff = today
        out: list[dict] = []
        for b in reversed(self.days):
            if b["date"] < cutoff:
                break
            out.append(self._finalize(b))
        return out

    @staticmethod
    def _finalize(b: dict) -> dict:
        n = b.get("_coh_n", 0)
        coh_mean = (b["_coh_sum"] / n) if n > 0 else None
        return {
            "date": b["date"],
            "events_total": b["events_total"],
            "events_by_kind": dict(b["events_by_kind"]),
            "coherence_mean": round(coh_mean, 4) if coh_mean is not None else None,
            "interventions_total": b["interventions_total"],
            "interventions_by_reason": dict(b["interventions_by_reason"]),
            "notable": [dict(x) for x in b["_notable"]],
        }

    # ── Persistence ─────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return {
            "max_days": self.max_days,
            "notable_per_day": self.notable_per_day,
            "days": [dict(b) for b in self.days],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "EventCompressor":
        d = d or {}
        inst = cls(
            max_days=int(d.get("max_days", DEFAULT_MAX_DAYS)),
            notable_per_day=int(d.get("notable_per_day", DEFAULT_NOTABLE_PER_DAY)),
        )
        for b in d.get("days") or []:
            # Tolerant restore — backfill internal fields if missing.
            bucket = {
                "date": str(b.get("date", "")),
                "events_total": int(b.get("events_total", 0)),
                "events_by_kind": dict(b.get("events_by_kind") or {}),
                "_coh_sum": float(b.get("_coh_sum", 0.0)),
                "_coh_n": int(b.get("_coh_n", 0)),
                "interventions_total": int(b.get("interventions_total", 0)),
                "interventions_by_reason": dict(b.get("interventions_by_reason") or {}),
                "_notable": list(b.get("_notable") or []),
            }
            if bucket["date"]:
                inst.days.append(bucket)
        inst.days.sort(key=lambda b: b["date"])
        return inst
