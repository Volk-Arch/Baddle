"""Slice 3 — morning briefing posted into the chat feed once per morning,
gated by window + once/day + the assertiveness voice knob, and surfaced by
emissions.collect()."""

import datetime as dt
import time

import process.briefings as br
import process.emissions as emissions
from memory.graph import ActionGraph


# ── maybe_morning_briefing gating ──────────────────────────────────────────


class _Sub:
    def __init__(self, a=0.7):
        self.assertiveness = a


class _RT:
    def __init__(self, briefing, a=0.7):
        self._briefing = briefing
        self.substrate = _Sub(a)
        self.events = []
        self._last_morning_briefing_date = None

    def morning_briefing(self):
        return self._briefing

    def _emit_event(self, kind, payload):
        self.events.append((kind, payload))


_MORNING = dt.datetime(2026, 5, 21, 8, 0)    # 08:00 — inside the window
_NIGHT = dt.datetime(2026, 5, 21, 23, 0)
_FLOW = {"text": "Ресурс есть — можно браться за крупное.", "skip": False, "regime": "FLOW"}


def test_morning_briefing_posts_in_window():
    rt = _RT(_FLOW)
    txt = br.maybe_morning_briefing(rt, now=_MORNING)
    assert txt
    assert rt.events and rt.events[0][0] == "briefing"
    assert rt.events[0][1]["when"] == "morning"
    assert rt._last_morning_briefing_date == "2026-05-21"


def test_morning_briefing_once_per_day():
    rt = _RT(_FLOW)
    assert br.maybe_morning_briefing(rt, now=_MORNING)
    assert br.maybe_morning_briefing(rt, now=_MORNING) is None     # same day


def test_morning_briefing_outside_window():
    rt = _RT(_FLOW)
    assert br.maybe_morning_briefing(rt, now=_NIGHT) is None
    assert not rt.events


def test_morning_briefing_skips_rest_day_without_marking():
    rt = _RT({"text": "", "skip": True, "regime": "REST"})
    assert br.maybe_morning_briefing(rt, now=_MORNING) is None
    assert not rt.events
    assert rt._last_morning_briefing_date is None      # may lift later in morning


def test_morning_briefing_silent_assertiveness():
    rt = _RT(_FLOW, a=0.1)                              # silent → no proactive post
    assert br.maybe_morning_briefing(rt, now=_MORNING) is None
    assert not rt.events


# ── collect() surfaces briefing events ─────────────────────────────────────


class _Obs:
    def observations(self):
        return []


class _ESub:
    assertiveness = 0.7


class _ERT:
    def __init__(self, events):
        self._emitted_events = events       # lifecycle/briefing read this
        self._recent_events = []            # spontaneous step reads this
        self.long_period_observer = _Obs()
        self.graph = ActionGraph()
        self._last_sync_regime = "FLOW"
        self.substrate = _ESub()


def test_collect_surfaces_briefing():
    rt = _ERT([{"kind": "briefing", "ts": time.time(),
                "text": "доброе утро", "when": "morning"}])
    out = emissions.collect(rt, salience_floor=0.0)
    b = [e for e in out if e["kind"] == "briefing"]
    assert len(b) == 1
    assert b[0]["when"] == "morning"
