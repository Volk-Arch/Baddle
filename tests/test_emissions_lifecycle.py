"""Slice 2 — baddle's lifecycle events surface as 'life' emissions in the chat
feed, gated by assertiveness. Real (empty) ActionGraph; stub observer/substrate."""

import time

import process.emissions as emissions
from memory.graph import ActionGraph


class _Obs:
    def observations(self):
        return []


class _Sub:
    def __init__(self, assertiveness):
        self.assertiveness = assertiveness


class _RT:
    def __init__(self, events, assertiveness):
        self._emitted_events = events       # lifecycle/briefing read this
        self._recent_events = []            # spontaneous step reads this
        self.long_period_observer = _Obs()
        self.graph = ActionGraph()
        self._last_sync_regime = "FLOW"
        self.substrate = _Sub(assertiveness)


def _events():
    now = time.time()
    return [
        {"kind": "self_goal_set", "ts": now, "text": "Хочу разобраться: X"},
        {"kind": "wave_search", "ts": now, "text": "noise"},   # not lifecycle
    ]


def test_collect_voices_lifecycle_when_assertive():
    out = emissions.collect(_RT(_events(), 0.7), salience_floor=0.0)  # speak
    life = [e for e in out if e["kind"] == "life"]
    assert len(life) == 1
    assert life[0]["text"] == "Хочу разобраться: X"


def test_collect_silent_keeps_lifecycle_out_of_chat():
    out = emissions.collect(_RT(_events(), 0.1), salience_floor=0.0)  # silent
    assert not [e for e in out if e["kind"] == "life"]


def test_lifecycle_voice_text_frames_resolved_and_terses():
    done = {"kind": "self_goal_resolved", "outcome": "completed", "text": "X"}
    assert emissions._lifecycle_voice_text(done, False) == "Получилось: X"
    miss = {"kind": "self_goal_resolved", "outcome": "missed", "text": "X"}
    assert emissions._lifecycle_voice_text(miss, False) == "Не вышло: X"
    long = {"kind": "self_goal_set", "text": "a" * 100}
    terse = emissions._lifecycle_voice_text(long, True)
    assert terse.endswith("…") and len(terse) <= 60


def test_emit_event_buffers_to_emitted_events():
    """Contract: _emit_event must buffer EVERY event for history (not just push
    to SSE), else the change-log + emission feed never see lifecycle events."""
    from collections import deque

    from api.runtime import Runtime

    class _Stub:
        _event_subscribers = []
        _emitted_events = deque(maxlen=200)

    s = _Stub()
    Runtime._emit_event(s, "self_goal_set", {"text": "X"})
    assert [e["kind"] for e in s._emitted_events] == ["self_goal_set"]
    assert s._emitted_events[0]["text"] == "X"
