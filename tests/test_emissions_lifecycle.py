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
        self._recent_events = events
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
