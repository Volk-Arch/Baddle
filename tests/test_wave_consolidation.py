"""Sleep cycle / consolidation tests — Session.consolidate + WaveBridge wrapper.

REM-style replay top-K memory entries — Hebbian strengthening без external
input. Tests verify:
- Empty / small memory returns early без mutation
- Replay actually changes W matrices (Hebbian learning fires)
- Tick advances by n_replays × replay_ticks
- Consolidation event tagged в memory с metadata
- Bridge wrapper updates last_consolidation_ts + persists state
- Auto-trigger from night_cycle Phase 10 produces summary
"""
from __future__ import annotations

import time
import numpy as np
import pytest

from src.wave_engine import Session, Configuration
from src.wave_engine.bridge import WaveBridge


@pytest.fixture
def fresh_session():
    """Session с deterministic seed, без time-of-day sync."""
    return Session(Configuration(seed=42, sync_time_to_now=False))


@pytest.fixture(autouse=True)
def reset_bridge():
    """Reset singleton перед/после каждого test."""
    WaveBridge.reset()
    yield
    WaveBridge.reset()


# ── Session.consolidate ──────────────────────────────────────────────────────


def test_consolidate_empty_memory_no_op(fresh_session):
    """Empty memory → returns early без tick advance."""
    s = fresh_session
    assert len(s.memory) == 0
    start_tick = s.tick
    summary = s.consolidate(n_replays=5)
    assert summary['replays'] == 0
    assert 'memory_too_small' in summary['reason']
    assert s.tick == start_tick  # no advancement


def test_consolidate_small_memory_no_op(fresh_session):
    """Memory с < n_replays entries → returns early."""
    s = fresh_session
    s.process_text('one two three')  # 3 words → 3 memory entries
    assert len(s.memory) == 3
    start_tick = s.tick
    summary = s.consolidate(n_replays=5)
    assert summary['replays'] == 0
    assert s.tick == start_tick


def test_consolidate_advances_tick(fresh_session):
    """Replay K × N ticks advances total tick count by K*N."""
    s = fresh_session
    s.process_text('alpha beta gamma delta epsilon zeta eta theta')
    assert len(s.memory) >= 5
    start_tick = s.tick
    summary = s.consolidate(n_replays=3, replay_ticks=10)
    assert summary['replays'] == 3
    expected_advance = 3 * 10
    assert s.tick == start_tick + expected_advance
    assert summary['tick_end'] - summary['tick_start'] == expected_advance


def test_consolidate_modifies_W_matrices(fresh_session):
    """Hebbian/STDP fires during replay — W_internal changes."""
    s = fresh_session
    s.process_text('focus attention rhythm coupling resonance')
    W_int_before = s.resonator.W_internal.copy()
    s.consolidate(n_replays=3, replay_ticks=15)
    W_int_after = s.resonator.W_internal
    # At least some weights change (STDP fires)
    delta = np.abs(W_int_after - W_int_before)
    assert delta.max() > 0.0, "W_internal unchanged — Hebbian не fired"


def test_consolidate_tags_event_in_memory(fresh_session):
    """Consolidation appends entry с kind='consolidation' + metadata."""
    s = fresh_session
    s.process_text('alpha beta gamma delta epsilon zeta')
    pre_count = len(s.memory)
    s.consolidate(n_replays=3, replay_ticks=10)
    assert len(s.memory) == pre_count + 1
    last = s.memory.entries[-1]
    assert last.kind == 'consolidation'
    assert last.metadata['n_replays'] == 3
    assert last.metadata['replay_ticks'] == 10
    assert len(last.metadata['replayed']) == 3


def test_consolidate_summary_includes_replayed_words(fresh_session):
    """Summary lists which memory entries got replayed."""
    s = fresh_session
    s.process_text('alpha beta gamma delta epsilon zeta')
    summary = s.consolidate(n_replays=2, replay_ticks=5)
    assert summary['replays'] == 2
    assert len(summary['replayed']) == 2
    for replayed in summary['replayed']:
        assert 'word' in replayed
        assert 'kind' in replayed
        assert 'similarity' in replayed
        assert 'source_tick' in replayed


# ── WaveBridge.consolidate wrapper ──────────────────────────────────────────


def test_bridge_consolidate_uninitialized():
    """Bridge без session → no-op."""
    bridge = WaveBridge.get()
    assert bridge._session is None
    summary = bridge.consolidate()
    assert summary['replays'] == 0
    assert summary['reason'] == 'session_not_initialized'


def test_bridge_consolidate_updates_last_ts(tmp_path):
    """Bridge tracks last_consolidation_ts + summary после успешной call."""
    bridge = WaveBridge.get(state_path=tmp_path,
                             config=Configuration(seed=42, sync_time_to_now=False))
    bridge.observe_user_message('alpha beta gamma delta epsilon zeta')
    assert bridge._last_consolidation_ts is None

    t0 = time.time()
    summary = bridge.consolidate(n_replays=3, replay_ticks=10)
    t1 = time.time()

    assert summary['replays'] == 3
    assert bridge._last_consolidation_ts is not None
    assert t0 <= bridge._last_consolidation_ts <= t1
    assert bridge._last_consolidation_summary == summary


def test_bridge_consolidate_persists_state(tmp_path):
    """Bridge auto-saves после consolidation — state directory populated."""
    bridge = WaveBridge.get(state_path=tmp_path,
                             config=Configuration(seed=42, sync_time_to_now=False))
    bridge.observe_user_message('one two three four five six seven')
    bridge.consolidate(n_replays=3, replay_ticks=5)
    assert (tmp_path / 'config.json').exists()
    assert (tmp_path / 'arrays.npz').exists()
    assert (tmp_path / 'metadata.json').exists()


def test_bridge_state_summary_includes_consolidation(tmp_path):
    """get_state_summary exposes last_consolidation_ts + summary."""
    bridge = WaveBridge.get(state_path=tmp_path,
                             config=Configuration(seed=42, sync_time_to_now=False))
    bridge.observe_user_message('alpha beta gamma delta epsilon zeta')

    # Before consolidation — null fields
    summary_pre = bridge.get_state_summary()
    assert summary_pre['initialized'] is True
    assert summary_pre['last_consolidation_ts'] is None
    assert summary_pre['last_consolidation_summary'] is None

    bridge.consolidate(n_replays=3, replay_ticks=5)

    summary_post = bridge.get_state_summary()
    assert summary_post['last_consolidation_ts'] is not None
    assert summary_post['last_consolidation_summary']['replays'] == 3


# ── Bounded inputs: sanity ────────────────────────────────────────────────


def test_consolidate_does_not_emit_events(fresh_session):
    """Consolidation использует Resonator.step напрямую (не process_text)
    → no generator.observe → no emission events. Это by design — replay
    силит pattern, не должен trigger новые focus/dissonance announcements."""
    s = fresh_session
    s.process_text('alpha beta gamma delta epsilon zeta eta theta iota kappa')
    events_before = len(s.events)
    s.consolidate(n_replays=5, replay_ticks=20)
    # No new events from consolidation itself
    assert len(s.events) == events_before
