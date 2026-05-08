"""Wave idle loop + voluntary tests.

Verify:
- Session.idle_tick advances tick + fires emissions when conditions met
- WaveIdleLoop start/stop lifecycle
- notify_user_activity resets silence timer
- Silence threshold gate — no idle ticks until N sec inactive
- Voluntary endpoint filters z>=threshold recalls
"""
from __future__ import annotations

import time
import threading
import numpy as np
import pytest

from src.wave_engine import Session, Configuration
from src.wave_engine.bridge import WaveBridge
from src.wave_engine.idle_loop import WaveIdleLoop
from src.wave_engine.generator import EmissionEvent


@pytest.fixture(autouse=True)
def reset_bridge():
    WaveBridge.reset()
    yield
    # Stop any running idle loop before reset
    b = WaveBridge._instance
    if b and b._idle_loop and b._idle_loop.is_running:
        b._idle_loop.stop(timeout=1.0)
    WaveBridge.reset()


@pytest.fixture
def fresh_session():
    return Session(Configuration(seed=42, sync_time_to_now=False))


@pytest.fixture
def fresh_bridge(tmp_path):
    return WaveBridge.get(state_path=tmp_path,
                            config=Configuration(seed=42, sync_time_to_now=False))


# ── Session.idle_tick ─────────────────────────────────────────────────


def test_idle_tick_advances_tick(fresh_session):
    """Single idle_tick advances session.tick by 1."""
    s = fresh_session
    start_tick = s.tick
    s.idle_tick()
    assert s.tick == start_tick + 1


def test_idle_tick_silent_input_default(fresh_session):
    """Idle tick без sensor — silent (zero) text channels."""
    s = fresh_session
    # No exception, tick advances
    result = s.idle_tick()
    # result может быть None (no emission) — это OK
    assert s.tick > 0


def test_idle_tick_with_sensor_input(fresh_session):
    """Sensor phases drive input channels."""
    s = fresh_session
    n_inp = s.config.n_input_channels
    sensor_phases = np.random.uniform(0, 2 * np.pi, n_inp)
    s.idle_tick(sensor_phases)
    assert s.tick > 0


def test_idle_tick_pads_short_sensor_input(fresh_session):
    """3-channel HRV phases padded to n_input_channels (24)."""
    s = fresh_session
    short_phases = np.array([0.1, 0.2, 0.3])  # 3 channels, n_inp=24
    s.idle_tick(short_phases)  # Should not crash, pads with zeros
    assert s.tick > 0


def test_idle_tick_truncates_long_sensor_input(fresh_session):
    """Too-long input truncated, не crash."""
    s = fresh_session
    long_phases = np.random.uniform(0, 2 * np.pi, 100)  # >> 24
    s.idle_tick(long_phases)
    assert s.tick > 0


def test_idle_tick_history_appended(fresh_session):
    """coherence_history grows by 1 after idle_tick."""
    s = fresh_session
    pre = len(s.coherence_history)
    s.idle_tick()
    assert len(s.coherence_history) == pre + 1
    assert len(s.distinctness_history) == pre + 1


# ── WaveIdleLoop ──────────────────────────────────────────────────────


def test_idle_loop_start_stop(fresh_bridge):
    """start/stop lifecycle — no-op if already in target state."""
    loop = WaveIdleLoop(fresh_bridge)
    assert not loop.is_running
    loop.start()
    assert loop.is_running
    loop.start()  # idempotent
    assert loop.is_running
    loop.stop(timeout=1.0)
    assert not loop.is_running


def test_idle_loop_status_dict(fresh_bridge):
    """get_status returns standard dict shape."""
    loop = WaveIdleLoop(fresh_bridge)
    s = loop.get_status()
    assert "is_running" in s
    assert "interval_sec" in s
    assert "silence_threshold_sec" in s
    assert "ticks_total" in s
    assert "is_silent" in s


def test_notify_user_activity_resets_silence(fresh_bridge):
    """notify_user_activity sets last_user_activity_ts → not silent."""
    loop = WaveIdleLoop(fresh_bridge)
    # Force into silent state
    loop._last_user_activity_ts = time.time() - 10000  # 2.7h назад
    assert loop._is_in_silence()
    # Notify resets
    loop.notify_user_activity()
    assert not loop._is_in_silence()


def test_idle_tick_skipped_when_recent_activity(fresh_bridge):
    """Loop skips _idle_tick_once если user активен < SILENT_INPUT_THRESHOLD."""
    fresh_bridge.observe_user_message("alpha beta gamma")
    sess = fresh_bridge._session
    pre_tick = sess.tick

    loop = WaveIdleLoop(fresh_bridge)
    loop.notify_user_activity()  # just now
    # Manually invoke check (bypasses sleep)
    if loop._is_in_silence():
        loop._idle_tick_once()
    # Should be silent — not silent because just notified
    assert not loop._is_in_silence()
    # Tick не должен advance (loop skips)
    assert sess.tick == pre_tick


def test_idle_tick_advances_when_silent(fresh_bridge):
    """Force silence + invoke _idle_tick_once → tick advances."""
    fresh_bridge.observe_user_message("alpha beta gamma")
    sess = fresh_bridge._session
    pre_tick = sess.tick

    loop = WaveIdleLoop(fresh_bridge)
    loop._last_user_activity_ts = time.time() - 10000  # force silence
    loop._idle_tick_once()
    assert sess.tick == pre_tick + 1
    assert loop._ticks_total == 1


# ── Bridge integration ────────────────────────────────────────────────


def test_bridge_observe_notifies_idle(fresh_bridge):
    """Bridge.observe_user_message resets idle silence timer."""
    fresh_bridge.observe_user_message("alpha")
    fresh_bridge.start_idle()
    loop = fresh_bridge._idle_loop
    # Force into silence
    loop._last_user_activity_ts = time.time() - 10000
    assert loop._is_in_silence()
    # Observe new message — should notify
    fresh_bridge.observe_user_message("beta")
    assert not loop._is_in_silence()
    fresh_bridge.stop_idle()


def test_bridge_start_stop_idle(fresh_bridge):
    """Bridge start_idle/stop_idle returns status dict."""
    fresh_bridge.observe_user_message("alpha")
    s1 = fresh_bridge.start_idle()
    assert s1["is_running"] is True
    s2 = fresh_bridge.stop_idle()
    assert s2["is_running"] is False


def test_bridge_get_idle_status_no_loop(fresh_bridge):
    """get_idle_status before start — ever_started=False."""
    s = fresh_bridge.get_idle_status()
    assert s["is_running"] is False
    assert s["ever_started"] is False
