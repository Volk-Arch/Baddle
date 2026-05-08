"""test_smoke.py — pytest smoke tests для wave_engine package.

Verifies public API works end-to-end. Detailed validation scripts —
prototypes/wave_engine/.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.wave_engine import (
    Configuration, Session, WaveBridge,
    RelationalResonator, TimeWaves,
    PhaseTextAdapter, StreamingPhaseAdapter,
    HRVPhaseAdapter, AudioPhaseAdapter,
    PhaseMemory, MemoryEntry,
    WaveGenerator, EmissionEvent,
)


def test_imports_resolve():
    """Public API symbols все importable."""
    assert callable(Session)
    assert callable(RelationalResonator)
    assert callable(WaveGenerator)


def test_configuration_defaults():
    """Default Configuration valid + topology computed."""
    c = Configuration()
    assert c.n_units == 64
    assert c.n_input_channels == 24
    assert c.n_channels == c.n_input_channels + c.n_time_channels + c.n_feedback_channels
    assert 0 < c.excitatory_ratio < 1


def test_configuration_round_trip(tmp_path: Path):
    """Configuration save/load preserves fields."""
    c1 = Configuration(n_units=128, excitatory_ratio=0.75, seed=99)
    c1.save(tmp_path / 'config.json')
    c2 = Configuration.load(tmp_path / 'config.json')
    assert c1.n_units == c2.n_units
    assert c1.excitatory_ratio == c2.excitatory_ratio
    assert c1.seed == c2.seed
    assert c1.n_channels == c2.n_channels


def test_resonator_basic_dynamics():
    """RelationalResonator step changes phases с input."""
    r = RelationalResonator(n_units=32, n_channels=10, seed=42)
    initial = r.phases.copy()
    for _ in range(20):
        r.step(np.random.uniform(0, 2 * np.pi, 10))
    # Phases should evolve (intrinsic + drive)
    assert not np.allclose(r.phases, initial)
    # Coherence в bounds
    assert 0 <= r.coherence() <= 1


def test_time_waves_advance():
    """TimeWaves step advances t_seconds."""
    tw = TimeWaves(sync_to_now=False)
    assert tw.t_seconds == 0.0
    tw.step(60.0)
    assert tw.t_seconds == 60.0
    phases = tw.phases()
    assert phases.shape == (3,)


def test_hrv_adapter_protocol():
    """HRV adapter follows phase protocol."""
    a = HRVPhaseAdapter(n_channels=3)
    p = a.encode(0.5)
    assert p.shape == (3,)
    assert np.all(p >= 0) and np.all(p < 2 * np.pi)
    # Different inputs differentiate
    assert not np.allclose(a.encode(0.2), a.encode(0.8))
    # None handled
    assert np.allclose(a.encode(None), 0)


def test_audio_adapter_protocol():
    """Audio adapter follows phase protocol."""
    a = AudioPhaseAdapter(n_channels=4)
    audio = np.random.randn(1000)
    p = a.encode(audio)
    assert p.shape == (4,)
    assert np.all(p >= 0) and np.all(p < 2 * np.pi)
    # None / empty handled
    assert np.allclose(a.encode(None), 0)
    assert np.allclose(a.encode(np.array([])), 0)


def test_session_text_processing():
    """Session.process_text full flow."""
    s = Session()
    events = s.process_text("calm relaxed peaceful")
    assert s.tick > 0
    assert len(s.memory) > 0
    assert isinstance(events, list)
    # Each memory entry has required fields
    for e in s.memory.entries:
        assert isinstance(e, MemoryEntry)
        assert e.phases_snapshot.shape[0] == s.config.n_units


def test_session_save_load_round_trip(tmp_path: Path):
    """Session state preserved через save → fresh session → load."""
    s1 = Session()
    s1.process_text("test phrase one")

    save_path = tmp_path / 'session_state'
    s1.save(save_path)

    s2 = Session()
    s2.load(save_path)

    # Resonator state matches
    assert np.allclose(s2.resonator.phases, s1.resonator.phases)
    assert np.allclose(s2.resonator.W_in, s1.resonator.W_in)
    assert np.allclose(s2.resonator.W_internal, s1.resonator.W_internal)
    # Memory preserved
    assert len(s2.memory) == len(s1.memory)
    assert [e.word for e in s2.memory.entries] == [e.word for e in s1.memory.entries]
    # Tick match
    assert s2.tick == s1.tick


def test_generator_rollout_preserves_state():
    """WaveGenerator.rollout не mutates actual resonator state."""
    s = Session()
    s.process_text("priming")
    phases_before = s.resonator.phases.copy()
    W_in_before = s.resonator.W_in.copy()

    n_input = s.config.n_input_channels + s.config.n_time_channels + s.config.n_feedback_channels
    hyp_input = np.zeros(n_input)
    result = s.generator.rollout(50, hyp_input)

    assert np.allclose(s.resonator.phases, phases_before)
    assert np.allclose(s.resonator.W_in, W_in_before)
    assert 'final_coherence' in result


def test_wave_bridge_observability(tmp_path: Path):
    """WaveBridge — Phase 1 observability mode.

    Bridge accepts user message, runs wave_engine, returns events.
    Auto-save + auto-load работают."""
    WaveBridge.reset()  # clean slate
    bridge = WaveBridge.get(state_path=tmp_path / 'wave_state')

    # Lazy init — session не создан до первого use
    assert bridge._session is None
    summary_before = bridge.get_state_summary()
    assert summary_before['initialized'] is False

    # First message creates session + processes
    events = bridge.observe_user_message("calm relaxed peaceful")
    assert isinstance(events, list)
    assert bridge._session is not None
    assert bridge.session.tick > 0
    assert len(bridge.session.memory) > 0

    summary_after = bridge.get_state_summary()
    assert summary_after['initialized']
    assert summary_after['memory_entries'] > 0
    assert 'coherence' in summary_after

    # Empty / whitespace message — no events
    no_ev = bridge.observe_user_message("")
    assert no_ev == []
    no_ev_ws = bridge.observe_user_message("   ")
    assert no_ev_ws == []

    # Manual save
    bridge.save_state()
    assert (tmp_path / 'wave_state' / 'config.json').exists()

    # New bridge instance loads existing state
    WaveBridge.reset()
    bridge2 = WaveBridge.get(state_path=tmp_path / 'wave_state')
    # Trigger lazy load via session access
    _ = bridge2.session
    assert bridge2.session.tick == bridge.session.tick
    assert len(bridge2.session.memory) == len(bridge.session.memory)


def test_phase_memory_kinds_and_metadata():
    """MemoryEntry kind + metadata fields work + filterable."""
    mem = PhaseMemory()
    n = 32
    p = np.random.uniform(0, 2 * np.pi, n)

    # Default kind = 'word'
    mem.add('hello', p, 0.5, 0.5, 1)
    assert mem.entries[0].kind == 'word'
    assert mem.entries[0].metadata == {}

    # Custom kind + metadata
    mem.add('focus_event', p, 0.7, 0.4, 2,
            kind='event',
            metadata={'emission_kind': 'focus', 'note': 'stable'})
    assert mem.entries[1].kind == 'event'
    assert mem.entries[1].metadata['emission_kind'] == 'focus'

    # Filter by kind
    words_only = mem.filter_by_kind('word')
    assert len(words_only) == 1
    events_only = mem.filter_by_kind('event')
    assert len(events_only) == 1

    # Recall с kind filter
    matches_word = mem.recall(p, top_k=5, kind='word')
    assert len(matches_word) == 1
    assert matches_word[0][1].kind == 'word'

    # Filter by metadata
    focus_events = mem.recall_by_metadata('emission_kind', 'focus')
    assert len(focus_events) == 1


def test_wave_bridge_observe_event(tmp_path: Path):
    """WaveBridge.observe_event для non-text system events."""
    WaveBridge.reset()
    bridge = WaveBridge.get(state_path=tmp_path / 'wave_state')

    # Trigger event
    events = bridge.observe_event(
        "morning_briefing",
        kind='event',
        metadata={'rpe': 0.5},
    )
    assert isinstance(events, list)

    # Memory should have entry с kind='event'
    sess = bridge.session
    event_entries = sess.memory.filter_by_kind('event')
    assert len(event_entries) == 1
    assert event_entries[0].word == 'morning_briefing'
    assert event_entries[0].metadata['rpe'] == 0.5


def test_wave_bridge_proxy_pattern(tmp_path: Path):
    """WaveBridge observes both user input + assistant responses.

    Memory entries tagged source='user' / source='assistant' для filtering."""
    WaveBridge.reset()
    bridge = WaveBridge.get(state_path=tmp_path / 'wave_state')

    # Simulate user → assistant exchange
    bridge.observe_user_message("how are you")
    bridge.observe_assistant_response("doing well, focused")

    sess = bridge.session
    assert len(sess.memory) > 0

    user_entries = [e for e in sess.memory.entries
                    if e.metadata.get('source') == 'user']
    assistant_entries = [e for e in sess.memory.entries
                         if e.metadata.get('source') == 'assistant']

    assert len(user_entries) > 0, "user-tagged entries expected"
    assert len(assistant_entries) > 0, "assistant-tagged entries expected"

    # Assistant entries reflect words from response
    assistant_words = {e.word for e in assistant_entries}
    assert 'doing' in assistant_words or 'well' in assistant_words

    # Custom metadata propagated
    bridge.observe_assistant_response(
        "morning briefing ready",
        metadata={'path': 'cmd', 'mode': 'briefing'},
    )
    briefing_entries = [e for e in sess.memory.entries
                        if e.metadata.get('mode') == 'briefing']
    assert len(briefing_entries) > 0


def test_emission_to_signal_conversion():
    """Wave emissions конвертируются в Baddle Signal objects."""
    from src.wave_engine.detector_facade import emission_to_signal, emissions_to_signals
    from src.wave_engine.generator import EmissionEvent
    import numpy as np

    ev = EmissionEvent(
        tick=42, kind='focus',
        phases=np.zeros(64),
        coherence=0.8, distinctness=0.5,
        note='R=0.80 > q75=0.65, stable',
    )
    sig = emission_to_signal(ev)
    assert sig.type == 'wave_focus'
    assert 0 <= sig.urgency <= 1
    assert sig.expires_at > 0
    assert sig.dedup_key is not None
    assert sig.source == 'wave_engine'
    assert sig.content['wave_kind'] == 'focus'
    assert sig.content['coherence'] == 0.8

    # Dissonance — higher urgency than focus
    ev2 = EmissionEvent(
        tick=43, kind='dissonance',
        phases=np.zeros(64),
        coherence=0.1, distinctness=0.5,
        note='R=0.10 below 0.85-2σ',
    )
    sig2 = emission_to_signal(ev2)
    assert sig2.urgency > sig.urgency

    # Batch
    sigs = emissions_to_signals([ev, ev2])
    assert len(sigs) == 2


def test_wave_bridge_get_recent_signals(tmp_path: Path):
    """WaveBridge.get_recent_signals returns Signal objects от recent emissions."""
    WaveBridge.reset()
    bridge = WaveBridge.get(state_path=tmp_path / 'wave_state')

    # Lazy session — нет emissions yet
    assert bridge.get_recent_signals() == []

    # Trigger session с some text
    bridge.observe_user_message("calm relaxed peaceful breathing focused")
    sigs = bridge.get_recent_signals()
    # signals list (может быть empty если no emissions, но возвращает list)
    assert isinstance(sigs, list)

    # Filter by tick — все после tick=999 = none (никаких emissions так далеко)
    filtered = bridge.get_recent_signals(since_tick=999999)
    assert filtered == []


def test_wave_bridge_observe_thinking_action(tmp_path: Path):
    """WaveBridge.observe_thinking_action — bridge nand thinking decisions."""
    WaveBridge.reset()
    bridge = WaveBridge.get(state_path=tmp_path / 'wave_state')

    # Simulate nand tick result (как от tick_emergent)
    action_dict = {
        'action': 'merge',
        'phase': 'collapse',
        'reason': 'τ_in passed, similar candidates available',
        'target': 5,
    }
    events = bridge.observe_thinking_action(action_dict)
    assert isinstance(events, list)

    # Memory should have entry с kind='thinking_action'
    sess = bridge.session
    thinking_entries = sess.memory.filter_by_kind('thinking_action')
    assert len(thinking_entries) == 1
    assert thinking_entries[0].metadata['nand_action'] == 'merge'
    assert thinking_entries[0].metadata['nand_phase'] == 'collapse'

    # Empty action dict → no entry
    n_before = len(thinking_entries)
    bridge.observe_thinking_action({})
    thinking_after = sess.memory.filter_by_kind('thinking_action')
    assert len(thinking_after) == n_before


def test_wave_bridge_user_feedback(tmp_path: Path):
    """observe_user_feedback — accepted/rejected/ignored events."""
    WaveBridge.reset()
    bridge = WaveBridge.get(state_path=tmp_path / 'wave_state')

    bridge.observe_user_feedback('accepted')
    bridge.observe_user_feedback('rejected', metadata={'response_id': 'abc'})

    sess = bridge.session
    fb_entries = sess.memory.filter_by_kind('feedback')
    assert len(fb_entries) == 2
    assert fb_entries[0].metadata['feedback_kind'] == 'accepted'
    assert fb_entries[1].metadata['feedback_kind'] == 'rejected'
    assert fb_entries[1].metadata['response_id'] == 'abc'


def test_wave_bridge_chem_snapshot(tmp_path: Path):
    """observe_chem_snapshot — РГК state correlation tracking."""
    WaveBridge.reset()
    bridge = WaveBridge.get(state_path=tmp_path / 'wave_state')

    bridge.observe_chem_snapshot(
        vector=[0.5, 0.4, 0.6, 0.55, 0.45],  # DA / 5HT / NE / ACh / GABA
        balance=1.0,
        mode='R',
    )
    sess = bridge.session
    chem_entries = sess.memory.filter_by_kind('chem_state')
    assert len(chem_entries) == 1
    e = chem_entries[0]
    assert e.metadata['mode'] == 'R'
    assert abs(e.metadata['balance'] - 1.0) < 1e-9
    assert abs(e.metadata['axis_DA'] - 0.5) < 1e-9
    assert abs(e.metadata['axis_GABA'] - 0.45) < 1e-9


def test_phase_memory_recall():
    """PhaseMemory recall returns most similar entry first."""
    mem = PhaseMemory()
    n = 64
    p1 = np.random.uniform(0, 2 * np.pi, n)
    p2 = np.random.uniform(0, 2 * np.pi, n)

    mem.add('first', p1, 0.5, 0.5, 1)
    mem.add('second', p2, 0.5, 0.5, 2)

    # Probe near p1 → recall 'first' first
    probe = p1 + np.random.uniform(-0.05, 0.05, n)
    matches = mem.recall(probe, top_k=2)
    assert len(matches) == 2
    assert matches[0][1].word == 'first'
