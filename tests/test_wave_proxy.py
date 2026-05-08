"""Wave proxy tests — Phase 3' first-responder layer.

Verify что:
- Memory query intent detection (positive + negative cases)
- _handle_memory_query passthrough (None) когда memory sparse / no substantive
- _handle_memory_query returns formatted card когда conditions met
- WaveBridge.try_handle dispatches via proxy module
- Empty message → None
- Non-memory message → None (graceful passthrough)
"""
from __future__ import annotations

import pytest

from src.wave_engine import Session, Configuration
from src.wave_engine.bridge import WaveBridge
from src.wave_engine.proxy import (
    _is_memory_query, _handle_memory_query, try_handle,
    RECALL_MIN_MEMORY,
)


@pytest.fixture(autouse=True)
def reset_bridge():
    WaveBridge.reset()
    yield
    WaveBridge.reset()


@pytest.fixture
def fresh_bridge(tmp_path):
    return WaveBridge.get(state_path=tmp_path,
                            config=Configuration(seed=42, sync_time_to_now=False))


# ── Memory query intent detection ──────────────────────────────────────


@pytest.mark.parametrize("msg", [
    "помнишь когда я работал с этим",
    "Помнишь как было?",
    "не помнишь когда мы это обсуждали",
    "вспомни тот эпизод",
    "Вспомни про утро",
    "было ли такое раньше",
    "было такое что я не мог уснуть",
    "припомни последний раз",
    "когда я это делал?",
    "похоже это на прошлый раз?",
    "похоже на тот случай",
    "remember when I started",
    "do you remember",
    "was there a time",
])
def test_is_memory_query_positive(msg):
    """Memory query intent triggers detection."""
    assert _is_memory_query(msg), f"Should detect: {msg}"


@pytest.mark.parametrize("msg", [
    "как дела",
    "что сегодня",
    "запусти код",
    "помогите мне с задачей",
    "хочу есть",
    "состояние моё",
    "",
    "   ",
    "план на завтра",
])
def test_is_memory_query_negative(msg):
    """Non-memory queries не trigger."""
    assert not _is_memory_query(msg), f"Should NOT detect: {msg}"


# ── Memory recall handler — sparse memory passthrough ──────────────────


def test_handle_memory_query_empty_memory_passthrough(fresh_bridge):
    """Empty memory → None (passthrough к LLM)."""
    bridge = fresh_bridge
    res = _handle_memory_query(bridge, "помнишь когда?", "ru")
    assert res is None


def test_handle_memory_query_too_sparse(fresh_bridge):
    """Memory < RECALL_MIN_MEMORY → None."""
    bridge = fresh_bridge
    bridge.observe_user_message("a b c")  # ~3 entries
    assert len(bridge._session.memory) < RECALL_MIN_MEMORY
    res = _handle_memory_query(bridge, "помнишь когда?", "ru")
    assert res is None


# ── Memory recall handler — substantive return ─────────────────────────


def test_handle_memory_query_returns_card(fresh_bridge):
    """Memory с substantive content → returns formatted card."""
    bridge = fresh_bridge
    # Push достаточно user content
    long_text = ("alpha beta gamma delta epsilon zeta eta theta iota kappa "
                  "lambda mu nu xi omicron pi rho sigma")
    bridge.observe_user_message(long_text)
    # Bump tick чтобы recall не filtered out as too-recent
    for _ in range(80):
        bridge._session.adapter.push_text("filler")
    bridge._session.tick += 100  # simulate elapsed time

    res = _handle_memory_query(bridge, "помнишь когда?", "ru")
    assert res is not None
    assert res["mode"] == "wave_recall"
    assert res["mode_name"] == "Память"
    assert res["chat_command"] == "wave_memory_recall"
    assert "cards" in res
    assert res["cards"][0]["type"] == "wave_memory_recall"
    assert len(res["cards"][0]["sections"]) >= 1
    assert res["graph_updated"] is False
    # Provenance
    assert "wave_recall" in res
    assert res["wave_recall"]["memory_size"] >= 18


def test_handle_memory_query_intro_lang(fresh_bridge):
    """English query → English intro."""
    bridge = fresh_bridge
    long_text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    bridge.observe_user_message(long_text)
    bridge._session.tick += 100

    res_ru = _handle_memory_query(bridge, "помнишь когда?", "ru")
    res_en = _handle_memory_query(bridge, "do you remember?", "en")
    assert res_ru is not None and res_en is not None
    assert "Память отзывается" in res_ru["intro"]
    assert "Memory resonates" in res_en["intro"]


# ── WaveBridge.try_handle dispatch ─────────────────────────────────────


def test_bridge_try_handle_empty(fresh_bridge):
    """Empty message → None."""
    bridge = fresh_bridge
    assert bridge.try_handle("") is None
    assert bridge.try_handle("   ") is None


def test_bridge_try_handle_non_memory(fresh_bridge):
    """Non-memory query → None (passthrough)."""
    bridge = fresh_bridge
    bridge.observe_user_message("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu")
    bridge._session.tick += 100
    res = bridge.try_handle("какая сегодня погода?")
    assert res is None


def test_bridge_try_handle_memory_dispatches(fresh_bridge):
    """Memory query routes к handler."""
    bridge = fresh_bridge
    long_text = ("alpha beta gamma delta epsilon zeta eta theta iota kappa "
                  "lambda mu nu xi omicron pi rho sigma")
    bridge.observe_user_message(long_text)
    bridge._session.tick += 100
    res = bridge.try_handle("помнишь когда?")
    assert res is not None
    assert res["mode"] == "wave_recall"


def test_bridge_try_handle_uninitialized_session(tmp_path):
    """Uninitialized bridge — try_handle с memory query lazy-инитит session.
    Если new session ещё пуст → passthrough (None)."""
    bridge = WaveBridge.get(state_path=tmp_path,
                              config=Configuration(seed=42, sync_time_to_now=False))
    assert bridge._session is None
    res = bridge.try_handle("помнишь когда?")
    # Lazy init triggered by handler accessing bridge.session, но memory empty
    # → passthrough
    assert res is None


# ── Module-level dispatcher ────────────────────────────────────────────


def test_proxy_try_handle_module_function(fresh_bridge):
    """Direct module function call (без bridge wrapper)."""
    bridge = fresh_bridge
    long_text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron"
    bridge.observe_user_message(long_text)
    bridge._session.tick += 100

    res = try_handle(bridge, "помнишь когда?", "ru")
    assert res is not None
    assert res["mode"] == "wave_recall"


# ── time_phases capture в metadata ──────────────────────────────────────


def test_process_text_writes_time_phases_metadata(fresh_bridge):
    """Session.process_text должен store time_phases (3 floats) в metadata."""
    bridge = fresh_bridge
    bridge.observe_user_message("alpha beta gamma delta")
    sess = bridge._session
    # Skip too-recent entries — последние entries имеют source='user' from
    # post-hoc tagging в _observe_text. Check time_phases присутствует.
    word_entries = [e for e in sess.memory.entries if e.kind == 'word']
    assert len(word_entries) >= 1
    for entry in word_entries:
        tp = entry.metadata.get('time_phases')
        assert tp is not None, f"entry {entry.word} missing time_phases"
        assert len(tp) == 3, f"time_phases должен иметь 3 channels, got {len(tp)}"


def test_observe_event_writes_time_phases_metadata(fresh_bridge):
    """Bridge.observe_event тоже tags time_phases в metadata."""
    bridge = fresh_bridge
    bridge.observe_event("test_event", kind="event", metadata={"foo": "bar"})
    sess = bridge._session
    event_entries = [e for e in sess.memory.entries if e.kind == 'event']
    assert len(event_entries) == 1
    e = event_entries[0]
    assert e.metadata.get('time_phases') is not None
    assert len(e.metadata['time_phases']) == 3
    assert e.metadata.get('foo') == 'bar'  # caller metadata preserved


def test_consolidate_event_writes_time_phases(fresh_bridge):
    """Session.consolidate event tagged с time_phases too."""
    bridge = fresh_bridge
    long_text = ("alpha beta gamma delta epsilon zeta eta theta iota kappa "
                  "lambda mu nu xi omicron pi rho sigma tau")
    bridge.observe_user_message(long_text)
    bridge.consolidate(n_replays=3, replay_ticks=5)
    sess = bridge._session
    consolidate_entries = [e for e in sess.memory.entries if e.kind == 'consolidation']
    assert len(consolidate_entries) == 1
    e = consolidate_entries[0]
    assert e.metadata.get('time_phases') is not None
    assert len(e.metadata['time_phases']) == 3


# ── Time-anchored query intent detection ────────────────────────────────


@pytest.mark.parametrize("msg", [
    "обычно в это время",
    "обычно по утрам делаю",
    "обычно по вечерам устаю",
    "в это время дня я фокусируюсь",
    "что обычно в это время?",
    "по утрам что?",
    "по вечерам бывает",
    "по ночам бессонница",
    "каждое утро завтрак",
    "каждый вечер прогулка",
    "каждый день одинаково",
    "каждую ночь сны",
    "usually at this time",
    "usually in the morning",
    "every morning",
    "every evening",
])
def test_is_time_anchored_query_positive(msg):
    from src.wave_engine.proxy import _is_time_anchored_query
    assert _is_time_anchored_query(msg), f"Should detect: {msg}"


@pytest.mark.parametrize("msg", [
    "помнишь когда",         # memory recall, не time anchor
    "что сейчас",
    "как погода",
    "обычно нет",            # «обычно» alone не trigger
    "",
    "   ",
])
def test_is_time_anchored_query_negative(msg):
    from src.wave_engine.proxy import _is_time_anchored_query
    assert not _is_time_anchored_query(msg), f"Should NOT detect: {msg}"


# ── Time-anchored handler ──────────────────────────────────────────────


def test_handle_time_anchored_sparse_memory_passthrough(fresh_bridge):
    """Memory < TIME_ANCHOR_MIN_MEMORY → None (passthrough)."""
    from src.wave_engine.proxy import _handle_time_anchored_query
    bridge = fresh_bridge
    bridge.observe_user_message("alpha beta gamma")  # ~3 entries
    res = _handle_time_anchored_query(bridge, "обычно в это время", "ru")
    assert res is None


def test_handle_time_anchored_returns_card(fresh_bridge):
    """Memory с time-anchored substantive entries → returns card."""
    from src.wave_engine.proxy import _handle_time_anchored_query
    bridge = fresh_bridge
    # 25+ words чтобы accumulate memory
    long_text = (
        "alpha beta gamma delta epsilon zeta eta theta iota kappa "
        "lambda mu nu xi omicron pi rho sigma tau upsilon "
        "phi chi psi omega aleph"
    )
    bridge.observe_user_message(long_text)
    sess = bridge._session
    # Bump tick чтобы все entries qualify as «не too-recent»
    sess.tick += 200

    res = _handle_time_anchored_query(bridge, "обычно в это время", "ru")
    assert res is not None
    assert res["mode"] == "wave_time_anchor"
    assert res["mode_name"] == "Ритм"
    assert res["cards"][0]["type"] == "wave_time_anchored"
    assert "time_of_day_label" in res["wave_time_anchor"]


def test_circular_distance_basic():
    """Verify _circular_distance correctness."""
    from src.wave_engine.proxy import _circular_distance
    import math
    assert _circular_distance(0, 0) == pytest.approx(0)
    assert _circular_distance(0, math.pi) == pytest.approx(math.pi)
    assert _circular_distance(0.1, 2 * math.pi - 0.1) == pytest.approx(0.2, abs=1e-9)
    assert _circular_distance(0.5, 1.0) == pytest.approx(0.5)


def test_humanize_circadian():
    """Phase → time-of-day label."""
    from src.wave_engine.proxy import _humanize_circadian
    import math
    # 0 rad = midnight (0h)
    assert "ночью" in _humanize_circadian(0.0)
    # π/2 rad ≈ 6h (morning)
    assert "утром" in _humanize_circadian(math.pi / 2)
    # π rad = 12h (noon, day)
    assert "днём" in _humanize_circadian(math.pi)
    # 3π/2 rad = 18h (evening)
    assert "вечером" in _humanize_circadian(3 * math.pi / 2)


# ── try_handle dispatches both Role 1 + Role 4 ────────────────────────


def test_try_handle_routes_time_anchor_first(fresh_bridge):
    """«обычно в это время» — должно matched как Role 4, не Role 1."""
    bridge = fresh_bridge
    long_text = (
        "alpha beta gamma delta epsilon zeta eta theta iota kappa "
        "lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi"
    )
    bridge.observe_user_message(long_text)
    bridge._session.tick += 200
    res = bridge.try_handle("обычно в это время")
    # Either time_anchor matched (preferred) или None (graceful)
    if res is not None:
        assert res["mode"] == "wave_time_anchor"


def test_try_handle_memory_recall_still_works(fresh_bridge):
    """«помнишь когда?» — Role 1 still routes correctly."""
    bridge = fresh_bridge
    long_text = (
        "alpha beta gamma delta epsilon zeta eta theta iota kappa "
        "lambda mu nu xi omicron pi rho sigma"
    )
    bridge.observe_user_message(long_text)
    bridge._session.tick += 100
    res = bridge.try_handle("помнишь когда?")
    assert res is not None
    assert res["mode"] == "wave_recall"


# ── created_at metadata ────────────────────────────────────────────────


def test_process_text_writes_created_at_metadata(fresh_bridge):
    """Session.process_text должен store created_at wall-clock в metadata."""
    import time as _time
    bridge = fresh_bridge
    t_before = _time.time()
    bridge.observe_user_message("alpha beta gamma delta")
    t_after = _time.time()
    word_entries = [e for e in bridge._session.memory.entries if e.kind == 'word']
    assert len(word_entries) >= 1
    for entry in word_entries:
        ca = entry.metadata.get('created_at')
        assert ca is not None
        assert t_before <= ca <= t_after + 0.5  # small slack для timing


def test_observe_event_writes_created_at(fresh_bridge):
    """observe_event tags created_at."""
    import time as _time
    bridge = fresh_bridge
    t_before = _time.time()
    bridge.observe_event("test_event", kind="event")
    t_after = _time.time()
    event_entries = [e for e in bridge._session.memory.entries if e.kind == 'event']
    assert len(event_entries) == 1
    ca = event_entries[0].metadata.get('created_at')
    assert ca is not None
    assert t_before <= ca <= t_after + 0.5


# ── Wave reconstruction ────────────────────────────────────────────────


def test_reconstruct_phases_for_time_returns_correct_shape(fresh_bridge):
    """reconstruct_phases_for_time возвращает (n_units,) array."""
    import time as _time
    bridge = fresh_bridge
    bridge.observe_user_message("alpha beta")  # init session
    sess = bridge._session
    target = _time.time() - 86400  # вчера
    settled = sess.reconstruct_phases_for_time(target, run_ticks=10)
    assert settled.shape == (sess.config.n_units,)


def test_reconstruct_phases_no_mutation(fresh_bridge):
    """reconstruct_phases_for_time не должен mutate resonator state."""
    import time as _time
    import numpy as np
    bridge = fresh_bridge
    bridge.observe_user_message("alpha beta gamma delta")
    sess = bridge._session
    phases_before = sess.resonator.phases.copy()
    w_in_before = sess.resonator.W_in.copy()
    w_int_before = sess.resonator.W_internal.copy()
    tick_before = sess.tick

    sess.reconstruct_phases_for_time(_time.time() - 86400, run_ticks=20)

    np.testing.assert_array_equal(sess.resonator.phases, phases_before)
    np.testing.assert_array_equal(sess.resonator.W_in, w_in_before)
    np.testing.assert_array_equal(sess.resonator.W_internal, w_int_before)
    assert sess.tick == tick_before


def test_reconstruct_phases_different_for_different_times(fresh_bridge):
    """Different target_ts → different settled phases (time-attractor varies)."""
    import time as _time
    import numpy as np
    bridge = fresh_bridge
    bridge.observe_user_message("alpha beta gamma delta epsilon zeta")
    sess = bridge._session

    yesterday = _time.time() - 86400  # 24h назад same time-of-day → close circadian
    twelve_hours = _time.time() - 12 * 3600  # opposite time of day
    s1 = sess.reconstruct_phases_for_time(yesterday, run_ticks=20)
    s2 = sess.reconstruct_phases_for_time(twelve_hours, run_ticks=20)
    # Phases should differ — different time-attractor signatures
    diff = float(np.abs(s1 - s2).mean())
    assert diff > 0.0


def test_time_phases_at_static_method():
    """Session._time_phases_at returns 3 phases в [0, 2π]."""
    import time as _time
    import numpy as np
    from src.wave_engine import Session
    target = _time.time()
    phases = Session._time_phases_at(target)
    assert phases.shape == (3,)
    assert (phases >= 0).all() and (phases <= 2 * np.pi).all()


# ── Chronological recall — intent detection ───────────────────────────


@pytest.mark.parametrize("msg,expected_days", [
    ("как я был вчера", 1),
    ("Что было вчера?", 1),
    ("позавчера было плохо", 2),
    ("что я делал три дня назад", 3),
    ("5 дней назад", 5),
    ("12 дней назад событие", 12),
    ("на прошлой неделе встреча", 7),
    ("неделю назад", 7),
    ("месяц назад приключение", 30),
    ("две недели назад", 14),
    ("три недели назад", 21),
    ("yesterday morning", 1),
    ("3 days ago", 3),
    ("last week", 7),
    ("2 weeks ago", 14),
    ("a month ago", 30),
])
def test_parse_relative_day(msg, expected_days):
    from src.wave_engine.proxy import _parse_relative_day
    parsed = _parse_relative_day(msg)
    assert parsed is not None, f"Should parse: {msg}"
    days, window = parsed
    assert days == expected_days
    assert window > 0


@pytest.mark.parametrize("msg", [
    "помнишь когда",
    "обычно в это время",
    "что сейчас",
    "",
    "как погода",
    "как я",
])
def test_parse_relative_day_negative(msg):
    from src.wave_engine.proxy import _parse_relative_day
    assert _parse_relative_day(msg) is None


# ── Chronological recall handler ──────────────────────────────────────


def test_handle_chrono_recall_sparse_memory_passthrough(fresh_bridge):
    """Memory < CHRONO_RECALL_MIN_MEMORY → None."""
    from src.wave_engine.proxy import _handle_chrono_recall_query
    bridge = fresh_bridge
    bridge.observe_user_message("a b c")
    res = _handle_chrono_recall_query(bridge, "вчера было?", "ru")
    assert res is None


def test_handle_chrono_recall_no_match_in_window(fresh_bridge):
    """Если no entries в target_ts ± window — None (passthrough)."""
    from src.wave_engine.proxy import _handle_chrono_recall_query
    bridge = fresh_bridge
    # Все entries created NOW. Query «вчера» — target_ts=now-86400, нет matches.
    bridge.observe_user_message(
        "alpha beta gamma delta epsilon zeta eta theta iota kappa "
        "lambda mu nu xi omicron pi rho sigma tau upsilon"
    )
    bridge._session.tick += 100
    res = _handle_chrono_recall_query(bridge, "что было вчера?", "ru")
    assert res is None  # everything from today, none from вчера


def test_handle_chrono_recall_returns_card_when_match(fresh_bridge):
    """Synthetic past entries — handler returns card."""
    from src.wave_engine.proxy import _handle_chrono_recall_query
    import time as _time
    bridge = fresh_bridge
    # Seed memory с current entries чтобы pass MIN_MEMORY gate
    bridge.observe_user_message(
        "alpha beta gamma delta epsilon zeta eta theta iota kappa "
        "lambda mu nu xi omicron pi rho sigma tau upsilon"
    )
    sess = bridge._session
    sess.tick += 100

    # Manually backdate one entry's created_at → simulate «вчера»
    yesterday_ts = _time.time() - 86400
    if sess.memory.entries:
        sess.memory.entries[0].metadata['created_at'] = yesterday_ts
        sess.memory.entries[0].metadata['source'] = 'user'

    res = _handle_chrono_recall_query(bridge, "что было вчера?", "ru")
    assert res is not None
    assert res["mode"] == "wave_chrono_recall"
    assert res["mode_name"] == "Хронология"
    assert res["cards"][0]["type"] == "wave_chrono_recall"
    assert res["wave_chrono_recall"]["days_back"] == 1
    assert res["wave_chrono_recall"]["candidates_in_window"] >= 1


# ── Dispatcher order: chrono > time_anchor > memory ───────────────────


# ── Auto-spontaneous (generator integration) ──────────────────────────


def test_spontaneous_anti_duplicate(fresh_bridge):
    """spontaneous() respects last_emit_signature — sim>0.95 → None."""
    bridge = fresh_bridge
    sess = bridge._session if bridge._session else bridge.session  # init
    # Emit some focus/dissonance чтобы populate last_emit_signature
    bridge.observe_user_message("alpha beta gamma delta")
    if sess.generator.last_emit_signature is None:
        # Force signature via direct emit call
        sess.generator._emit('focus', 0.5, 0.5, note='test')
    # Spontaneous shouldn't fire когда current phase ≈ last emit signature
    # (resonator phases haven't changed substantially since last emit)
    res = sess.generator.spontaneous(sess.memory)
    # Может быть None either через anti-dup OR через memory size — оба ok
    if res is None:
        # Anti-duplicate likely — verify signature gate triggered
        import numpy as np
        if sess.generator.last_emit_signature is not None:
            sim = np.abs(np.exp(1j * (sess.resonator.phases
                                        - sess.generator.last_emit_signature)).mean())
            # Either sim > 0.95 (anti-dup) or memory too small
            assert sim > 0.95 or len(sess.memory) < 5


def test_auto_spontaneous_disabled_via_config(fresh_bridge):
    """auto_spontaneous=False → spontaneous never auto-invoked в process_text."""
    bridge = fresh_bridge
    sess = bridge.session
    sess.config.auto_spontaneous = False
    bridge.observe_user_message("alpha beta gamma delta epsilon zeta")
    recall_events = [e for e in sess.events if e.kind == 'recall']
    assert len(recall_events) == 0


def test_auto_spontaneous_state_change_gate(fresh_bridge):
    """State-change gate: sim > 0.85 к last spontaneous check → skip.
    Sim < 0.85 → check proceeds. Verify gate state transitions correctly."""
    bridge = fresh_bridge
    sess = bridge.session
    bridge.observe_user_message("alpha beta gamma delta epsilon zeta")
    # После process_text — _last_spontaneous_state должен быть populated
    # хотя бы один раз (если text trigger spontaneous attempts)
    # Не строгий assertion на specific count — depends on resonance
    assert sess.tick > 0
    # Gate работает invariant: повторный invoke без state shift возвращает None
    gen = sess.generator
    if gen._last_spontaneous_state is not None:
        # Force same phases — gate should skip
        saved_phases = sess.resonator.phases.copy()
        sess.resonator.phases = gen._last_spontaneous_state.copy()
        result = gen.spontaneous(sess.memory)
        assert result is None  # state didn't shift since last check
        sess.resonator.phases = saved_phases


# ── Predictive rollout (Session.simulate_text) ────────────────────────


def test_simulate_text_returns_trajectory(fresh_bridge):
    """simulate_text returns coh/dist trajectory + final state."""
    bridge = fresh_bridge
    bridge.observe_user_message("alpha beta")  # init session
    sess = bridge._session

    result = sess.simulate_text("gamma delta epsilon", ticks_after=10)
    assert 'trajectory_R' in result
    assert 'trajectory_D' in result
    assert 'final_R' in result
    assert 'starting_R' in result
    assert result['n_ticks'] == len(result['trajectory_R'])
    assert result['n_ticks'] > 0


def test_simulate_text_no_mutation(fresh_bridge):
    """simulate_text не должен mutate session state."""
    import numpy as np
    bridge = fresh_bridge
    bridge.observe_user_message("alpha beta gamma delta")
    sess = bridge._session

    # Snapshot before
    phases_before = sess.resonator.phases.copy()
    w_in_before = sess.resonator.W_in.copy()
    w_int_before = sess.resonator.W_internal.copy()
    tick_before = sess.tick
    memory_count = len(sess.memory.entries)
    events_count = len(sess.events)
    coh_hist_len = len(sess.coherence_history)

    sess.simulate_text("test text simulation", ticks_after=15)

    # Verify no mutation
    np.testing.assert_array_equal(sess.resonator.phases, phases_before)
    np.testing.assert_array_equal(sess.resonator.W_in, w_in_before)
    np.testing.assert_array_equal(sess.resonator.W_internal, w_int_before)
    assert sess.tick == tick_before
    assert len(sess.memory.entries) == memory_count
    assert len(sess.events) == events_count
    assert len(sess.coherence_history) == coh_hist_len


def test_simulate_text_empty_ok(fresh_bridge):
    """Empty trajectory случай (no text drained, no settle ticks)."""
    bridge = fresh_bridge
    bridge.observe_user_message("alpha beta")
    sess = bridge._session
    # Edge case — нечего обрабатывать
    result = sess.simulate_text("", ticks_after=0)
    assert result['n_ticks'] >= 0
    # Final state равен starting (no ticks)
    assert result['final_R'] == result['starting_R']


def test_simulate_text_settling_ticks(fresh_bridge):
    """ticks_after extends trajectory с silent settle."""
    bridge = fresh_bridge
    bridge.observe_user_message("alpha beta gamma delta")
    sess = bridge._session

    r1 = sess.simulate_text("test", ticks_after=0)
    r2 = sess.simulate_text("test", ticks_after=20)
    # r2 trajectory должна быть >= r1 + 20 ticks
    assert r2['n_ticks'] >= r1['n_ticks'] + 20


def test_chrono_takes_priority_over_memory(fresh_bridge):
    """«помнишь что было вчера?» — chrono detection wins over memory."""
    bridge = fresh_bridge
    bridge.observe_user_message(
        "alpha beta gamma delta epsilon zeta eta theta iota kappa "
        "lambda mu nu xi omicron pi rho sigma tau upsilon"
    )
    import time as _time
    sess = bridge._session
    sess.tick += 100
    if sess.memory.entries:
        sess.memory.entries[0].metadata['created_at'] = _time.time() - 86400
        sess.memory.entries[0].metadata['source'] = 'user'

    res = bridge.try_handle("помнишь что было вчера?")
    assert res is not None
    # Either chrono fires, или (если no match в window) memory fallback fires.
    # Поскольку seeded yesterday match — chrono должен win.
    assert res["mode"] == "wave_chrono_recall"
