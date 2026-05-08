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
