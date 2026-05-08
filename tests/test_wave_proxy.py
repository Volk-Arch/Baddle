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
