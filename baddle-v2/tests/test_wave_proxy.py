"""WaveProxy — intent-gated memory recall в chat (V1 parity)."""

import numpy as np
import pytest

from process.wave_proxy import (
    is_memory_query,
    try_handle,
    try_recall,
    _format_card,
    _format_age,
    RECALL_MIN_MEMORY,
)


# ── Pure intent detection ─────────────────────────────────────────────


@pytest.mark.parametrize("msg", [
    "помнишь когда мы говорили?",
    "Помнишь",
    "вспомни тот день",
    "не помнишь ли ты",
    "было ли такое раньше",
    "Remember when we discussed?",
    "Do you remember our chat",
])
def test_is_memory_query_positive(msg):
    assert is_memory_query(msg) is True


@pytest.mark.parametrize("msg", [
    "привет, как дела?",
    "сегодня хорошая погода",
    "помоги решить задачу",  # «помоги», не «помнишь»
    "",
    "   ",
])
def test_is_memory_query_negative(msg):
    assert is_memory_query(msg) is False


def test_format_age_buckets():
    assert "с назад" in _format_age(30)
    assert "мин назад" in _format_age(120)
    assert "ч назад" in _format_age(7200)
    assert "дн назад" in _format_age(200000)


def test_format_card_structure():
    matches = [
        {"similarity": 0.92, "age_seconds": 120.0,
         "text": "тестовая мысль", "source": "stream", "kind": "word"},
        {"similarity": 0.85, "age_seconds": 3700.0,
         "text": "Длинная фраза из памяти", "source": "book", "kind": "sentence"},
    ]
    card = _format_card(matches)
    assert "Из памяти" in card
    assert "тестовая мысль" in card
    assert "92%" in card
    assert "85%" in card
    assert "[stream]" in card
    assert "[book]" in card


# ── Recall integration (in-process с handcrafted memory, no Runtime) ───


class _StubRuntime:
    """Minimal duck-type для try_recall — only нужны substrate.phase_memory,
    loop.state.body, loop.ts, substrate.timewaves.phases()."""

    def __init__(self):
        from core.phase_memory import PhaseMemory

        class _Body:
            pass

        class _State:
            body = np.array([1.0, 2.0, 0.5])

        class _Loop:
            state = _State()
            ts = 100.0

        class _TimeWaves:
            def phases(self):
                return np.array([0.1, 0.2, 0.3])

        class _Substrate:
            phase_memory = PhaseMemory(max_size=100)
            timewaves = _TimeWaves()

        self.substrate = _Substrate()
        self.loop = _Loop()


def test_try_recall_returns_none_when_memory_sparse():
    rt = _StubRuntime()
    # Empty memory — sparse
    assert try_recall(rt) is None


def test_try_recall_surfaces_substantive_match():
    rt = _StubRuntime()
    # Seed с RECALL_MIN_MEMORY entries (each with text in context)
    body_now = np.array([1.0, 2.0, 0.5])
    tw_now = np.array([0.1, 0.2, 0.3])
    combined_now = np.concatenate([body_now, tw_now])
    for i in range(RECALL_MIN_MEMORY):
        rt.substrate.phase_memory.add(
            combined_now, ts=0.0,   # old → past min_age
            context={"text": f"мысль {i}", "source": "test", "kind": "word"},
        )
    matches = try_recall(rt)
    assert matches is not None
    assert len(matches) > 0
    # All have text
    assert all(len(m["text"]) >= 3 for m in matches)


def test_try_recall_filters_too_recent():
    rt = _StubRuntime()
    body_now = np.array([1.0, 2.0, 0.5])
    tw_now = np.array([0.1, 0.2, 0.3])
    combined_now = np.concatenate([body_now, tw_now])
    # All snapshots в last 1s (newer than RECALL_MIN_AGE_SECONDS=5)
    for i in range(RECALL_MIN_MEMORY):
        rt.substrate.phase_memory.add(
            combined_now, ts=99.5,
            context={"text": f"свежее {i}", "source": "test", "kind": "word"},
        )
    matches = try_recall(rt)
    assert matches is None  # nothing old enough


def test_try_handle_passthrough_for_non_memory_query():
    rt = _StubRuntime()
    # Non-memory message → return None regardless of substrate
    assert try_handle(rt, "привет как дела") is None
    assert try_handle(rt, "") is None


def test_try_handle_returns_card_when_memory_match():
    rt = _StubRuntime()
    body_now = np.array([1.0, 2.0, 0.5])
    tw_now = np.array([0.1, 0.2, 0.3])
    combined_now = np.concatenate([body_now, tw_now])
    for i in range(RECALL_MIN_MEMORY):
        rt.substrate.phase_memory.add(
            combined_now, ts=0.0,
            context={"text": f"воспоминание {i}", "source": "test", "kind": "word"},
        )
    card = try_handle(rt, "помнишь о чём говорили?")
    assert card is not None
    assert "Из памяти" in card
    assert "воспоминание" in card
