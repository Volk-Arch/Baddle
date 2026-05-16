"""WaveProxy — intent-gated memory recall в chat (V1 parity)."""

import numpy as np
import pytest

from process.wave_proxy import (
    is_memory_query,
    is_time_anchored_query,
    parse_chronological_offset,
    try_chronological,
    try_handle,
    try_recall,
    try_time_anchored,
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


# ── Time-anchored intent detection ──────────────────────────────────────


@pytest.mark.parametrize("msg", [
    "что я обычно делаю в это время",
    "обычно по утрам читаю",
    "в это время дня я обычно занят",
    "каждое утро я гуляю",
    "по вечерам тихо",
    "usually at this time I read",
    "every morning",
])
def test_is_time_anchored_query_positive(msg):
    assert is_time_anchored_query(msg) is True


@pytest.mark.parametrize("msg", [
    "помнишь когда",                     # semantic recall, not time-anchored
    "вчера было хорошо",                 # chronological
    "просто хочу спросить",
    "",
])
def test_is_time_anchored_query_negative(msg):
    assert is_time_anchored_query(msg) is False


# ── Chronological offset parsing ────────────────────────────────────────


def test_parse_chronological_offset_yesterday():
    offset, label = parse_chronological_offset("что я делал вчера")
    assert offset == -86400.0
    assert label == "вчера"


def test_parse_chronological_offset_day_before_yesterday():
    offset, label = parse_chronological_offset("позавчера было событие")
    assert offset == -2 * 86400.0
    assert label == "позавчера"


def test_parse_chronological_offset_last_week():
    offset, label = parse_chronological_offset("на прошлой неделе")
    assert offset == -7 * 86400.0
    assert label == "на прошлой неделе"


def test_parse_chronological_offset_n_days_ago():
    offset, label = parse_chronological_offset("это было 3 дня назад")
    assert offset == -3 * 86400.0
    assert "3 дней назад" == label


def test_parse_chronological_offset_n_hours_ago():
    offset, label = parse_chronological_offset("2 часа назад")
    assert offset == -2 * 3600.0
    assert "2 часов назад" == label


def test_parse_chronological_offset_english():
    offset, label = parse_chronological_offset("yesterday I was thinking")
    assert offset == -86400.0
    assert label == "yesterday"


def test_parse_chronological_offset_none_when_no_match():
    assert parse_chronological_offset("просто текст") == (None, None)
    assert parse_chronological_offset("") == (None, None)


# ── Time-query handlers (integration, with stub Runtime.resonant_at_time) ─


class _TimeStubRuntime(_StubRuntime):
    """Adds resonant_at_time stub returning canned results.

    Calls are recorded в `self.resonant_calls` для assertions.
    """

    def __init__(self, canned: list[dict] | None = None):
        super().__init__()
        self.resonant_calls: list[dict] = []
        self._canned = canned or []

    def resonant_at_time(
        self,
        week_offset_seconds: float | None = None,
        top_k: int = 10,
        min_similarity: float = 0.6,
    ) -> list[dict]:
        self.resonant_calls.append({
            "week_offset_seconds": week_offset_seconds,
            "top_k": top_k,
            "min_similarity": min_similarity,
        })
        return list(self._canned)


def test_try_time_anchored_passes_none_offset():
    rt = _TimeStubRuntime(canned=[{
        "text": "утренняя медитация",
        "similarity": 0.78,
        "ts": "2026-05-08T07:30:00",
        "kind": "timewave_node",
    }])
    card = rt  # placeholder so mypy doesn't complain
    card = try_time_anchored(rt, "что я обычно делаю по утрам")
    assert card is not None
    assert "Похожие моменты суток" in card
    assert "утренняя медитация" in card
    # Time-anchored uses current moment — offset is None.
    assert rt.resonant_calls[0]["week_offset_seconds"] is None


def test_try_time_anchored_returns_none_for_unrelated():
    rt = _TimeStubRuntime(canned=[])
    assert try_time_anchored(rt, "просто сообщение") is None
    # No resonant_at_time call — intent gate first.
    assert rt.resonant_calls == []


def test_try_chronological_passes_offset_to_resonant():
    rt = _TimeStubRuntime(canned=[{
        "text": "вчерашнее раздумье",
        "similarity": 0.7,
        "ts": "2026-05-14T20:00:00",
        "kind": "timewave_node",
    }])
    card = try_chronological(rt, "что я думал вчера вечером")
    assert card is not None
    assert "вчера" in card
    assert "вчерашнее раздумье" in card
    # Offset был передан (some non-None value).
    assert rt.resonant_calls[0]["week_offset_seconds"] is not None


def test_try_chronological_returns_none_when_no_match():
    rt = _TimeStubRuntime(canned=[])
    assert try_chronological(rt, "обычное сообщение") is None
    # Pattern gate first — нет call к resonant_at_time.
    assert rt.resonant_calls == []


def test_try_handle_prioritizes_chronological_over_anchored():
    # Message with BOTH «вчера» AND «по утрам» — chronological wins (handler
    # priority — more specific past-moment intent over recurring pattern).
    rt = _TimeStubRuntime(canned=[{
        "text": "вчерашний day",
        "similarity": 0.6,
        "ts": "2026-05-14T08:00:00",
    }])
    card = try_handle(rt, "что я делал вчера по утрам")
    # Header указывает на chronological интерпретацию
    assert card is not None
    assert "вчера" in card


def test_try_handle_falls_through_к_memory_recall():
    # Non-time query — falls к Role 1 semantic recall (or None if sparse).
    rt = _TimeStubRuntime(canned=[])
    body_now = np.array([1.0, 2.0, 0.5])
    tw_now = np.array([0.1, 0.2, 0.3])
    combined_now = np.concatenate([body_now, tw_now])
    for i in range(RECALL_MIN_MEMORY):
        rt.substrate.phase_memory.add(
            combined_now, ts=0.0,
            context={"text": f"мысль {i}", "source": "test", "kind": "word"},
        )
    card = try_handle(rt, "помнишь?")
    assert card is not None
    assert "Из памяти" in card
    # Time-handlers didn't fire — Role 1 path used.
    assert rt.resonant_calls == []
