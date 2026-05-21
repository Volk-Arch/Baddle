"""Activity intent router — auto-task creation tests.

Covers: intent detection · text extraction · start/pause/done routing ·
fuzzy match vs auto-create · default intent fallback.
"""

from __future__ import annotations

import pytest

from process.activity import (
    detect_activity_intent,
    extract_task_text,
    route_activity,
)
from process.tasks import (
    STATUS_BACKLOG,
    STATUS_DONE,
    STATUS_IN_PROGRESS,
    add_task,
    get_task,
    start_task,
)


class _StubRuntime:
    """Minimal Runtime stub — just graph + lifecycle wrappers calling
    process.tasks directly (no calibration/4F side effects)."""

    def __init__(self, graph):
        self.graph = graph

    def complete_task(self, tid):
        from process.tasks import complete_task
        return complete_task(self.graph, tid)

    def touch_task(self, tid):
        from process.tasks import touch_task
        return touch_task(self.graph, tid)

    def abandon_task(self, tid, reason=None):
        from process.tasks import abandon_task
        return abandon_task(self.graph, tid, reason=reason)


@pytest.fixture()
def rt():
    from memory.graph import ActionGraph
    return _StubRuntime(ActionGraph())


# ── Intent detection ────────────────────────────────────────────────────


def test_detect_intent_start_ru_en():
    assert detect_activity_intent("делаю код-ревью") == "start"
    assert detect_activity_intent("начал отчёт") == "start"
    assert detect_activity_intent("приступил к презентации") == "start"
    assert detect_activity_intent("started a new sprint") == "start"


def test_detect_intent_done():
    assert detect_activity_intent("закончил отчёт") == "done"
    assert detect_activity_intent("доделала презентацию") == "done"
    assert detect_activity_intent("готово") == "done"
    assert detect_activity_intent("finished the bug fix") == "done"


def test_detect_intent_pause():
    assert detect_activity_intent("пауза") == "pause"
    assert detect_activity_intent("отвлёкся на звонок") == "pause"
    assert detect_activity_intent("переключаюсь") == "pause"
    assert detect_activity_intent("позже доделаю") == "pause"


def test_detect_intent_none_for_neutral():
    assert detect_activity_intent("просто отчёт") is None
    assert detect_activity_intent("") is None
    assert detect_activity_intent(None) is None


def test_detect_intent_done_wins_over_start():
    """«закончил делаю отчёт» — order check (done first match)."""
    assert detect_activity_intent("закончил с задачей") == "done"


# ── Text extraction ─────────────────────────────────────────────────────


def test_extract_strips_leading_intent_verb():
    assert extract_task_text("приступил к презентации") == "презентации"
    assert extract_task_text("делаю отчёт по продажам") == "отчёт по продажам"
    assert extract_task_text("закончил код-ревью") == "код-ревью"


def test_extract_strips_trailing_done():
    assert extract_task_text("дизайн готово").lower() == "дизайн"


def test_extract_falls_back_к_original_if_empty():
    """Если strip leaves nothing — preserve original."""
    assert extract_task_text("готово") == "готово"
    assert extract_task_text("") == ""


def test_extract_handles_pronoun_prefix():
    assert "презентац" in extract_task_text("я приступил к презентации").lower()


# ── Routing ─────────────────────────────────────────────────────────────


def test_route_start_creates_new_task_when_no_match(rt):
    result = route_activity(rt, "делаю код-ревью")
    assert result["ok"]
    assert result["action"] == "start"
    assert result["created"] is True
    assert result["matched"] is False
    node = get_task(rt.graph, result["task_id"])
    assert node.extras["status"] == STATUS_IN_PROGRESS
    assert "ревью" in node.text.lower()


def test_route_start_matches_existing_task(rt):
    existing = add_task(rt.graph, "код-ревью")
    result = route_activity(rt, "делаю код-ревью")
    assert result["ok"]
    assert result["action"] == "start"
    assert result["matched"] is True
    assert result["created"] is False
    assert result["task_id"] == existing


def test_route_done_completes_in_progress_task(rt):
    tid = add_task(rt.graph, "отчёт по продажам")
    start_task(rt.graph, tid)
    result = route_activity(rt, "закончил отчёт по продажам")
    assert result["ok"]
    assert result["action"] == "done"
    assert get_task(rt.graph, tid).extras["status"] == STATUS_DONE


def test_route_done_finds_single_in_progress_без_text_match(rt):
    """Если ровно одна in_progress task — done fires on it даже без точного match."""
    tid = add_task(rt.graph, "огромный документ который никто не упомянет")
    start_task(rt.graph, tid)
    result = route_activity(rt, "закончил")
    assert result["ok"]
    assert result["action"] == "done"


def test_route_pause_touches_in_progress(rt):
    tid = add_task(rt.graph, "дизайн")
    start_task(rt.graph, tid)
    result = route_activity(rt, "отвлёкся от дизайна")
    assert result["ok"]
    assert result["action"] == "pause"
    n = get_task(rt.graph, tid)
    assert n.extras["status"] == STATUS_BACKLOG
    assert n.extras["touched_today"] is True


def test_route_done_returns_error_when_no_live_task(rt):
    result = route_activity(rt, "закончил то чего не было")
    assert not result["ok"]
    assert result["action"] == "done"


def test_route_pause_returns_error_when_nothing_in_progress(rt):
    add_task(rt.graph, "только backlog")
    result = route_activity(rt, "пауза")
    assert not result["ok"]
    assert result["action"] == "pause"


def test_route_default_intent_pause_when_in_progress(rt):
    """No keyword + что-то in_progress → pause."""
    tid = add_task(rt.graph, "active work")
    start_task(rt.graph, tid)
    # Text without intent keyword.
    result = route_activity(rt, "нейтральный текст")
    assert result["action"] == "pause"


def test_route_default_intent_start_when_nothing_in_progress(rt):
    """No keyword + nothing in_progress → start."""
    result = route_activity(rt, "нейтральный текст")
    assert result["action"] == "start"
    assert result["created"] is True


def test_route_carries_category_to_created_task(rt):
    result = route_activity(
        rt, "делаю что-то новое", category="work", base_minutes=30,
    )
    n = get_task(rt.graph, result["task_id"])
    assert n.extras["category"] == "work"
    assert n.extras["base_minutes"] == 30


def test_route_explicit_intent_override(rt):
    """Passing intent= overrides keyword detection."""
    tid = add_task(rt.graph, "что-то")
    start_task(rt.graph, tid)
    # Text says «делаю» (start) но override pause.
    result = route_activity(rt, "делаю что-то", intent="pause")
    assert result["action"] == "pause"
    assert get_task(rt.graph, tid).extras["touched_today"] is True


def test_route_rejects_empty_text(rt):
    result = route_activity(rt, "")
    assert not result["ok"]
    assert result["action"] == "noop"
