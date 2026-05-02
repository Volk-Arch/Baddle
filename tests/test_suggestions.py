"""Тесты observation→suggestion pipeline.

Мокаем LLM через `_graph_generate` в suggestions module.
"""
import pytest


@pytest.fixture
def mock_llm_suggestions(monkeypatch):
    """Mock `_graph_generate` в graph_logic — suggestions импортирует его локально."""
    from src.memory import graph_logic
    responses: list = []

    def fake(messages, **kwargs):
        if not responses:
            return ("", {})
        return (responses.pop(0), {})

    monkeypatch.setattr(graph_logic, "_graph_generate", fake)
    return responses


def test_parse_draft_recurring():
    from src.process.suggestions import _parse_draft_response

    raw = """KIND: recurring
TEXT: завтрак каждое утро
FREQ: 1/day"""
    d = _parse_draft_response(raw)
    assert d["kind"] == "new_recurring"
    assert d["text"] == "завтрак каждое утро"
    assert d["schedule"] == {"times_per_day": 1}


def test_parse_draft_constraint():
    from src.process.suggestions import _parse_draft_response

    raw = """KIND: constraint
TEXT: не работать после 23:00
POLARITY: avoid"""
    d = _parse_draft_response(raw)
    assert d["kind"] == "new_constraint"
    assert d["polarity"] == "avoid"


def test_parse_draft_weekly():
    from src.process.suggestions import _parse_draft_response

    raw = """KIND: recurring
TEXT: спорт
FREQ: 3/week"""
    d = _parse_draft_response(raw)
    assert d["kind"] == "new_recurring"
    assert d["schedule"] == {"times_per_week": 3}


def test_parse_draft_malformed():
    from src.process.suggestions import _parse_draft_response

    # Без обязательных полей
    assert _parse_draft_response("") is None
    assert _parse_draft_response("random text") is None
    assert _parse_draft_response("KIND: recurring") is None  # нет text


def test_suggest_from_pattern_builds_draft(mock_llm_suggestions):
    mock_llm_suggestions.append(
        "KIND: recurring\nTEXT: завтрак в 8:00\nFREQ: 1/day"
    )
    from src.process.suggestions import suggest_from_pattern

    pattern = {
        "kind": "skip_breakfast",
        "weekday": 3,
        "hint_ru": "3 четверга подряд пропустил завтрак",
    }
    result = suggest_from_pattern(pattern, lang="ru")
    assert result is not None
    assert result["draft"]["kind"] == "new_recurring"
    assert result["trigger"]["type"] == "pattern"
    assert result["trigger"]["kind"] == "skip_breakfast"


def test_suggest_from_pattern_no_hint_returns_none(mock_llm_suggestions):
    from src.process.suggestions import suggest_from_pattern
    # pattern без hint_ru — не вызываем LLM, сразу None
    assert suggest_from_pattern({"kind": "x"}, lang="ru") is None


def test_suggest_from_checkins_stress_streak(mock_llm_suggestions,
                                               temp_data_dir):
    """Высокий stress 7 дней → LLM предлагает восстановительную привычку."""
    from src.storage.checkins import add_checkin
    # 5 checkins с высоким stress
    for _ in range(5):
        add_checkin(stress=80, focus=40)

    mock_llm_suggestions.append(
        "KIND: recurring\nTEXT: медитация 10 минут\nFREQ: 1/day"
    )
    from src.process.suggestions import suggest_from_checkins
    result = suggest_from_checkins(days=7, lang="ru")
    assert result is not None
    assert "стресс" in result["trigger"]["reasons"][0]


def test_suggest_from_checkins_no_data(temp_data_dir):
    """Нет checkins → None, без LLM call."""
    from src.process.suggestions import suggest_from_checkins
    assert suggest_from_checkins(days=7) is None


def test_collect_suggestions_dedup(mock_llm_suggestions, temp_data_dir):
    """Если два источника выдали одинаковый text — dedup."""
    from src.storage.checkins import add_checkin
    for _ in range(5):
        add_checkin(stress=80)

    # Pattern + checkin → оба хотят одну и ту же идею
    mock_llm_suggestions.extend([
        "KIND: recurring\nTEXT: отдых\nFREQ: 1/day",
        "KIND: recurring\nTEXT: отдых\nFREQ: 1/day",
    ])
    from src.process.suggestions import collect_suggestions
    items = collect_suggestions(lang="ru", include_stress=False)
    # Dedup → не более 1 с текстом "отдых"
    texts = [(it["draft"] or {}).get("text") for it in items]
    assert texts.count("отдых") <= 1


def test_make_suggestion_card_recurring():
    from src.process.suggestions import make_suggestion_card
    item = {
        "draft": {"kind": "new_recurring", "text": "test",
                   "schedule": {"times_per_day": 1}, "mode": "rhythm"},
        "trigger": {"type": "pattern",
                     "description": "3 дня подряд stress"},
    }
    card = make_suggestion_card(item, lang="ru")
    assert card["type"] == "intent_confirm"
    assert card["kind"] == "new_recurring"
    assert "3 дня" in card["description_ru"]
    assert card["source"] == "observation"


# ── 5th trigger: regular_activity ──────────────────────────────────────


def test_activity_signature_groups_by_first_two_words():
    from src.process.suggestions import _activity_signature
    # «Гулял в парке вечером» → signature = «гулял парке» (3+ char words)
    assert _activity_signature("Гулял в парке вечером") == "гулял парке"
    # Same first two words → same signature
    assert (_activity_signature("Гулял в парке") ==
            _activity_signature("гулял парке днём"))


def test_suggest_from_regular_activity_ignores_short_history(temp_data_dir):
    from src.process.suggestions import suggest_from_regular_activity
    # No activity → no suggestion
    assert suggest_from_regular_activity() is None


def test_suggest_from_regular_activity_below_threshold(temp_data_dir,
                                                         mock_llm_suggestions):
    from src.storage import activity_log
    # Только 2 distinct dates — ниже min_distinct_days=4 default
    activity_log._store.append({
        "action": "start", "id": "a1", "name": "Гулял в парке",
        "category": "health", "ts": 1700000000.0,
        "started_at": 1700000000.0,
    })
    activity_log._store.append({
        "action": "start", "id": "a2", "name": "Гулял в парке",
        "category": "health", "ts": 1700100000.0,
        "started_at": 1700100000.0,
    })
    from src.process.suggestions import suggest_from_regular_activity
    # Default min_distinct=4 → no suggest (data только 2 days, плюс старые
    # timestamps = вне 14d window → всё равно None)
    assert suggest_from_regular_activity() is None


def test_suggest_from_regular_activity_emits_recurring_suggestion(
        temp_data_dir, mock_llm_suggestions):
    """Активность 5 дней подряд за last 14d → suggestion с kind=new_recurring."""
    from src.storage import activity_log
    import time as _t
    now = _t.time()
    # 5 distinct dates за last 7 days → above threshold
    for i in range(5):
        ts = now - i * 86400
        activity_log._store.append({
            "action": "start", "id": f"a{i}",
            "name": f"Прогулка вечером day{i}",
            "category": "health", "ts": ts, "started_at": ts,
        })
    mock_llm_suggestions.append(
        "KIND: recurring\nTEXT: гулять каждый вечер\nFREQ: 1/day"
    )
    from src.process.suggestions import suggest_from_regular_activity
    s = suggest_from_regular_activity(min_distinct_days=4)
    assert s is not None
    assert s["draft"]["kind"] == "new_recurring"
    assert s["trigger"]["type"] == "regular_activity"
    assert s["trigger"]["distinct_days"] >= 4
    assert s["trigger"]["category"] == "health"


def test_suggest_from_regular_activity_skips_existing_recurring(
        temp_data_dir, mock_llm_suggestions, monkeypatch):
    """Если уже есть recurring goal с similar text — не предлагаем повторно."""
    from src.storage import activity_log, goals_store
    import time as _t
    now = _t.time()
    for i in range(5):
        ts = now - i * 86400
        activity_log._store.append({
            "action": "start", "id": f"a{i}",
            "name": "Прогулка вечером",
            "category": "health", "ts": ts, "started_at": ts,
        })
    # Создаём уже existing recurring «прогулка»
    goals_store.add_goal("прогулка вечером", kind="recurring",
                            schedule={"times_per_day": 1})
    from src.process.suggestions import suggest_from_regular_activity
    assert suggest_from_regular_activity(min_distinct_days=4) is None


def test_make_suggestion_card_regular_activity_trigger():
    from src.process.suggestions import make_suggestion_card
    item = {
        "draft": {"kind": "new_recurring", "text": "гулять каждый вечер",
                   "schedule": {"times_per_day": 1}, "mode": "rhythm"},
        "trigger": {"type": "regular_activity", "category": "health",
                     "distinct_days": 5, "window_days": 14},
    }
    card = make_suggestion_card(item, lang="ru")
    assert card["type"] == "intent_confirm"
    assert "регулярно" in card["description_ru"]


def test_collect_suggestions_includes_regular_activity_source(
        temp_data_dir, mock_llm_suggestions):
    from src.storage import activity_log
    import time as _t
    now = _t.time()
    for i in range(5):
        ts = now - i * 86400
        activity_log._store.append({
            "action": "start", "id": f"a{i}", "name": "Гулял в парке",
            "category": "health", "ts": ts, "started_at": ts,
        })
    mock_llm_suggestions.append(
        "KIND: recurring\nTEXT: прогулка ежедневно\nFREQ: 1/day"
    )
    from src.process.suggestions import collect_suggestions
    items = collect_suggestions(
        lang="ru",
        include_dmn=False, include_patterns=False,
        include_checkins=False, include_stress=False,
        include_weekly=False,
    )
    assert any(it["trigger"]["type"] == "regular_activity" for it in items)


def test_collect_suggestions_skip_regular_activity_flag(
        temp_data_dir, mock_llm_suggestions):
    from src.storage import activity_log
    import time as _t
    now = _t.time()
    for i in range(5):
        ts = now - i * 86400
        activity_log._store.append({
            "action": "start", "id": f"a{i}", "name": "Гулял в парке",
            "category": "health", "ts": ts, "started_at": ts,
        })
    from src.process.suggestions import collect_suggestions
    items = collect_suggestions(
        lang="ru", include_regular_activity=False,
        include_dmn=False, include_patterns=False,
        include_checkins=False, include_stress=False,
        include_weekly=False,
    )
    assert items == []
