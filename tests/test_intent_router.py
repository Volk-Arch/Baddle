"""Tests for intent_router helpers — что осталось после W19 cleanup.

History (todo-22): двухуровневый `route()` chain dropped — заменён
tool_picker. Сохранились только helper функции, нужные для tool_picker
dispatch:
  • make_draft_card — построить intent_confirm card
  • extract_activity_name — short activity name из «начал X»

`_classify_subtype_fact` тоже жив (используется storage/activity_log.py
для recurring goal matching), но не тестируется здесь — covered индиректно
через test_activity_bridge.py.
"""
import pytest


@pytest.fixture
def mock_llm(monkeypatch):
    """Mock `_graph_generate` с программируемым responder'ом."""
    def _setup(responses: list):
        from src.process import intent_router
        iter_resp = iter(responses)

        def fake_generate(messages, **kwargs):
            try:
                return (next(iter_resp), {})
            except StopIteration:
                return ("", {})

        monkeypatch.setattr(intent_router, "_graph_generate", fake_generate)
        return fake_generate
    return _setup


def test_make_draft_card_recurring():
    from src.process.intent_router import make_draft_card
    card = make_draft_card("task", "new_recurring", "пить воду каждый день", lang="ru")
    assert card["type"] == "intent_confirm"
    assert card["kind"] == "new_recurring"
    assert card["draft"]["schedule"]["times_per_day"] == 1
    assert card["draft"]["mode"] == "rhythm"


def test_make_draft_card_constraint():
    from src.process.intent_router import make_draft_card
    card = make_draft_card("task", "new_constraint", "не ем сахар", lang="ru")
    assert card["draft"]["polarity"] == "avoid"


def test_make_draft_card_goal():
    from src.process.intent_router import make_draft_card
    card = make_draft_card("task", "new_goal", "выучить испанский", lang="ru")
    assert card["draft"]["mode"] == "horizon"


def test_extract_activity_name_cleans_llm_response(mock_llm):
    """LLM может вернуть с лишними кавычками/пробелами/точками."""
    mock_llm(['"Тренировка".'])
    from src.process.intent_router import extract_activity_name
    name = extract_activity_name("начал тренировку", lang="ru")
    assert name == "Тренировка"


def test_extract_activity_name_multiline(mock_llm):
    """Берём только первую строку."""
    mock_llm(["Код\nобъяснение не нужно"])
    from src.process.intent_router import extract_activity_name
    name = extract_activity_name("начинаю писать код", lang="ru")
    assert name == "Код"


def test_extract_activity_name_empty_input():
    from src.process.intent_router import extract_activity_name
    assert extract_activity_name("") is None
    assert extract_activity_name("   ") is None


def test_extract_activity_name_too_long_filtered(mock_llm):
    """Если LLM вернул слишком длинную строку — None (мусор)."""
    mock_llm(["a" * 100])
    from src.process.intent_router import extract_activity_name
    assert extract_activity_name("something", lang="ru") is None
