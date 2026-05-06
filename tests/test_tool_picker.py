"""Tool picker tests.

Two layers:

1. **Parser unit tests** (fast, no LLM): `parse_tool_choice` — JSON
   extraction, fallback regex, validation против registry.

2. **Real-LLM accuracy tests** (integration, requires running LLM): runs
   `pick_tool` against actual LLM (Qwen3-8B per settings.json) на 30+
   canonical messages. Skipped если LLM offline.

   Запуск явно: `pytest tests/test_tool_picker.py -m llm`.
   В обычном `pytest` integration tests пропускаются (помечены маркером).
"""
from __future__ import annotations
import pytest

from src.process.tool_picker import pick_tool, get_tool, TOOLS
from src.process.tool_picker.picker import parse_tool_choice


# ── Layer 1: parser unit tests (no LLM) ─────────────────────────────────


def test_parser_clean_json():
    c = parse_tool_choice('{"tool": "deep_research"}', raw_message="test")
    assert c.tool == "deep_research"
    assert c.confidence > 0


def test_parser_json_with_whitespace():
    c = parse_tool_choice('  \n  {"tool": "show_status"}  \n', raw_message="test")
    assert c.tool == "show_status"


def test_parser_json_with_extra_fields():
    """LLM может добавить лишние поля — берём только tool."""
    c = parse_tool_choice('{"tool": "tournament", "reason": "сравнение"}', raw_message="x")
    assert c.tool == "tournament"


def test_parser_fallback_quoted_word():
    """Не валидный JSON, но quoted snake_case — extract."""
    c = parse_tool_choice('Tool: "activity_start" because user started something',
                          raw_message="x")
    assert c.tool == "activity_start"


def test_parser_fallback_bare_word():
    """Plain text reply — last-resort extract bare snake_case."""
    c = parse_tool_choice('deep_research', raw_message="x")
    assert c.tool == "deep_research"


def test_parser_invalid_tool_falls_back_to_clarify():
    c = parse_tool_choice('{"tool": "nonexistent_x"}', raw_message="x")
    assert c.tool == "clarify"
    assert c.confidence == 0.0


def test_parser_garbage_falls_back_to_clarify():
    c = parse_tool_choice('абракадабра без слов', raw_message="x")
    assert c.tool == "clarify"


def test_parser_empty_falls_back_to_clarify():
    c = parse_tool_choice('', raw_message="x")
    assert c.tool == "clarify"


def test_parser_preserves_raw_message():
    c = parse_tool_choice('{"tool": "chat"}', raw_message="hello world")
    assert c.raw_message == "hello world"


# ── Layer 1.5: registry sanity (no LLM) ────────────────────────────────


def test_registry_unique_names():
    names = [t.name for t in TOOLS]
    assert len(names) == len(set(names)), \
        f"Duplicate tool names: {[n for n in names if names.count(n) > 1]}"


def test_get_tool_strict():
    with pytest.raises(KeyError):
        get_tool("nonexistent_tool")


def test_registry_handler_keys_match_dispatch():
    from src.process.tool_picker.dispatch import _HANDLERS
    for tool in TOOLS:
        assert tool.handler in _HANDLERS, \
            f"Tool '{tool.name}' references handler '{tool.handler}' not in dispatch._HANDLERS"


# ── Layer 2: real-LLM accuracy tests (integration, slow) ──────────────


def _llm_available() -> bool:
    """Probe LLM availability через _graph_generate тест-prompt'ом.
    Skip integration tests если LLM offline."""
    try:
        from src.memory.graph_logic import _graph_generate
        reply, _ = _graph_generate(
            [{"role": "user", "content": "ping"}],
            max_tokens=5, temp=0.0,
        )
        return bool(reply is not None)
    except Exception:
        return False


# 30+ canonical cases для real-LLM accuracy. Mix всех categories.
EXPECTED_LLM: list[tuple[str, str]] = [
    # Chat commands
    ("как я?",                                  "show_status"),
    ("план на сегодня",                         "show_plan"),
    ("что я ел вчера",                          "show_food_history"),
    ("check-in",                                "open_checkin"),
    ("команды",                                 "show_help"),
    ("стоп",                                    "activity_stop"),

    # Activity events (NL)
    ("начал тренировку",                        "activity_start"),
    ("работаю над презентацией",                "activity_start"),
    ("сделал зарядку",                          "activity_instance"),

    # Drafts
    ("хочу выучить испанский",                  "goal_draft"),
    ("делать зарядку каждое утро",              "recurring_draft"),
    ("медитация 5 раз в неделю",                "recurring_draft"),
    ("не есть сладкого",                        "constraint_draft"),
    ("avoid sugar",                             "constraint_draft"),
    ("съел печенье когда обещал не",            "constraint_violation"),

    # Thinking modes
    ("Влияние дофамина на серотонин",           "deep_research"),
    ("Как работает квантовая запутанность",     "deep_research"),
    ("React vs Vue для нового проекта",         "tournament"),
    ("Аргументы за и против удалёнки",          "dispute"),
    ("Разбей задачу на подзадачи",              "pipeline"),
    ("Расставь приоритеты по этим задачам",     "cascade"),
    ("Куда движется AI в 2026",                 "vector"),
    ("Какова вероятность что встреча отменится","bayes"),
    ("Взвесить плюсы и минусы переезда",        "scales"),
    ("Идеи для подарка маме",                   "fan"),

    # Small talk + clarify
    ("привет",                                  "small_talk"),
    ("спасибо",                                 "small_talk"),
    (":)",                                      "small_talk"),

    # Default chat
    ("расскажи анекдот",                        "chat"),
]


@pytest.mark.llm
@pytest.mark.skipif(not _llm_available(), reason="LLM offline")
def test_picker_real_llm_accuracy():
    """Real-LLM accuracy на canonical cases. Target ≥ 80%."""
    correct = 0
    failures = []
    for msg, expected in EXPECTED_LLM:
        choice = pick_tool(msg)
        if choice.tool == expected:
            correct += 1
        else:
            failures.append((msg, expected, choice.tool, choice.matched))
    accuracy = correct / len(EXPECTED_LLM)
    if failures:
        print(f"\n[real-LLM] failures ({len(failures)}/{len(EXPECTED_LLM)}):")
        for msg, exp, got, matched in failures:
            print(f"  '{msg}' → expected '{exp}', got '{got}' (matched: {matched})")
    assert accuracy >= 0.8, (
        f"Real-LLM accuracy {accuracy:.0%} < 80% target "
        f"({correct}/{len(EXPECTED_LLM)} correct)"
    )


@pytest.mark.llm
@pytest.mark.skipif(not _llm_available(), reason="LLM offline")
def test_picker_returns_valid_tool_real_llm():
    """Real-LLM всегда возвращает valid tool (или clarify fallback)."""
    valid_names = {t.name for t in TOOLS}
    samples = [
        "asdfqwer 123 zxcv",
        "x",
        "—",
    ]
    for msg in samples:
        choice = pick_tool(msg)
        assert choice.tool in valid_names, \
            f"Tool '{choice.tool}' not in registry для '{msg[:30]}'"


@pytest.mark.llm
@pytest.mark.skipif(not _llm_available(), reason="LLM offline")
def test_picker_empty_message_no_llm_call():
    """Empty message — short-circuit к clarify, не вызывая LLM."""
    choice = pick_tool("")
    assert choice.tool == "clarify"
    assert choice.matched == "empty"
