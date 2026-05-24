"""_strip_think — stray <think>…</think> blocks must never reach the chat reply
(Qwen3/R1 sometimes emit them despite the /no_think directive)."""

from process.llm_gateway import _strip_think


def test_strips_inline_think_keeps_answer():
    assert _strip_think("<think>reasoning</think>actual answer") == "actual answer"


def test_strips_multiline_think():
    assert _strip_think("<think>\nstep 1\nstep 2\n</think>\nответ") == "ответ"


def test_plain_text_passthrough():
    assert _strip_think("чистый ответ без тегов") == "чистый ответ без тегов"


def test_only_think_becomes_empty():
    # → empty so the caller falls back to reasoning_content
    assert _strip_think("<think>only reasoning, no answer</think>") == ""


def test_multiple_blocks_all_removed():
    assert _strip_think("a<think>x</think>b<think>y</think>c") == "abc"


def test_none_safe():
    assert _strip_think(None) == ""
