"""V1 wave-overlay A1/A3 port — state_prefix tests.

Covers:
  - target_response_length (A3 capacity budget)
  - truncate_at_sentence_boundary (graceful cut helper)
  - build_state_prefix lang switching (en ⇄ ru)
  - build_state_prefix runtime-aware extras (recent recall, consolidation)
"""

from __future__ import annotations

import time

import numpy as np

from core.projections import (
    target_response_length,
    truncate_at_sentence_boundary,
)
from core.soul import Substrate
from core.state_vector import StateVector
from process.llm_gateway import build_state_prefix


# ── target_response_length ────────────────────────────────────────────────


def test_target_response_length_intense_terse():
    """Intense activation zone → 80 char budget (capacity protection)."""
    state = StateVector(
        chem=np.array([0.9, 0.9, 0.9, 0.9, 0.9]),  # sum 4.5 → intense
    )
    assert target_response_length(state) == 80


def test_target_response_length_flow_fuller():
    """Flow named_state → 400 char fuller depth."""
    # the 8-region `flow` anchor (DA, 5HT, NE, ACh, GABA)
    state = StateVector(
        chem=np.array([0.70, 0.60, 0.60, 0.70, 0.50]),
    )
    from core.projections import named_state as _ns
    assert _ns(state) == "flow"
    assert target_response_length(state) == 400


def test_target_response_length_stable_default():
    """Stable state → 200 mid-ground budget."""
    # the 8-region `stable` anchor → named_state «stable» → 200
    state = StateVector(chem=np.array([0.50, 0.85, 0.40, 0.50, 0.85]))
    assert target_response_length(state) == 200


# ── truncate_at_sentence_boundary ─────────────────────────────────────────


def test_truncate_under_limit_unchanged():
    assert truncate_at_sentence_boundary("short text.", 100) == "short text."


def test_truncate_at_period_boundary():
    text = "First sentence. Second sentence. Third sentence. Fourth."
    out = truncate_at_sentence_boundary(text, 35)
    assert out == "First sentence. Second sentence."


def test_truncate_no_boundary_uses_ellipsis():
    text = "a" * 100
    out = truncate_at_sentence_boundary(text, 20)
    assert out.endswith("…")
    assert len(out) <= 21  # 20 chars + ellipsis


def test_truncate_empty_text():
    assert truncate_at_sentence_boundary("", 100) == ""


# ── build_state_prefix language ───────────────────────────────────────────


def test_prefix_lang_en_default():
    """Default lang=en — keywords stay English."""
    prefix = build_state_prefix(StateVector(), Substrate.fresh())
    assert "current state" in prefix
    assert "capacity" in prefix


def test_prefix_lang_ru_swaps_keywords():
    """lang=ru — first keyword Russian, axis names stay English."""
    prefix = build_state_prefix(StateVector(), Substrate.fresh(), lang="ru")
    assert "состояние" in prefix
    # axis names preserved English
    assert "balance" in prefix


def test_prefix_includes_capacity_zone():
    """Capacity zone always present (V1 wave-overlay A1 line)."""
    prefix = build_state_prefix(StateVector(), Substrate.fresh())
    # Default state.chem sum is 2.5 → "light" (chem_sum < 2.5 boundary)
    assert "capacity:" in prefix


# ── build_state_prefix runtime-aware extras ───────────────────────────────


class _StubLoop:
    def __init__(self, ts: float = 0.0):
        self.ts = ts


class _StubRuntime:
    """Duck-typed Runtime stub — exposes only what build_state_prefix reads."""

    def __init__(self, loop_ts: float = 100.0):
        self.loop = _StubLoop(ts=loop_ts)
        self._recent_events: list = []
        self._last_collapse_ts: float | None = None
        self._last_collapse_summary: dict = {}


def test_prefix_recent_recall_appears_with_runtime():
    """Recent recall event within 60s window → «недавно всплыло» line."""
    rt = _StubRuntime(loop_ts=100.0)
    rt._recent_events = [
        {"ts": 80.0, "kind": "recall", "text": "морской закат",
         "coherence": 0.5},
    ]
    prefix = build_state_prefix(
        StateVector(), Substrate.fresh(), runtime=rt, lang="ru",
    )
    assert "недавно всплыло" in prefix
    assert "морской закат" in prefix


def test_prefix_recent_recall_skipped_when_too_old():
    """Recall older than 60s window → not surfaced."""
    rt = _StubRuntime(loop_ts=200.0)
    rt._recent_events = [
        {"ts": 100.0, "kind": "recall", "text": "stale"},  # age 100s
    ]
    prefix = build_state_prefix(
        StateVector(), Substrate.fresh(), runtime=rt, lang="ru",
    )
    assert "недавно всплыло" not in prefix


def test_prefix_collapse_summary_appears_with_runtime():
    """Recent collapse (<24h) → «консолидировано сегодня N» line."""
    rt = _StubRuntime()
    rt._last_collapse_ts = time.time() - 3600.0  # 1 hour ago
    rt._last_collapse_summary = {"synthesized": 3}
    prefix = build_state_prefix(
        StateVector(), Substrate.fresh(), runtime=rt, lang="ru",
    )
    assert "консолидировано сегодня" in prefix
    assert "3" in prefix


def test_prefix_collapse_summary_skipped_when_stale():
    """Collapse older than 24h → not surfaced."""
    rt = _StubRuntime()
    rt._last_collapse_ts = time.time() - 86400.0 * 2  # 2 days ago
    rt._last_collapse_summary = {"synthesized": 5}
    prefix = build_state_prefix(
        StateVector(), Substrate.fresh(), runtime=rt, lang="ru",
    )
    assert "консолидировано сегодня" not in prefix


def test_prefix_no_runtime_no_extras():
    """Without runtime, recall + collapse lines absent."""
    prefix = build_state_prefix(StateVector(), Substrate.fresh())
    assert "recent recall" not in prefix
    assert "consolidated today" not in prefix


def test_prefix_recent_recall_filters_non_recall_events():
    """Only kind=recall events surface; focus/dissonance ignored."""
    rt = _StubRuntime(loop_ts=100.0)
    rt._recent_events = [
        {"ts": 90.0, "kind": "focus", "text": "focus event"},
        {"ts": 95.0, "kind": "dissonance", "text": "dissonance"},
    ]
    prefix = build_state_prefix(
        StateVector(), Substrate.fresh(), runtime=rt, lang="ru",
    )
    assert "недавно всплыло" not in prefix


# ── chat() max_tokens override (A3 capacity budget) ───────────────────────


def test_chat_uses_config_max_tokens_with_or_without_runtime(monkeypatch):
    """No max_tokens override — thinking models (Qwen3/R1) need full budget
    для reasoning_content. Config.max_tokens used regardless of runtime."""
    import json
    import urllib.request

    from process.llm_gateway import LLMConfig, LLMGateway

    class _MockResp:
        def __init__(self, payload):
            self._data = json.dumps(payload).encode("utf-8")
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return self._data

    captured: list = []

    def fake_urlopen(req, timeout=None):
        captured.append(json.loads(req.data.decode("utf-8")))
        return _MockResp({"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    rt = _StubRuntime()
    gateway = LLMGateway(LLMConfig(max_tokens=500))
    intense_state = StateVector(
        chem=np.array([0.9, 0.9, 0.9, 0.9, 0.9]),
    )
    gateway.chat("hi", Substrate.fresh(), intense_state, runtime=rt)
    assert captured[0]["max_tokens"] == 500


def test_chat_falls_back_to_reasoning_content_when_empty(monkeypatch):
    """Thinking model returns content='' + reasoning_content full →
    fallback к reasoning_content."""
    import json
    import urllib.request

    from process.llm_gateway import LLMConfig, LLMGateway

    class _MockResp:
        def __init__(self, payload):
            self._data = json.dumps(payload).encode("utf-8")
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return self._data

    def fake_urlopen(req, timeout=None):
        return _MockResp({"choices": [{"message": {
            "content": "",
            "reasoning_content": "thinking out loud",
        }}]})

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    gateway = LLMGateway(LLMConfig())
    out = gateway.chat("hi", Substrate.fresh(), StateVector())
    assert out == "thinking out loud"


def test_chat_without_runtime_uses_config_max_tokens(monkeypatch):
    """Без runtime — chat сохраняет default config.max_tokens (backward-compat)."""
    import json
    import urllib.request

    from process.llm_gateway import LLMConfig, LLMGateway

    class _MockResp:
        def __init__(self, payload):
            self._data = json.dumps(payload).encode("utf-8")
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return self._data

    captured: list = []

    def fake_urlopen(req, timeout=None):
        captured.append(json.loads(req.data.decode("utf-8")))
        return _MockResp({"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    gateway = LLMGateway(LLMConfig(max_tokens=500))
    gateway.chat("hi", Substrate.fresh(), StateVector())
    assert captured[0]["max_tokens"] == 500
