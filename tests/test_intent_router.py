"""Mode detection — LLM-first (Igor «keyword ужасно»). The LLM picks the best-fit
mode from the catalog; keyword + state-affinity is the offline fallback only."""
from __future__ import annotations

from process.intent_router import pick_mode_with_args


class _StubGateway:
    def __init__(self, resp):
        self.resp = resp
        self.calls = 0
        self.last_kwargs = None

    def chat(self, *a, **k):
        self.calls += 1
        self.last_kwargs = k
        return self.resp


class _StubRuntime:
    def __init__(self, llm_resp, llm_on=True):
        self.llm_gateway = _StubGateway(llm_resp)
        self.substrate = object()
        self.loop = type("L", (), {"state": object()})()
        self._llm_on = llm_on

    def _llm_active(self):
        return self._llm_on


def test_llm_first_returns_llm_choice():
    rt = _StubRuntime("race")
    tool, _args = pick_mode_with_args(
        "помоги выбрать что приготовить на ужин сегодня вечером", runtime=rt,
    )
    assert tool is not None and tool.mode_id == "race"
    assert rt.llm_gateway.calls == 1
    # classification must be clean — state prefix suppressed (hot-path contamination).
    assert rt.llm_gateway.last_kwargs.get("suppress_state_prefix") is True


def test_short_text_skips_llm_and_keyword():
    rt = _StubRuntime("race")
    tool, _ = pick_mode_with_args("выбор?", runtime=rt)   # < 25 chars → plain chat
    assert tool is None
    assert rt.llm_gateway.calls == 0


def test_llm_none_is_plain_chat():
    rt = _StubRuntime("none")
    tool, _ = pick_mode_with_args(
        "расскажи как прошёл твой день сегодня вечером", runtime=rt,
    )
    assert tool is None


def test_offline_falls_back_to_keyword_no_llm():
    rt = _StubRuntime("race", llm_on=False)
    tool, _ = pick_mode_with_args("что выбрать на ужин: пицца или суп", runtime=rt)
    assert tool is not None and tool.mode_id == "race"
    assert rt.llm_gateway.calls == 0   # LLM never called when inactive


def test_no_runtime_keyword_fallback():
    # No runtime at all (e.g. a bare caller) → keyword path, no crash.
    tool, _ = pick_mode_with_args("что выбрать: A или B")
    assert tool is not None and tool.mode_id == "race"
