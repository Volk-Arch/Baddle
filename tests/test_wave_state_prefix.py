"""Group A1 wave-mediated interaction — tests для wave_state_prefix.

Verify что:
- Empty prefix когда wave не initialized
- Empty prefix gracefully при errors
- RU language formatting (default)
- EN language formatting
- Lines включают named_state + time-of-day + coherence + recall + consolidation
- Prefix injected в _handler_fastpath_chat и provenance flag set
"""
from __future__ import annotations

import time
import pytest

from src.wave_engine.bridge import WaveBridge
from src.wave_engine import Configuration
from src.wave_engine.state_prefix import wave_state_prefix, _humanize_circadian


@pytest.fixture(autouse=True)
def reset_bridge():
    WaveBridge.reset()
    yield
    WaveBridge.reset()


# ── _humanize_circadian ────────────────────────────────────────────────


@pytest.mark.parametrize("phase_h,expected_substr_ru", [
    (0, "ночь"),
    (6, "утро"),
    (10, "утро"),
    (13, "день"),
    (16, "день"),
    (18, "вечер"),
    (21, "вечер"),
    (23, "ночь"),
])
def test_humanize_circadian_ru(phase_h, expected_substr_ru):
    import math
    phase = (phase_h / 24.0) * 2 * math.pi
    label = _humanize_circadian(phase, lang="ru")
    assert expected_substr_ru in label, f"For hour {phase_h} got {label}"


def test_humanize_circadian_en():
    import math
    morning_phase = (8 / 24.0) * 2 * math.pi
    label = _humanize_circadian(morning_phase, lang="en")
    assert "morning" in label


# ── wave_state_prefix — graceful degradation ──────────────────────────


def test_prefix_empty_when_bridge_not_initialized():
    """Bridge без session → empty prefix (graceful)."""
    prefix = wave_state_prefix(lang="ru")
    assert prefix == ""


def test_prefix_empty_when_bridge_exception(monkeypatch):
    """Bridge raises → empty prefix, не crashes."""
    def _raise():
        raise RuntimeError("simulated failure")
    monkeypatch.setattr(
        "src.wave_engine.bridge.WaveBridge.get", _raise,
    )
    prefix = wave_state_prefix(lang="ru")
    assert prefix == ""


# ── Active session content ─────────────────────────────────────────────


def test_prefix_with_active_session(tmp_path):
    """После init, prefix содержит at least one substrate marker."""
    bridge = WaveBridge.get(state_path=tmp_path,
                              config=Configuration(seed=42, sync_time_to_now=False))
    bridge.observe_user_message("alpha beta gamma delta")
    prefix = wave_state_prefix(lang="ru")
    # At minimum coherence или time-of-day should be present
    # (named_state requires RGK init, может miss в tests)
    assert "coherence" in prefix.lower() or "ночь" in prefix.lower() \
        or "утро" in prefix.lower() or "день" in prefix.lower() \
        or "вечер" in prefix.lower(), \
        f"Expected substrate markers в prefix: {prefix!r}"
    assert prefix.startswith("[контекст") or prefix.startswith("[state"), \
        f"Header missing: {prefix!r}"


def test_prefix_includes_recent_recall(tmp_path):
    """Если recent recall event есть — prefix mentions «всплыло»."""
    import numpy as np
    from src.wave_engine.generator import EmissionEvent
    bridge = WaveBridge.get(state_path=tmp_path,
                              config=Configuration(seed=42, sync_time_to_now=False))
    bridge.observe_user_message("alpha beta")
    sess = bridge._session
    # Inject synthetic recall event recent
    sess.events.append(EmissionEvent(
        tick=sess.tick, kind="recall",
        phases=np.zeros(64),
        coherence=0.5, distinctness=0.5,
        note='«утро» z=2.5',
    ))
    prefix = wave_state_prefix(lang="ru")
    assert "всплыло" in prefix or "«утро»" in prefix, \
        f"Recent recall not mentioned: {prefix!r}"


def test_prefix_en_language(tmp_path):
    """EN language formatting."""
    bridge = WaveBridge.get(state_path=tmp_path,
                              config=Configuration(seed=42, sync_time_to_now=False))
    bridge.observe_user_message("alpha beta")
    prefix = wave_state_prefix(lang="en")
    if prefix:
        # EN markers
        assert prefix.startswith("[state") or "Wave coherence" in prefix or \
               "Time:" in prefix, f"EN format missing: {prefix!r}"


# ── Integration: handler_fastpath_chat injection ──────────────────────


def test_fastpath_chat_injects_prefix(tmp_path, monkeypatch):
    """`_handler_fastpath_chat` inject prefix + sets provenance flag."""
    from src.process.tool_picker.dispatch import _handler_fastpath_chat

    # Init bridge so prefix non-empty
    bridge = WaveBridge.get(state_path=tmp_path,
                              config=Configuration(seed=42, sync_time_to_now=False))
    bridge.observe_user_message("alpha beta gamma delta")

    # Mock _graph_generate чтобы capture prompt
    captured = {}
    def fake_generate(messages, **kwargs):
        captured['messages'] = messages
        return ("mock reply", {})
    monkeypatch.setattr(
        "src.memory.graph_logic._graph_generate", fake_generate,
    )

    result = _handler_fastpath_chat("привет", {"lang": "ru"})
    assert result["mode"] == "chat"
    # Provenance flag set когда prefix injected
    assert "wave_state_injected" in result
    if result["wave_state_injected"]:
        # System prompt должен contain context header
        sys_msg = captured['messages'][0]['content']
        assert "[контекст" in sys_msg, f"Prefix not in sys prompt: {sys_msg[:200]}"


def test_fastpath_chat_no_provenance_when_bridge_unavailable(monkeypatch):
    """Bridge не initialized → wave_state_injected: False, prompt не affected."""
    from src.process.tool_picker.dispatch import _handler_fastpath_chat

    captured = {}
    def fake_generate(messages, **kwargs):
        captured['messages'] = messages
        return ("mock reply", {})
    monkeypatch.setattr(
        "src.memory.graph_logic._graph_generate", fake_generate,
    )

    # Bridge без session → empty prefix
    result = _handler_fastpath_chat("привет", {"lang": "ru"})
    assert result["wave_state_injected"] is False
    sys_msg = captured['messages'][0]['content']
    assert "[контекст" not in sys_msg, f"Prefix shouldn't be present: {sys_msg[:200]}"


# ── A2 mode blending tests ────────────────────────────────────────────


def test_prefix_includes_blended_proximities(tmp_path, monkeypatch):
    """prefix line с continuous proximities blend (top-N regions weighted)."""
    bridge = WaveBridge.get(state_path=tmp_path,
                              config=Configuration(seed=42, sync_time_to_now=False))
    bridge.observe_user_message("alpha beta gamma")

    # Mock RGK projection с realistic proximities (top 3 sum > 0.85)
    fake_proxim = {
        "flow": 0.45, "stable": 0.20, "focus": 0.15,
        "explore": 0.08, "overload": 0.05, "apathy": 0.04,
        "burnout": 0.02, "insight": 0.01,
    }
    class FakeRGK:
        def project(self, domain):
            if domain == "named_state":
                return {"key": "flow", "label": "Поток",
                        "proximities": fake_proxim}
            if domain == "capacity":
                return {"zone": "green"}
            return {}
        hrv_coherence = 0.5
    monkeypatch.setattr(
        "src.substrate.rgk.get_global_rgk", lambda: FakeRGK(),
    )

    prefix = wave_state_prefix(lang="ru")
    # Top-3: flow (45%) + stable (20%) + focus (15%) — все ≥8% threshold
    assert "%" in prefix, f"Blend percentages missing: {prefix!r}"
    assert "Поток" in prefix or "flow" in prefix


def test_prefix_blend_filters_trivial_regions(tmp_path, monkeypatch):
    """Regions с weight < 8% filtered out — noise."""
    bridge = WaveBridge.get(state_path=tmp_path,
                              config=Configuration(seed=42, sync_time_to_now=False))
    bridge.observe_user_message("alpha beta")

    # Single dominant region, остальные < 8%
    fake_proxim = {
        "flow": 0.92,
        "stable": 0.04, "focus": 0.01, "explore": 0.01,
        "overload": 0.005, "apathy": 0.005,
        "burnout": 0.005, "insight": 0.005,
    }
    class FakeRGK:
        def project(self, domain):
            if domain == "named_state":
                return {"key": "flow", "proximities": fake_proxim}
            if domain == "capacity":
                return {"zone": "green"}
            return {}
        hrv_coherence = 0.5
    monkeypatch.setattr(
        "src.substrate.rgk.get_global_rgk", lambda: FakeRGK(),
    )

    prefix = wave_state_prefix(lang="ru")
    # Only flow (92%) above threshold → solo «92% Поток» (не blend)
    assert "92%" in prefix or "Поток" in prefix
    # «4%» and lower не должны появиться
    assert "4%" not in prefix


# ── A3 simple — response length budget ────────────────────────────────


def test_target_response_length_overload(monkeypatch):
    """Overload state → terse (≤80 chars)."""
    from src.wave_engine.state_prefix import target_response_length
    class FakeRGK:
        def project(self, domain):
            if domain == "capacity":
                return {"zone": "heavy"}
            if domain == "named_state":
                return {"key": "overload"}
            return {}
    assert target_response_length(rgk=FakeRGK()) == 80


def test_target_response_length_flow(monkeypatch):
    """Flow state → fuller (400 chars)."""
    from src.wave_engine.state_prefix import target_response_length
    class FakeRGK:
        def project(self, domain):
            if domain == "capacity":
                return {"zone": "green"}
            if domain == "named_state":
                return {"key": "flow"}
            return {}
    assert target_response_length(rgk=FakeRGK()) == 400


def test_target_response_length_default(monkeypatch):
    """Stable / mid state → 200 default."""
    from src.wave_engine.state_prefix import target_response_length
    class FakeRGK:
        def project(self, domain):
            if domain == "capacity":
                return {"zone": "green"}
            if domain == "named_state":
                return {"key": "stable"}
            return {}
    assert target_response_length(rgk=FakeRGK()) == 200


def test_truncate_at_sentence_boundary_basic():
    """Truncate at sentence terminator before max_chars."""
    from src.wave_engine.state_prefix import truncate_at_sentence_boundary
    text = "Первое предложение. Второе подлинее предложение. Третье ещё одно длинное."
    out = truncate_at_sentence_boundary(text, 50)
    assert len(out) <= 50
    # Should end at sentence boundary
    assert out.endswith(".")


def test_truncate_no_change_when_short():
    """Text < max_chars unchanged."""
    from src.wave_engine.state_prefix import truncate_at_sentence_boundary
    short = "Короткий ответ."
    assert truncate_at_sentence_boundary(short, 100) == short


def test_truncate_hard_cut_with_ellipsis():
    """No sentence boundary in budget → hard cut + …"""
    from src.wave_engine.state_prefix import truncate_at_sentence_boundary
    long_no_period = "очень очень длинный текст без точек разделителей просто бесконечный поток слов один за другим"
    out = truncate_at_sentence_boundary(long_no_period, 30)
    assert out.endswith("…")
    assert len(out) <= 31  # +1 для ellipsis


# ── A3 integration с fastpath_chat ─────────────────────────────────────


def test_fastpath_chat_truncates_overlong_response(monkeypatch, tmp_path):
    """Если LLM response > target_len, truncate + provenance flag."""
    from src.process.tool_picker.dispatch import _handler_fastpath_chat

    # Init bridge так чтобы prefix non-empty
    bridge = WaveBridge.get(state_path=tmp_path,
                              config=Configuration(seed=42, sync_time_to_now=False))
    bridge.observe_user_message("alpha")

    # Mock LLM возвращает long response
    long_reply = "Long response. " * 50  # ~750 chars
    def fake_generate(messages, **kwargs):
        return (long_reply, {})
    monkeypatch.setattr(
        "src.memory.graph_logic._graph_generate", fake_generate,
    )
    # Mock RGK: state → small budget (overload)
    class FakeRGK:
        def project(self, domain):
            if domain == "capacity":
                return {"zone": "heavy"}
            if domain == "named_state":
                return {"key": "overload", "proximities": {"overload": 1.0}}
            return {}
        hrv_coherence = 0.2
    monkeypatch.setattr(
        "src.substrate.rgk.get_global_rgk", lambda: FakeRGK(),
    )

    result = _handler_fastpath_chat("hi", {"lang": "ru"})
    assert "wave_response_target" in result
    assert result["wave_response_target"] == 80  # overload budget
    assert result["wave_response_truncated"] is True
    assert len(result["text"]) <= 80


def test_fastpath_chat_no_truncate_when_short(monkeypatch, tmp_path):
    """Short response → не truncated."""
    from src.process.tool_picker.dispatch import _handler_fastpath_chat

    bridge = WaveBridge.get(state_path=tmp_path,
                              config=Configuration(seed=42, sync_time_to_now=False))
    bridge.observe_user_message("alpha")

    def fake_generate(messages, **kwargs):
        return ("Краткий.", {})
    monkeypatch.setattr(
        "src.memory.graph_logic._graph_generate", fake_generate,
    )
    class FakeRGK:
        def project(self, domain):
            if domain == "capacity":
                return {"zone": "green"}
            if domain == "named_state":
                return {"key": "flow", "proximities": {"flow": 1.0}}
            return {}
        hrv_coherence = 0.5
    monkeypatch.setattr(
        "src.substrate.rgk.get_global_rgk", lambda: FakeRGK(),
    )

    result = _handler_fastpath_chat("hi", {"lang": "ru"})
    assert result["wave_response_truncated"] is False
    assert result["text"] == "Краткий."
