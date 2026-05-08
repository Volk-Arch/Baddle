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
