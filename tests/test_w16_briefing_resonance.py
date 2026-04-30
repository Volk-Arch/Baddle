"""W16.4 — Adiabatic adjustment briefing section tests.

Покрывает:
  - _briefing_resonance_check skip при drift < 0.3
  - section returned при drift в [0.3, 0.4) — kind="info"
  - section returned при drift >= 0.4 — kind="highlight"
  - axis label localization (RU)
  - Section appears в _BRIEFING_SECTIONS registry
"""
from __future__ import annotations

from unittest.mock import patch, MagicMock

import pytest


def test_briefing_section_in_registry():
    from src.process.briefings import _BRIEFING_SECTIONS
    names = [name for name, _ in _BRIEFING_SECTIONS]
    assert "resonance" in names


def test_briefing_skips_at_low_drift(monkeypatch):
    from src.process.briefings import _briefing_resonance_check
    fake_rgk = MagicMock()
    fake_rgk.sync_error_wave.return_value = {"max_value": 0.2, "max_axis": "dopamine_gain"}
    monkeypatch.setattr("src.substrate.rgk.get_global_rgk", lambda: fake_rgk)
    assert _briefing_resonance_check(loop=None) is None


def test_briefing_returns_info_section_at_03(monkeypatch):
    from src.process.briefings import _briefing_resonance_check
    fake_rgk = MagicMock()
    fake_rgk.sync_error_wave.return_value = {"max_value": 0.35, "max_axis": "dopamine_gain"}
    monkeypatch.setattr("src.substrate.rgk.get_global_rgk", lambda: fake_rgk)
    s = _briefing_resonance_check(loop=None)
    assert s is not None
    assert s["kind"] == "info"
    assert "мотивация" in s["title"].lower() or "DA" in s["title"]


def test_briefing_returns_highlight_at_04(monkeypatch):
    from src.process.briefings import _briefing_resonance_check
    fake_rgk = MagicMock()
    fake_rgk.sync_error_wave.return_value = {"max_value": 0.55, "max_axis": "norepinephrine_aperture"}
    monkeypatch.setattr("src.substrate.rgk.get_global_rgk", lambda: fake_rgk)
    s = _briefing_resonance_check(loop=None)
    assert s is not None
    assert s["kind"] == "highlight"
    assert "probe" in s["subtitle"].lower() or "настроить" in s["subtitle"]


def test_briefing_uses_axis_label(monkeypatch):
    """Все 5 axes маппятся на русские labels."""
    from src.process.briefings import _briefing_resonance_check, _AXIS_LABELS_RU
    fake_rgk = MagicMock()
    for axis in [
        "dopamine_gain", "serotonin_hysteresis", "norepinephrine_aperture",
        "acetylcholine_plasticity", "gaba_damping",
    ]:
        fake_rgk.sync_error_wave.return_value = {"max_value": 0.4, "max_axis": axis}
        monkeypatch.setattr("src.substrate.rgk.get_global_rgk", lambda r=fake_rgk: r)
        s = _briefing_resonance_check(loop=None)
        assert s is not None
        # Either Russian label or fallback to raw axis name
        assert _AXIS_LABELS_RU[axis] in s["title"] or axis in s["title"]


def test_briefing_handles_unknown_axis_gracefully(monkeypatch):
    """Unknown axis (could happen if wave returns junk) → fallback на raw name."""
    from src.process.briefings import _briefing_resonance_check
    fake_rgk = MagicMock()
    fake_rgk.sync_error_wave.return_value = {"max_value": 0.5, "max_axis": "weird_axis"}
    monkeypatch.setattr("src.substrate.rgk.get_global_rgk", lambda: fake_rgk)
    s = _briefing_resonance_check(loop=None)
    assert s is not None
    assert "weird_axis" in s["title"]


def test_briefing_returns_none_on_exception(monkeypatch):
    from src.process.briefings import _briefing_resonance_check
    fake_rgk = MagicMock()
    fake_rgk.sync_error_wave.side_effect = RuntimeError("boom")
    monkeypatch.setattr("src.substrate.rgk.get_global_rgk", lambda: fake_rgk)
    assert _briefing_resonance_check(loop=None) is None


def test_briefing_no_max_axis_returns_section_with_empty_label(monkeypatch):
    """Wave без max_axis (странный edge case) — секция с пустым label."""
    from src.process.briefings import _briefing_resonance_check
    fake_rgk = MagicMock()
    fake_rgk.sync_error_wave.return_value = {"max_value": 0.5, "max_axis": ""}
    monkeypatch.setattr("src.substrate.rgk.get_global_rgk", lambda: fake_rgk)
    s = _briefing_resonance_check(loop=None)
    # Defensive: продолжает работать, label пустой
    assert s is not None
