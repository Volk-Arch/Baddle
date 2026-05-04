"""W16.4 — Adiabatic adjustment briefing section tests.

Покрывает:
  - _briefing_resonance_check skip при drift < 0.3
  - 0.3..0.4 → kind="info" (heads-up без probe)
  - >= 0.4 → kind="probe" с question_key (interactive textarea inline)
  - Rate-limit coordination: mark_emitted при build, повтор → fallback на info
  - Axis label localization (RU)
  - Defensive: exceptions / unknown axis / empty axis
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest


@pytest.fixture(autouse=True)
def _reset_analogies_state(monkeypatch, tmp_path):
    """Каждый тест — изолированный rate-limit state + temp log file."""
    from src.transfer.analogies import _LAST_EMITTED, _LAST_EMITTED_KEY, _DAILY_COUNT, _TARGET_EMB_CACHE
    _LAST_EMITTED.clear()
    _LAST_EMITTED_KEY.clear()
    _DAILY_COUNT.clear()
    _TARGET_EMB_CACHE.clear()
    log_file = tmp_path / "analogies_log.jsonl"
    monkeypatch.setattr("src.transfer.analogies.ANALOGIES_LOG_FILE", log_file)
    # JsonlStore primitive держит свою копию path — патчим тоже.
    from src.transfer import analogies as _analogies
    monkeypatch.setattr(_analogies._store, "path", log_file)
    yield log_file


def _patch_wave(monkeypatch, max_value, max_axis="dopamine_gain"):
    fake_rgk = MagicMock()
    fake_rgk.sync_error_wave.return_value = {"max_value": max_value, "max_axis": max_axis}
    monkeypatch.setattr("src.substrate.rgk.get_global_rgk", lambda: fake_rgk)
    return fake_rgk


# ── Registry / threshold ────────────────────────────────────────────────────

def test_briefing_section_in_registry():
    from src.process.briefings import _BRIEFING_SECTIONS
    names = [name for name, _ in _BRIEFING_SECTIONS]
    assert "resonance" in names


def test_briefing_skips_at_low_drift(monkeypatch):
    from src.process.briefings import _briefing_resonance_check
    _patch_wave(monkeypatch, 0.2)
    assert _briefing_resonance_check(loop=None) is None


# ── Tier 1 (info-only, 0.3..0.4) ──────────────────────────────────────────

def test_briefing_info_section_at_03(monkeypatch):
    from src.process.briefings import _briefing_resonance_check
    _patch_wave(monkeypatch, 0.35, "dopamine_gain")
    s = _briefing_resonance_check(loop=None)
    assert s is not None
    assert s["kind"] == "info"
    assert "question_key" not in s   # no interactive probe at this tier
    # Title contains label
    assert "мотивация" in s["title"].lower() or "DA" in s["title"]


# ── Tier 2 (interactive probe, >= 0.4) ────────────────────────────────────

def test_briefing_probe_section_at_04(monkeypatch):
    from src.process.briefings import _briefing_resonance_check
    _patch_wave(monkeypatch, 0.55, "norepinephrine_aperture")
    s = _briefing_resonance_check(loop=None)
    assert s is not None
    assert s["kind"] == "probe"
    assert s["question_key"]
    assert s["deficit_kind"] == "axis_norepinephrine_aperture"
    assert s["target_state_key"]
    # Title is the question text, not status mention
    assert "axis" in s["subtitle"].lower() or "drift" in s["subtitle"].lower()


def test_briefing_probe_marks_emitted(monkeypatch):
    """После build, _LAST_EMITTED содержит deficit_kind — это блокирует
    detect_axis_mismatch_probe в течение дня."""
    from src.process.briefings import _briefing_resonance_check
    from src.transfer.analogies import _LAST_EMITTED
    _patch_wave(monkeypatch, 0.5, "dopamine_gain")
    _briefing_resonance_check(loop=None)
    assert "axis_dopamine_gain" in _LAST_EMITTED


def test_briefing_falls_back_to_info_after_emitted(monkeypatch):
    """Если pick_analogy уже отдал probe (cooldown active) — section returns
    info-only fallback вместо probe."""
    from src.process.briefings import _briefing_resonance_check
    from src.transfer.analogies import mark_emitted, get_question
    # Simulate уже emitted сегодня
    q = get_question("axis_da_low")
    mark_emitted(q)

    _patch_wave(monkeypatch, 0.5, "dopamine_gain")
    s = _briefing_resonance_check(loop=None)
    assert s is not None
    assert s["kind"] == "info"
    assert "question_key" not in s
    assert "уже был" in s["subtitle"] or "сегодня" in s["subtitle"].lower()


# ── Axis labels ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("axis", [
    "dopamine_gain", "serotonin_hysteresis", "norepinephrine_aperture",
    "acetylcholine_plasticity", "gaba_damping",
])
def test_briefing_uses_axis_label(monkeypatch, axis):
    from src.process.briefings import _briefing_resonance_check, _AXIS_LABELS_RU
    _patch_wave(monkeypatch, 0.45, axis)
    s = _briefing_resonance_check(loop=None)
    assert s is not None
    label = _AXIS_LABELS_RU[axis]
    # Tier 2 — title is question text, label лежит в subtitle. Tier 1 — label
    # лежит в title. В обоих кейсах label должен быть найден где-то.
    full_text = (s.get("title", "") + " " + s.get("subtitle", "")).lower()
    assert label.lower() in full_text


def test_briefing_handles_unknown_axis_gracefully(monkeypatch):
    """Unknown axis (could happen if wave returns junk) — fallback на raw."""
    from src.process.briefings import _briefing_resonance_check
    _patch_wave(monkeypatch, 0.35, "weird_axis")  # tier 1 (info) — no probe
    s = _briefing_resonance_check(loop=None)
    assert s is not None
    assert "weird_axis" in s["title"]


def test_briefing_unknown_axis_at_tier2_falls_back(monkeypatch):
    """At tier 2, pick_analogy('axis', axis_name='weird_axis') has no questions
    → returns None → section degrades to info fallback."""
    from src.process.briefings import _briefing_resonance_check
    _patch_wave(monkeypatch, 0.5, "weird_axis")
    s = _briefing_resonance_check(loop=None)
    assert s is not None
    assert s["kind"] == "info"
    assert "question_key" not in s


# ── Defensive ──────────────────────────────────────────────────────────────

def test_briefing_returns_none_on_exception(monkeypatch):
    from src.process.briefings import _briefing_resonance_check
    fake_rgk = MagicMock()
    fake_rgk.sync_error_wave.side_effect = RuntimeError("boom")
    monkeypatch.setattr("src.substrate.rgk.get_global_rgk", lambda: fake_rgk)
    assert _briefing_resonance_check(loop=None) is None


def test_briefing_empty_max_axis_at_tier2(monkeypatch):
    """max_value >= 0.4 но max_axis="" — degrades в info fallback."""
    from src.process.briefings import _briefing_resonance_check
    _patch_wave(monkeypatch, 0.5, "")
    s = _briefing_resonance_check(loop=None)
    assert s is not None
    assert s["kind"] == "info"
