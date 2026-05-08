"""Phase 3 D pilot — detector replacement framework tests.

Verify что:
- coherence_crit_from_wave fires correctly когда conditions match
- Returns None когда HRV manager off / no recent dissonance / coh above threshold
- Signal type/dedup_key совпадает с original detect_coherence_crit
- DEPRECATED_DETECTORS env var parsing works
- A/B log writes JSON entries
- Cognitive_loop integration: original skipped когда detector в DEPRECATED set
"""
from __future__ import annotations

import json
import os
import time
import pytest

from src.wave_engine.detector_replacements import (
    coherence_crit_from_wave, REPLACEMENT_FUNCTIONS, log_ab_decision,
    HRV_COHERENCE_CRITICAL,
)
from src.wave_engine.generator import EmissionEvent
import numpy as np


# ── Fixtures ────────────────────────────────────────────────────────────────


@pytest.fixture
def fake_rgk_low_coherence():
    """Mock РГК с low hrv_coherence."""
    class FakeRGK:
        hrv_coherence = 0.15  # below CRITICAL=0.25
    return FakeRGK()


@pytest.fixture
def fake_rgk_normal_coherence():
    """Mock РГК с normal coherence (above threshold)."""
    class FakeRGK:
        hrv_coherence = 0.5
    return FakeRGK()


@pytest.fixture
def dissonance_emission():
    """Sample dissonance EmissionEvent."""
    return EmissionEvent(
        tick=100, kind='dissonance',
        phases=np.zeros(64),
        coherence=0.1, distinctness=0.5,
        note='R=0.1 below 0.4-2σ',
    )


@pytest.fixture
def focus_emission():
    """Sample focus EmissionEvent (не dissonance)."""
    return EmissionEvent(
        tick=100, kind='focus',
        phases=np.zeros(64),
        coherence=0.5, distinctness=0.5,
        note='R=0.5 > q75',
    )


@pytest.fixture
def mock_hrv_manager_running(monkeypatch):
    """HRV manager.is_running → True."""
    class FakeManager:
        is_running = True
    monkeypatch.setattr(
        "src.sensors.manager.get_manager", lambda: FakeManager(),
    )


@pytest.fixture
def mock_hrv_manager_off(monkeypatch):
    """HRV manager.is_running → False."""
    class FakeManager:
        is_running = False
    monkeypatch.setattr(
        "src.sensors.manager.get_manager", lambda: FakeManager(),
    )


# ── coherence_crit_from_wave tests ──────────────────────────────────────────


def test_fires_when_all_conditions_met(fake_rgk_low_coherence,
                                         dissonance_emission,
                                         mock_hrv_manager_running):
    """Coherence < 0.25 + dissonance emission + HRV running → Signal."""
    sig = coherence_crit_from_wave(
        fake_rgk_low_coherence, [dissonance_emission],
    )
    assert sig is not None
    assert sig.type == 'coherence_crit'
    assert sig.dedup_key == 'coherence_crit'
    assert sig.urgency >= 0.75
    assert sig.urgency <= 1.0
    assert sig.content['wave_replacement'] is True
    assert 'dissonance' in sig.content['wave_kinds_seen']


def test_skip_when_hrv_manager_off(fake_rgk_low_coherence,
                                     dissonance_emission,
                                     mock_hrv_manager_off):
    """HRV manager off → None (parity с original detect_coherence_crit)."""
    sig = coherence_crit_from_wave(
        fake_rgk_low_coherence, [dissonance_emission],
    )
    assert sig is None


def test_skip_when_no_dissonance(fake_rgk_low_coherence,
                                   focus_emission,
                                   mock_hrv_manager_running):
    """Only focus emissions, no dissonance → None."""
    sig = coherence_crit_from_wave(
        fake_rgk_low_coherence, [focus_emission],
    )
    assert sig is None


def test_skip_when_no_emissions(fake_rgk_low_coherence,
                                  mock_hrv_manager_running):
    """Empty emissions list → None."""
    sig = coherence_crit_from_wave(
        fake_rgk_low_coherence, [],
    )
    assert sig is None


def test_skip_when_coherence_above_threshold(fake_rgk_normal_coherence,
                                                dissonance_emission,
                                                mock_hrv_manager_running):
    """Coherence ≥ 0.25 → None даже при dissonance."""
    sig = coherence_crit_from_wave(
        fake_rgk_normal_coherence, [dissonance_emission],
    )
    assert sig is None


def test_skip_when_coherence_none(dissonance_emission,
                                    mock_hrv_manager_running):
    """rgk.hrv_coherence == None (no HRV data) → None."""
    class FakeRGK:
        hrv_coherence = None
    sig = coherence_crit_from_wave(
        FakeRGK(), [dissonance_emission],
    )
    assert sig is None


def test_signal_text_matches_original(fake_rgk_low_coherence,
                                        dissonance_emission,
                                        mock_hrv_manager_running):
    """Replacement Signal text == original detect_coherence_crit text."""
    sig = coherence_crit_from_wave(
        fake_rgk_low_coherence, [dissonance_emission],
    )
    assert sig.content['text'] == 'Coherence очень низкая. Сделай паузу.'
    assert sig.content['text_en'] == 'Coherence very low. Take a break.'
    assert sig.content['severity'] == 'warning'


def test_signal_dedup_key_collides_с_original(fake_rgk_low_coherence,
                                                 dissonance_emission,
                                                 mock_hrv_manager_running):
    """dedup_key='coherence_crit' — same as detect_coherence_crit, чтобы
    при parallel run dispatcher dedup'ил один из (whichever first)."""
    sig = coherence_crit_from_wave(
        fake_rgk_low_coherence, [dissonance_emission],
    )
    assert sig.dedup_key == 'coherence_crit'


# ── REPLACEMENT_FUNCTIONS registry ──────────────────────────────────────────


def test_registry_contains_coherence_crit():
    """REPLACEMENT_FUNCTIONS keyed by original detector name."""
    assert 'detect_coherence_crit' in REPLACEMENT_FUNCTIONS
    assert REPLACEMENT_FUNCTIONS['detect_coherence_crit'] is coherence_crit_from_wave


# ── A/B logging ────────────────────────────────────────────────────────────


def test_ab_log_writes_jsonl(tmp_path, monkeypatch):
    """log_ab_decision appends one line per call к detector_ab_log.jsonl."""
    monkeypatch.setattr(
        "src.storage.paths.DATA_DIR", tmp_path,
    )
    log_ab_decision(
        'detect_coherence_crit', source='original', fired=True,
        content_summary={'urgency': 0.85, 'type': 'coherence_crit'},
    )
    log_ab_decision(
        'detect_coherence_crit', source='wave_replacement', fired=False,
    )
    log_path = tmp_path / 'detector_ab_log.jsonl'
    assert log_path.exists()
    lines = log_path.read_text(encoding='utf-8').strip().split('\n')
    assert len(lines) == 2
    e1 = json.loads(lines[0])
    assert e1['detector'] == 'detect_coherence_crit'
    assert e1['source'] == 'original'
    assert e1['fired'] is True
    assert e1['content']['urgency'] == 0.85
    e2 = json.loads(lines[1])
    assert e2['source'] == 'wave_replacement'
    assert e2['fired'] is False
    assert 'content' not in e2  # not provided when fired=False


# ── DEPRECATED_DETECTORS env var ──────────────────────────────────────────


def test_deprecated_detectors_default_empty(monkeypatch):
    """No env var → empty set (initial pilot mode — observation only)."""
    monkeypatch.delenv("WAVE_DEPRECATED_DETECTORS", raising=False)
    # Re-import module к pick up clean env
    import importlib
    import src.wave_engine.config as cfg
    importlib.reload(cfg)
    assert cfg.DEPRECATED_DETECTORS == set()


def test_deprecated_detectors_from_env(monkeypatch):
    """Env var WAVE_DEPRECATED_DETECTORS=foo,bar → set parsed."""
    monkeypatch.setenv("WAVE_DEPRECATED_DETECTORS", "detect_coherence_crit, detect_morning_briefing ")
    import importlib
    import src.wave_engine.config as cfg
    importlib.reload(cfg)
    assert 'detect_coherence_crit' in cfg.DEPRECATED_DETECTORS
    assert 'detect_morning_briefing' in cfg.DEPRECATED_DETECTORS


def test_deprecated_detectors_runtime_mutation():
    """Set is mutable — runtime add для testing/dev override."""
    import src.wave_engine.config as cfg
    original = set(cfg.DEPRECATED_DETECTORS)
    try:
        cfg.DEPRECATED_DETECTORS.add('detect_test_runtime')
        assert 'detect_test_runtime' in cfg.DEPRECATED_DETECTORS
    finally:
        cfg.DEPRECATED_DETECTORS.clear()
        cfg.DEPRECATED_DETECTORS.update(original)
