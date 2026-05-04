"""Unit tests для frequency_regime + focus_residue.
См. docs/hrv-design.md § Frequency regime + docs/resonance-model.md.
W10 closure (todo-20): UserState shim removed; tests читают РГК напрямую.
"""
from unittest.mock import patch

import pytest

from src.substrate.rgk import РГК


# ── frequency_regime ───────────────────────────────────────────────────────

def test_frequency_regime_flat_when_no_hrv():
    rgk = РГК()
    assert rgk.frequency_regime() == "flat"


def test_frequency_regime_long_wave():
    rgk = РГК()
    rgk.hrv_coherence = 0.7
    rgk.hrv_rmssd = 40
    rgk.user.aperture.value = 0.3
    assert rgk.frequency_regime() == "long_wave"


def test_frequency_regime_short_wave_low_coherence():
    rgk = РГК()
    rgk.hrv_coherence = 0.3
    assert rgk.frequency_regime() == "short_wave"


def test_frequency_regime_short_wave_high_ne():
    rgk = РГК()
    rgk.hrv_coherence = 0.5
    rgk.user.aperture.value = 0.8
    assert rgk.frequency_regime() == "short_wave"


def test_frequency_regime_mixed():
    rgk = РГК()
    rgk.hrv_coherence = 0.5
    rgk.hrv_rmssd = 25
    rgk.user.aperture.value = 0.55
    assert rgk.frequency_regime() == "mixed"


def test_frequency_regime_long_wave_requires_all_three():
    """coherence>0.6 alone не достаточно — нужно ещё RMSSD>30 и NE<0.5."""
    rgk = РГК()
    rgk.hrv_coherence = 0.7
    rgk.hrv_rmssd = 20   # low
    rgk.user.aperture.value = 0.3
    assert rgk.frequency_regime() == "mixed"


# ── focus_residue ──────────────────────────────────────────────────────────

def test_focus_residue_starts_zero():
    rgk = РГК()
    assert rgk.focus_residue == 0.0


def test_focus_residue_first_bump_no_change():
    """Первый bump без previous input/mode — без приращения."""
    rgk = РГК()
    rgk.u_focus_bump(mode_id="free", now=1000.0)
    assert rgk.focus_residue == 0.0


def test_focus_residue_rapid_input():
    """Два bump'а подряд (< 30 сек) → +0.05."""
    rgk = РГК()
    rgk.u_focus_bump(mode_id="free", now=1000.0)
    rgk.u_focus_bump(mode_id="free", now=1010.0)   # 10 сек спустя
    assert rgk.focus_residue == pytest.approx(0.05, abs=1e-6)


def test_focus_residue_mode_switch():
    """Mode change → +0.15."""
    rgk = РГК()
    rgk.u_focus_bump(mode_id="free", now=1000.0)
    rgk.u_focus_bump(mode_id="horizon", now=1100.0)   # 100 сек, не rapid
    assert rgk.focus_residue == pytest.approx(0.15, abs=1e-6)


def test_focus_residue_rapid_plus_switch():
    """Rapid + mode switch вместе → 0.05 + 0.15 = 0.20."""
    rgk = РГК()
    rgk.u_focus_bump(mode_id="free", now=1000.0)
    rgk.u_focus_bump(mode_id="horizon", now=1010.0)   # rapid + switch
    assert rgk.focus_residue == pytest.approx(0.20, abs=1e-6)


def test_focus_residue_clamps_at_one():
    rgk = РГК()
    rgk.u_focus_bump(mode_id="free", now=1000.0)
    for i in range(20):   # 20 mode switches → would be 3.0+ unclamped
        next_mode = "horizon" if i % 2 else "free"
        rgk.u_focus_bump(mode_id=next_mode, now=1000.0 + (i + 1) * 60)
    assert rgk.focus_residue == 1.0


def test_focus_residue_decay():
    rgk = РГК()
    rgk.focus_residue = 0.5
    rgk.u_focus_decay(dt_seconds=120)   # 2 min → -0.10
    assert rgk.focus_residue == pytest.approx(0.40, abs=1e-6)


def test_focus_residue_decay_floors_at_zero():
    rgk = РГК()
    rgk.focus_residue = 0.05
    rgk.u_focus_decay(dt_seconds=600)   # 10 min would be -0.5
    assert rgk.focus_residue == 0.0


def test_focus_residue_decay_zero_dt_noop():
    rgk = РГК()
    rgk.focus_residue = 0.3
    rgk.u_focus_decay(dt_seconds=0)
    assert rgk.focus_residue == 0.3


# ── Persistence ────────────────────────────────────────────────────────────

def test_focus_residue_in_serialize_user():
    rgk = РГК()
    rgk.focus_residue = 0.42
    d = rgk.serialize_user()
    assert d["focus_residue"] == pytest.approx(0.42, abs=1e-3)


def test_frequency_regime_in_serialize_user():
    rgk = РГК()
    rgk.hrv_coherence = 0.7
    rgk.hrv_rmssd = 40
    rgk.user.aperture.value = 0.3
    d = rgk.serialize_user()
    assert d["frequency_regime"] == "long_wave"


def test_focus_residue_roundtrip_through_load_user():
    rgk = РГК()
    rgk.focus_residue = 0.33
    d = rgk.serialize_user()
    rgk2 = РГК()
    rgk2.load_user(d)
    assert rgk2.focus_residue == pytest.approx(0.33, abs=1e-3)


# ── Integration: detect_observation_suggestions skips on high residue ───────

def test_observation_suggestions_skipped_on_high_residue():
    """focus_residue > 0.5 → silent skip без update throttle."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from src.process.detectors import DetectorContext, detect_observation_suggestions

    loop = SimpleNamespace(
        SUGGESTIONS_CHECK_INTERVAL=86400.0,
        SUGGESTIONS_MAX_PER_DAY=2,
        _throttled=MagicMock(return_value=True),
    )
    ctx = DetectorContext(now=1_000_000.0,
                          rgk=SimpleNamespace(silence_press=0.0,
                                              focus_residue=0.7,
                                              hrv_surprise=lambda: 0.0,
                                              _last_input_ts=None),
                          loop=loop)
    with patch("src.process.suggestions.collect_suggestions") as mock_collect:
        result = list(detect_observation_suggestions(ctx))
    assert result == []
    # Throttle не trigger'ится — collect не вызвана
    mock_collect.assert_not_called()
    # И _throttled не вызван — silent skip до compute
    loop._throttled.assert_not_called()
