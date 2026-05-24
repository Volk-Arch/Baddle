"""Resonance analyzer spectral functions — pure-fn tests on synthetic signals
with known frequencies. Verifies peaks land where they should + resonance reads
peak alignment correctly. No Runtime — fast."""

from __future__ import annotations

import math

import numpy as np

from process.spectral import (
    SPEC_FMAX,
    SPEC_FMIN,
    _TIMEWAVES_HZ,
    baddle_spectrum,
    human_spectrum,
    log_freq_grid,
    resonance,
    slow_spectrum,
    _peak_align,
)


def _synthetic_rr(baseline_rr_ms=800.0, breath_hz=0.25, amp_ms=50.0, n_beats=160):
    """RR series mirroring the HRV simulator — baseline + breath sinusoid."""
    rr = []
    t = 0.0
    for _ in range(n_beats):
        val = baseline_rr_ms + amp_ms * math.sin(2 * math.pi * breath_hz * t)
        rr.append(val)
        t += val / 1000.0
    return rr


def _near(found, target, tol_oct=0.16):
    assert found is not None, "peak not detected"
    assert abs(math.log2(found / target)) < tol_oct, f"{found} vs {target}"


def test_log_grid_spans_full_range():
    grid = log_freq_grid()
    assert np.isclose(grid[0], SPEC_FMIN)
    assert np.isclose(grid[-1], SPEC_FMAX)
    assert np.all(np.diff(grid) > 0)
    # ~6 decades: timewaves (1e-6) up to the tick Nyquist (2.5 Hz)
    assert np.log10(grid[-1] / grid[0]) > 5.0


def test_timewave_peaks_present_at_known_freqs():
    b = baddle_spectrum(0.25, 1.0)
    for name in ("infradian", "circadian", "ultradian"):
        assert np.isclose(b["peaks"][name], _TIMEWAVES_HZ[name])


def test_slow_spectrum_detects_chem_oscillation():
    # one chem axis oscillating at 0.01 Hz over 300s → mood peak there
    n, dt, f0 = 600, 0.5, 0.01
    traj = []
    for i in range(n):
        t = i * dt
        chem = [0.5 + 0.2 * math.sin(2 * math.pi * f0 * t), 0.5, 0.5, 0.5, 0.5]
        traj.append((t, chem))
    b = baddle_spectrum(0.25, 1.0, chem_traj=traj)
    _near(b["peaks"]["mood"], f0, tol_oct=0.4)


def test_slow_spectrum_empty_on_cold_start():
    grid = log_freq_grid()
    assert not np.any(slow_spectrum([], grid))
    assert not np.any(slow_spectrum(None, grid))


def test_human_breath_peak_tracks_modulation():
    for bhz in (0.18, 0.25, 0.32):
        h = human_spectrum(_synthetic_rr(breath_hz=bhz))
        assert h["has_signal"]
        _near(h["peaks"]["breath"], bhz)


def test_human_heart_peak_at_mean_hr():
    # 750ms baseline → 80 bpm → 1.333 Hz
    h = human_spectrum(_synthetic_rr(baseline_rr_ms=750.0))
    _near(h["peaks"]["heart"], 60000.0 / 750.0 / 60.0)


def test_human_no_signal_when_buffer_tiny():
    h = human_spectrum([800.0, 810.0])
    assert not h["has_signal"]
    assert h["peaks"]["breath"] is None


def test_baddle_breath_and_heart_peaks():
    # baddle's breath/heart = the chem-driven expressed rate (bio_rhythm)
    b = baddle_spectrum(0.22, 1.4)
    _near(b["peaks"]["breath"], 0.22)
    _near(b["peaks"]["heart"], 1.4)


def test_baddle_thinking_band_from_cortical_velocity():
    # cortical units advancing at 1.8 Hz → velocity = 2π·f·dt rad/tick
    dt = 0.2
    vel = np.full(64, 2 * np.pi * 1.8 * dt)
    act = np.ones(64)
    b = baddle_spectrum(0.25, 1.0, cortical_velocities=vel, cortical_activation=act)
    _near(b["peaks"]["thinking"], 1.8)


def test_baddle_out_of_band_peaks_none():
    # rates outside the bio bands are dropped (None), but baddle is always alive
    b = baddle_spectrum(0.005, 4.0)
    assert b["has_signal"]
    assert b["peaks"]["breath"] is None
    assert b["peaks"]["heart"] is None


def test_peak_align_octave_symmetry():
    assert _peak_align(0.25, 0.25) > 0.99
    # an octave apart → low
    assert _peak_align(0.25, 0.5) < 0.1
    # ×k and ÷k equal (log-symmetric)
    assert abs(_peak_align(0.2, 0.3) - _peak_align(0.3, 0.2)) < 1e-9


def test_resonance_high_when_peaks_aligned():
    hp = {"breath": 0.25, "heart": 1.25}
    bp = {"breath": 0.25, "heart": 1.25}
    r = resonance(hp, bp)
    assert r["value"] > 0.95
    assert r["band"] == "резонанс"


def test_resonance_low_when_peaks_diverge():
    hp = {"breath": 0.15, "heart": 1.0}
    bp = {"breath": 0.4, "heart": 2.0}
    r = resonance(hp, bp)
    assert r["value"] < 0.33
    assert r["band"] == "расхождение"


def test_resonance_no_signal():
    r = resonance({"breath": None, "heart": None}, {"breath": None, "heart": None})
    assert r["value"] == 0.0
    assert r["band"] == "нет сигнала"


def test_resonance_lead_direction():
    r = resonance({"breath": 0.2, "heart": 1.0}, {"breath": 0.3, "heart": 1.0})
    assert r["lead"] == "baddle"
    r2 = resonance({"breath": 0.3, "heart": 1.0}, {"breath": 0.2, "heart": 1.0})
    assert r2["lead"] == "человек"


def test_full_pipeline_human_and_baddle_resonate():
    """End-to-end: same breath/heart drive → human + baddle peaks coincide."""
    rr = _synthetic_rr(baseline_rr_ms=800.0, breath_hz=0.25)
    h = human_spectrum(rr)
    # baddle's expressed rhythm entrained to the same breath/heart (Path B chem)
    b = baddle_spectrum(0.25, 1.25)
    r = resonance(h["peaks"], b["peaks"])
    assert r["value"] > 0.6
    assert len(h["power"]) == len(b["power"]) == len(log_freq_grid())
