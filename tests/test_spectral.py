"""Spectral decomposition primitives (workstream b — FFT lens).

Per `docs/diffusion-paradigm.md` workstream b. Pure-function tests on
synthetic signals: known sine waves should peak at expected bands.
"""

from __future__ import annotations

import numpy as np

from process.spectral import (
    BODY_BUFFER_SIZE,
    BODY_MIN_SAMPLES,
    BODY_SAMPLE_DT,
    body_spectrum,
    cortical_spectrum,
    phase_locking_value,
)


# ── body_spectrum ──────────────────────────────────────────────────────


def test_body_spectrum_empty_buffer_returns_zero_bands():
    out = body_spectrum(np.zeros((0, 3)))
    for axis in ("breath", "hr", "typing"):
        assert out[axis]["VLF"] == 0.0
        assert out[axis]["LF"] == 0.0
        assert out[axis]["HF"] == 0.0


def test_body_spectrum_below_min_samples_returns_zero_bands():
    arr = np.random.default_rng(0).normal(size=(BODY_MIN_SAMPLES - 1, 3))
    out = body_spectrum(arr)
    for axis in ("breath", "hr", "typing"):
        assert out[axis]["VLF"] == 0.0
        assert out[axis]["LF"] == 0.0
        assert out[axis]["HF"] == 0.0


def test_body_spectrum_hf_sine_peaks_in_hf_band():
    """A 0.25 Hz sine wave в breath axis → HF band dominates breath powers."""
    n = BODY_BUFFER_SIZE
    t = np.arange(n) * BODY_SAMPLE_DT
    sig = np.sin(2 * np.pi * 0.25 * t)
    buf = np.zeros((n, 3))
    buf[:, 0] = sig  # breath axis
    out = body_spectrum(buf)
    breath = out["breath"]
    assert breath["HF"] > breath["LF"]
    assert breath["HF"] > breath["VLF"]
    # Other axes flat — no power anywhere
    assert out["hr"]["HF"] == 0.0
    assert out["typing"]["HF"] == 0.0


def test_body_spectrum_lf_sine_peaks_in_lf_band():
    """A 0.1 Hz sine wave в hr axis → LF band dominates hr powers."""
    n = BODY_BUFFER_SIZE
    t = np.arange(n) * BODY_SAMPLE_DT
    sig = np.sin(2 * np.pi * 0.1 * t)
    buf = np.zeros((n, 3))
    buf[:, 1] = sig  # hr axis
    out = body_spectrum(buf)
    hr = out["hr"]
    assert hr["LF"] > hr["HF"]
    assert hr["LF"] > hr["VLF"]


def test_body_spectrum_peak_freq_close_to_input():
    """Peak frequency on the resolved grid should be within one bin
    of the input sine frequency."""
    n = BODY_BUFFER_SIZE
    target = 0.2
    t = np.arange(n) * BODY_SAMPLE_DT
    sig = np.sin(2 * np.pi * target * t)
    buf = np.zeros((n, 3))
    buf[:, 2] = sig
    out = body_spectrum(buf)
    bin_width = 1.0 / (n * BODY_SAMPLE_DT)
    assert abs(out["typing"]["peak"] - target) <= bin_width


# ── cortical_spectrum ──────────────────────────────────────────────────


def test_cortical_spectrum_empty_phases_returns_zero():
    out = cortical_spectrum(np.zeros(0))
    assert out["peak_freq"] == 0
    assert out["power_top3"] == [0.0, 0.0, 0.0]
    assert out["uniformity"] == 0.0


def test_cortical_spectrum_uniform_phases_low_structure():
    """All phases identical → no spatial variation → DC bin only, but
    we drop DC, so all non-DC powers ≈ 0."""
    phases = np.full(64, np.pi / 4)
    out = cortical_spectrum(phases)
    assert max(out["power_top3"]) < 1e-9


def test_cortical_spectrum_peak_at_spatial_frequency():
    """One full cycle around the N=64 ring (`exp(i·θ)` with θ stepping
    by 2π/64 across units) → peak at spatial frequency 1."""
    n = 64
    phases = np.linspace(0, 2 * np.pi, n, endpoint=False)
    out = cortical_spectrum(phases)
    assert out["peak_freq"] == 1


def test_cortical_spectrum_uniformity_high_when_sharply_peaked():
    """A clean spatial sine → power concentrated at single freq →
    high std/mean ratio."""
    n = 64
    phases = np.linspace(0, 2 * np.pi, n, endpoint=False)
    out = cortical_spectrum(phases)
    # std/mean ratio для one dominant + ~rest zeros: very high
    assert out["uniformity"] > 1.0


# ── phase_locking_value ────────────────────────────────────────────────


def test_phase_locking_value_perfect_lock_is_one():
    a = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    assert phase_locking_value(a, a) == 1.0


def test_phase_locking_value_constant_offset_still_locked():
    """Fixed phase offset preserves lock magnitude — |⟨e^(i·constant)⟩| = 1."""
    a = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    b = a + np.pi / 3
    assert phase_locking_value(a, b) == 1.0


def test_phase_locking_value_random_phases_low_coupling():
    rng = np.random.default_rng(seed=42)
    a = rng.uniform(0, 2 * np.pi, 200)
    b = rng.uniform(0, 2 * np.pi, 200)
    assert phase_locking_value(a, b) < 0.2


def test_phase_locking_value_shape_mismatch_returns_zero():
    assert phase_locking_value(np.zeros(5), np.zeros(8)) == 0.0


def test_phase_locking_value_empty_returns_zero():
    assert phase_locking_value(np.zeros(0), np.zeros(0)) == 0.0


# ── Runtime integration ────────────────────────────────────────────────


def test_runtime_body_buffer_populates_per_tick():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    assert len(rt._body_buffer) == 0
    rt.tick(5)
    assert len(rt._body_buffer) == 5


def test_runtime_body_buffer_caps_at_max():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    # Drive past maxlen — buffer should never exceed BODY_BUFFER_SIZE
    rt.tick(BODY_BUFFER_SIZE + 30)
    assert len(rt._body_buffer) == BODY_BUFFER_SIZE


def test_runtime_reset_clears_body_buffer():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt.tick(3)
    assert len(rt._body_buffer) == 3
    rt.reset()
    assert len(rt._body_buffer) == 0


def test_state_snapshot_exposes_spectral_body_keys():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    snap = rt.state_snapshot()
    assert "spectral_body" in snap
    sb = snap["spectral_body"]
    for axis in ("breath", "hr", "typing"):
        assert axis in sb
        for band in ("VLF", "LF", "HF", "peak"):
            assert band in sb[axis]


def test_state_snapshot_exposes_spectral_cortical_keys():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    snap = rt.state_snapshot()
    assert "spectral_cortical" in snap
    sc = snap["spectral_cortical"]
    assert "peak_freq" in sc
    assert "power_top3" in sc
    assert "uniformity" in sc


def test_state_snapshot_spectral_body_after_warm_buffer():
    """After enough ticks, body buffer hot enough для real FFT computation
    (non-zero bands в at least one axis from accumulated body motion)."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt.tick(BODY_MIN_SAMPLES + 5)
    snap = rt.state_snapshot()
    total = 0.0
    for axis in ("breath", "hr", "typing"):
        bands = snap["spectral_body"][axis]
        total += bands["VLF"] + bands["LF"] + bands["HF"]
    # Body phases evolve via Langevin — should accumulate some power
    assert total > 0.0


# ── PLV pairs (b.3) ─────────────────────────────────────────────────────


def test_runtime_cortical_mean_phase_buffer_populates_per_tick():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    assert len(rt._cortical_mean_phase_buffer) == 0
    rt.tick(5)
    assert len(rt._cortical_mean_phase_buffer) == 5


def test_runtime_reset_clears_cortical_mean_phase_buffer():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt.tick(3)
    rt.reset()
    assert len(rt._cortical_mean_phase_buffer) == 0


def test_state_snapshot_spectral_body_exposes_plv():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    snap = rt.state_snapshot()
    assert "plv" in snap["spectral_body"]
    plv = snap["spectral_body"]["plv"]
    for pair in ("breath_cortical", "hr_cortical", "breath_hr"):
        assert pair in plv
        assert 0.0 <= plv[pair] <= 1.0


def test_state_snapshot_spectral_body_plv_zero_cold_start():
    """Empty buffer → all PLV pairs == 0.0 fallback."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    snap = rt.state_snapshot()  # no tick yet
    plv = snap["spectral_body"]["plv"]
    assert plv == {
        "breath_cortical": 0.0, "hr_cortical": 0.0, "breath_hr": 0.0,
    }


def test_state_snapshot_spectral_body_plv_computed_after_ticks():
    """After ticks, PLV values are real floats (not necessarily nonzero —
    depends on coupling, но shape correct)."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt.tick(20)
    snap = rt.state_snapshot()
    plv = snap["spectral_body"]["plv"]
    for v in plv.values():
        assert isinstance(v, float)
        assert 0.0 <= v <= 1.0


# ── HRV bands (b.4) ─────────────────────────────────────────────────────


def test_calculate_hrv_band_powers_too_few_intervals():
    from adapters.hrv_metrics import calculate_hrv_band_powers
    out = calculate_hrv_band_powers([800.0] * 5)
    assert out == {"vlf": None, "lf": None, "hf": None, "lf_hf_ratio": None}


def test_calculate_hrv_band_powers_returns_three_bands():
    """Synthetic RR с breath modulation @ 0.25 Hz → HF dominates."""
    import math
    from adapters.hrv_metrics import calculate_hrv_band_powers
    rr = [800.0 + 50.0 * math.sin(2 * math.pi * 0.25 * i * 0.8)
          for i in range(120)]
    out = calculate_hrv_band_powers(rr)
    for k in ("vlf", "lf", "hf"):
        assert out[k] is not None
        assert out[k] >= 0.0
    assert out["hf"] > out["lf"]
    # LF/HF ratio < 1 when HF dominates
    assert out["lf_hf_ratio"] < 1.0


def test_state_snapshot_frequency_includes_hrv_bands_keys():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    snap = rt.state_snapshot()
    assert "hrv_bands" in snap
    for k in ("vlf", "lf", "hf", "lf_hf_ratio"):
        assert k in snap["hrv_bands"]


def test_state_snapshot_hrv_bands_populated_after_hrv_sim_ticks():
    """HRV simulator enabled + ticks → RR buffer fills → bands computed."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt.hrv_sim.start(rt.loop.ts)
    # Need RR events accumulated — at 5 Hz ticks, 0.8s RR → ~4 ticks per beat
    rt.tick(200)
    snap = rt.state_snapshot()
    bands = snap["hrv_bands"]
    # At least one band should be non-None now
    assert any(bands[k] is not None for k in ("vlf", "lf", "hf"))
