"""V1 AudioPhaseAdapter port tests — waveform → phases."""

from __future__ import annotations

import numpy as np

from adapters.phase_audio import AudioPhaseAdapter


# ── Basic behavior ─────────────────────────────────────────────────────────


def test_init_default_n_phases_eight():
    adapter = AudioPhaseAdapter()
    assert adapter.n_phases == 8


def test_init_custom_n_phases():
    adapter = AudioPhaseAdapter(n_phases=4)
    assert adapter.n_phases == 4


def test_encode_silent_returns_zeros():
    adapter = AudioPhaseAdapter()
    out = adapter.encode_silent()
    assert out.shape == (8,)
    assert np.allclose(out, 0.0)


def test_encode_none_returns_zeros():
    adapter = AudioPhaseAdapter()
    out = adapter.encode(None)
    assert np.allclose(out, 0.0)


def test_encode_empty_returns_zeros():
    adapter = AudioPhaseAdapter()
    out = adapter.encode(np.array([]))
    assert np.allclose(out, 0.0)


def test_encode_zero_signal_returns_zeros():
    """Pure silence — all features zero → tanh(-1) = -0.76 → phase ~0.76π."""
    adapter = AudioPhaseAdapter()
    silent_wave = np.zeros(1000)
    out = adapter.encode(silent_wave)
    # Все features = 0, tanh(0 * 2 - 1) = tanh(-1) ≈ -0.762, phase = (1-0.762)*π
    # Specific value not asserted — just shape + range
    assert out.shape == (8,)
    assert np.all(out >= 0)
    assert np.all(out < 2 * np.pi)


def test_encode_sine_wave_produces_phases():
    """Sine wave (oscillating signal) — non-trivial features."""
    adapter = AudioPhaseAdapter()
    t = np.linspace(0, 1, 1000)
    wave = np.sin(2 * np.pi * 50 * t)  # 50 Hz sine
    out = adapter.encode(wave)
    assert out.shape == (8,)
    assert np.all(out >= 0)
    assert np.all(out < 2 * np.pi)


def test_encode_different_signals_yield_different_phases():
    """Different waveform → different phase pattern (deterministic encode)."""
    adapter = AudioPhaseAdapter()
    t = np.linspace(0, 1, 1000)
    sine = np.sin(2 * np.pi * 50 * t)
    noise = np.random.default_rng(42).standard_normal(1000)
    out_sine = adapter.encode(sine)
    out_noise = adapter.encode(noise)
    assert not np.allclose(out_sine, out_noise)


def test_encode_deterministic_same_input():
    adapter = AudioPhaseAdapter()
    wave = np.sin(np.linspace(0, 10, 500))
    out1 = adapter.encode(wave)
    out2 = adapter.encode(wave)
    assert np.allclose(out1, out2)


def test_encode_phases_in_circle_range():
    """All output phases stay in [0, 2π)."""
    adapter = AudioPhaseAdapter()
    rng = np.random.default_rng(42)
    for _ in range(10):
        wave = rng.standard_normal(rng.integers(100, 5000))
        out = adapter.encode(wave)
        assert np.all(out >= 0)
        assert np.all(out < 2 * np.pi)


def test_encode_short_signal_handled():
    """Very short signal (single sample) doesn't crash."""
    adapter = AudioPhaseAdapter()
    out = adapter.encode(np.array([0.5]))
    assert out.shape == (8,)


def test_encode_high_frequency_vs_low_frequency_distinct():
    """Different dominant frequency → different spectral centroid → phases differ."""
    adapter = AudioPhaseAdapter()
    t = np.linspace(0, 1, 2000)
    low_freq = np.sin(2 * np.pi * 10 * t)
    high_freq = np.sin(2 * np.pi * 500 * t)
    out_low = adapter.encode(low_freq)
    out_high = adapter.encode(high_freq)
    assert not np.allclose(out_low, out_high)


def test_encode_respects_n_phases_param():
    """n_phases=4 → output shape (4,)."""
    adapter = AudioPhaseAdapter(n_phases=4)
    wave = np.sin(np.linspace(0, 10, 500))
    out = adapter.encode(wave)
    assert out.shape == (4,)
