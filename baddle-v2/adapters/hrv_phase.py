"""HRV phase extraction (Path A — direct oscillator coupling).

См. ../../docs/target-architecture.md § HRV hybrid pipeline.

Path A: phase extraction (Hilbert / cumulative beat angle) → fast oscillator
units в state vector lattice. Body rhythm constrains substrate dynamics.

Two phase channels supported:
- hr_phase (heart rate) ~ 0.5-2 Hz — cumulative beat angle (each RR = 2π)
- breath_phase ~ 0.1-0.3 Hz — derived от detrended RR oscillation (RSA peak)

`typing_rate` phase — TBD (requires keystroke timestamps).
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np


def hr_phase_from_rr(
    rr_intervals: list[float],
    current_phase: float = 0.0,
) -> float:
    """Cumulative HR phase angle. Each beat advances 2π.

    Args:
        rr_intervals: RR intervals в ms (each beat-to-beat interval).
        current_phase: previous phase (radians) для continuous tracking.

    Returns:
        New phase ∈ [0, 2π).
    """
    if not rr_intervals:
        return current_phase % (2 * math.pi)
    # Каждый RR = один full cycle (heart beat = one period)
    new_phase = current_phase + 2 * math.pi * len(rr_intervals)
    return new_phase % (2 * math.pi)


def breath_phase_from_rr(rr_intervals: list[float]) -> Optional[float]:
    """Extract instantaneous breath phase via Hilbert-like analysis.

    Method:
    1. Detrend RR (remove mean to isolate oscillation)
    2. Resample uniform 4Hz (interp)
    3. FFT, isolate respiratory band (0.15-0.4 Hz)
    4. Inverse FFT → analytic signal
    5. Phase = angle of latest sample

    Returns:
        Phase ∈ [0, 2π) или None если insufficient data / no breath signal.
    """
    if len(rr_intervals) < 10:
        return None

    try:
        time_points = np.cumsum([0] + rr_intervals[:-1])
        total_time = float(time_points[-1] + rr_intervals[-1])
        sampling_rate = 4.0
        num_samples = int(total_time / (1000.0 / sampling_rate))
        if num_samples < 10:
            return None

        uniform_time = np.linspace(0, total_time, num_samples)
        interpolated = np.interp(uniform_time, time_points, rr_intervals)
        detrended = interpolated - np.mean(interpolated)

        # FFT + band-pass на breath band
        fft_values = np.fft.fft(detrended)
        fft_freq = np.fft.fftfreq(len(detrended), 1.0 / sampling_rate)
        band_mask = (np.abs(fft_freq) >= 0.15) & (np.abs(fft_freq) <= 0.4)
        if not np.any(band_mask):
            return None

        # Zero out off-band, inverse FFT → narrow-band analytic signal
        fft_band = np.where(band_mask, fft_values, 0.0)
        # Hilbert-style: keep positive frequencies only (analytic signal)
        analytic = np.zeros_like(fft_band, dtype=complex)
        n = len(fft_band)
        analytic[0] = fft_band[0]
        analytic[1:n // 2] = 2 * fft_band[1:n // 2]
        if n % 2 == 0:
            analytic[n // 2] = fft_band[n // 2]
        # negative frequencies → 0 already (analytic = upper half)
        signal = np.fft.ifft(analytic)

        last = signal[-1]
        if abs(last) < 1e-12:
            return None
        phase = math.atan2(last.imag, last.real) % (2 * math.pi)
        return phase
    except Exception:
        return None


def extract_hrv_phases(
    rr_intervals: list[float],
    hr_phase_prev: float = 0.0,
) -> dict[str, Optional[float]]:
    """Convenience: extract both HR + breath phases from RR buffer.

    Returns dict:
        hr_phase: cumulative beat angle (current beat position)
        breath_phase: instantaneous respiratory phase или None
    """
    return {
        "hr_phase": hr_phase_from_rr(rr_intervals, hr_phase_prev),
        "breath_phase": breath_phase_from_rr(rr_intervals),
    }
