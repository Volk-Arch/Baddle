"""HRV metrics — pure functions от RR intervals.

Time-domain: RMSSD / SDNN / pNN50 / heart_rate
Frequency-domain: LF / HF / LF/HF ratio (FFT)
HeartMath-style coherence (peak/total в 0.04-0.26 Hz band)
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np


def calculate_rmssd(rr_intervals: list[float]) -> Optional[float]:
    """RMSSD — parasympathetic tone. Higher = more relaxed."""
    if len(rr_intervals) < 2:
        return None
    differences = [(rr_intervals[i + 1] - rr_intervals[i]) ** 2
                   for i in range(len(rr_intervals) - 1)]
    if not differences:
        return None
    return math.sqrt(sum(differences) / len(differences))


def calculate_sdnn(rr_intervals: list[float]) -> Optional[float]:
    """SDNN — overall HRV (population std of RR)."""
    if len(rr_intervals) < 2:
        return None
    mean = sum(rr_intervals) / len(rr_intervals)
    variance = sum((x - mean) ** 2 for x in rr_intervals) / (len(rr_intervals) - 1)
    return math.sqrt(variance)


def calculate_pnn50(rr_intervals: list[float]) -> Optional[float]:
    """pNN50 — percent of RR diffs > 50ms."""
    if len(rr_intervals) < 2:
        return None
    count = sum(1 for i in range(len(rr_intervals) - 1)
                if abs(rr_intervals[i + 1] - rr_intervals[i]) > 50)
    return (count / (len(rr_intervals) - 1)) * 100


def _tachogram_fft(rr_intervals: list[float], sampling_rate: float = 4.0):
    """RR tachogram → `(fft_freq, fft_values)` after uniform resample + detrend,
    or `None` if too short. The shared resample→detrend→FFT preamble of every HRV
    spectral read (band powers, coherence, breath phase); callers differ only in
    what they extract from the spectrum and wrap this in their own try/except."""
    if len(rr_intervals) < 10:
        return None
    time_points = np.cumsum([0] + rr_intervals[:-1])
    total_time = float(time_points[-1] + rr_intervals[-1])
    num_samples = int(total_time / (1000.0 / sampling_rate))
    if num_samples < 10:
        return None
    uniform_time = np.linspace(0, total_time, num_samples)
    interpolated_rr = np.interp(uniform_time, time_points, rr_intervals)
    detrended = interpolated_rr - np.mean(interpolated_rr)
    fft_values = np.fft.fft(detrended)
    fft_freq = np.fft.fftfreq(len(detrended), 1.0 / sampling_rate)
    return fft_freq, fft_values


def calculate_frequency_domain(
    rr_intervals: list[float], sampling_rate: float = 4.0,
) -> dict[str, Optional[float]]:
    """LF/HF via FFT. LF=sympathetic+vagal, HF=parasympathetic.

    Bands:
        LF: 0.04-0.15 Hz
        HF: 0.15-0.4 Hz
    """
    try:
        spec = _tachogram_fft(rr_intervals, sampling_rate)
        if spec is None:
            return {"lf": None, "hf": None, "lf_hf_ratio": None}
        fft_freq, fft_values = spec
        power = np.abs(fft_values) ** 2

        lf_mask = (fft_freq >= 0.04) & (fft_freq <= 0.15)
        hf_mask = (fft_freq >= 0.15) & (fft_freq <= 0.4)

        lf_power = float(np.sum(power[lf_mask])) if np.any(lf_mask) else 0.0
        hf_power = float(np.sum(power[hf_mask])) if np.any(hf_mask) else 0.0

        lf_hf_sum = lf_power + hf_power
        if lf_hf_sum > 0:
            lf_nu = (lf_power / lf_hf_sum) * 100
            hf_nu = (hf_power / lf_hf_sum) * 100
        else:
            lf_nu = None
            hf_nu = None

        lf_hf_ratio = lf_power / hf_power if hf_power > 0 else None
        return {"lf": lf_nu, "hf": hf_nu, "lf_hf_ratio": lf_hf_ratio}
    except Exception:
        return {"lf": None, "hf": None, "lf_hf_ratio": None}


def calculate_hrv_band_powers(
    rr_intervals: list[float], sampling_rate: float = 4.0,
) -> dict[str, Optional[float]]:
    """Raw HRV band powers (workstream b.4) — VLF / LF / HF + LF/HF ratio.

    Sister к `calculate_frequency_domain` (which returns normalised units
    `lf_nu` / `hf_nu` ∈ [0, 100]). Here we expose RAW absolute power +
    add VLF (< 0.04 Hz). State_snapshot consumes for the FFT-lens view —
    raw powers preserve magnitude scaling literature uses.

    Bands (standard HRV literature):
        VLF: 0 - 0.04 Hz   — long-period autonomic baseline drift
        LF:  0.04 - 0.15   — sympathetic + vagal
        HF:  0.15 - 0.4    — parasympathetic (respiratory sinus arrhythmia)
    """
    try:
        spec = _tachogram_fft(rr_intervals, sampling_rate)
        if spec is None:
            return {"vlf": None, "lf": None, "hf": None, "lf_hf_ratio": None}
        fft_freq, fft_values = spec
        power = np.abs(fft_values) ** 2

        vlf_mask = (fft_freq >= 0.0) & (fft_freq < 0.04)
        lf_mask = (fft_freq >= 0.04) & (fft_freq < 0.15)
        hf_mask = (fft_freq >= 0.15) & (fft_freq < 0.4)

        vlf_power = float(np.sum(power[vlf_mask])) if np.any(vlf_mask) else 0.0
        lf_power = float(np.sum(power[lf_mask])) if np.any(lf_mask) else 0.0
        hf_power = float(np.sum(power[hf_mask])) if np.any(hf_mask) else 0.0

        lf_hf_ratio = lf_power / hf_power if hf_power > 0 else None
        return {
            "vlf": vlf_power,
            "lf": lf_power,
            "hf": hf_power,
            "lf_hf_ratio": lf_hf_ratio,
        }
    except Exception:
        return {"vlf": None, "lf": None, "hf": None, "lf_hf_ratio": None}


def calculate_coherence(rr_intervals: list[float]) -> Optional[float]:
    """HRV coherence [0-1] — HeartMath-style peak/total в 0.04-0.26 Hz band.

    High = clear dominant frequency (around 0.1 Hz, breathing-heart sync).
    Low = noisy spectrum, no dominant peak.
    """
    try:
        spec = _tachogram_fft(rr_intervals)
        if spec is None:
            return None
        fft_freq, fft_values = spec
        power = np.abs(fft_values) ** 2

        coh_mask = (fft_freq >= 0.04) & (fft_freq <= 0.26)
        if not np.any(coh_mask):
            return None

        coh_power = power[coh_mask]
        total_in_band = float(np.sum(coh_power))
        if total_in_band <= 0:
            return 0.0

        peak_power = float(np.max(coh_power))
        coherence = peak_power / total_in_band
        return min(1.0, coherence * 2.0)
    except Exception:
        return None


def calculate_hrv_metrics(rr_intervals: list[float]) -> dict[str, Optional[float]]:
    """All-in-one HRV summary."""
    if not rr_intervals or len(rr_intervals) < 2:
        return {
            "rmssd": None, "sdnn": None, "pnn50": None,
            "lf": None, "hf": None, "lf_hf_ratio": None,
            "coherence": None, "heart_rate": None,
        }

    mean_rr = sum(rr_intervals) / len(rr_intervals)
    heart_rate = 60000.0 / mean_rr if mean_rr > 0 else None

    metrics: dict[str, Optional[float]] = {
        "rmssd": calculate_rmssd(rr_intervals),
        "sdnn": calculate_sdnn(rr_intervals),
        "pnn50": calculate_pnn50(rr_intervals),
        "heart_rate": heart_rate,
    }

    if len(rr_intervals) >= 10:
        metrics.update(calculate_frequency_domain(rr_intervals))
        metrics["coherence"] = calculate_coherence(rr_intervals)
    else:
        metrics.update({"lf": None, "hf": None, "lf_hf_ratio": None, "coherence": None})

    return metrics


# Metric → Path-B sensor-name map (median_baddle.json keys), shared by the real
# (polar) and simulated HRV sensors' snapshot push.
_HRV_SENSOR_NAMES = {
    "rmssd": "hrv_rmssd",
    "coherence": "hrv_coherence",
    "lf_hf_ratio": "hrv_stress",
    "heart_rate": "heart_rate",
}


def hrv_stream_metrics(
    rr_intervals: list[float],
) -> tuple[dict[str, float], dict[str, Optional[float]]]:
    """`({sensor_name: value}, full_metrics)` for an HRV snapshot — the metric→
    sensor mapping the polar + simulated sensors both feed to Path B posteriors.
    The stream dict carries only the mappable metrics that came back non-None."""
    metrics = calculate_hrv_metrics(list(rr_intervals))
    stream = {
        sensor: float(metrics[key])
        for key, sensor in _HRV_SENSOR_NAMES.items()
        if metrics.get(key) is not None
    }
    return stream, metrics
