"""Spectral decomposition — FFT lens over substrate's oscillatory layers.

Workstream b в `docs/diffusion-paradigm.md`. Pure functions over already-
buffered phase / body time-series. Composes existing primitives (`numpy.fft`
over windowed buffers) — no new state mechanic.

Useful в both additive и subtractive frame: gives substrate spectral self-
view (which carrier wavelengths dominate, where coupling locks, body's
autonomic band balance). Ships independently — gates nothing.

`body_spectrum(buffer)` — temporal FFT over body[3] rolling buffer.
`cortical_spectrum(phases)` — spatial FFT over N=64 cortical phase ring.
`phase_locking_value(a, b)` — coupling strength between two phase series.
"""

from __future__ import annotations

import numpy as np


# ── Tunables (data parameter table в diffusion-paradigm.md § b) ────────

# Rolling buffer of body snapshots — 200 ticks (~40 s @ 5 Hz tick rate).
# Lower bound 0.04 Hz LF band needs ≥ 25 s window.
BODY_BUFFER_SIZE = 200

# Sample interval per body tick (loop dt). 5 Hz default → 0.2 s.
BODY_SAMPLE_DT = 0.2

# Min buffer fill before spectrum is meaningful — Hann window + ≥ 4 cycles
# of slowest band of interest.
BODY_MIN_SAMPLES = 32


# Standard autonomic bands (Hz). HRV literature convention.
_BANDS = (
    ("VLF", 0.0, 0.04),
    ("LF",  0.04, 0.15),
    ("HF",  0.15, 0.4),
)


def _band_powers(spectrum: np.ndarray, freqs: np.ndarray) -> dict:
    """Sum spectral power в the 3 autonomic bands + identify peak freq."""
    out: dict[str, float] = {}
    for name, lo, hi in _BANDS:
        mask = (freqs >= lo) & (freqs < hi)
        out[name] = float(spectrum[mask].sum())
    out["peak"] = float(freqs[int(np.argmax(spectrum))])
    return out


def body_spectrum(body_buffer: np.ndarray) -> dict:
    """Temporal FFT over the body[3] rolling buffer.

    `body_buffer` shape `(N, 3)` — N последних body snapshots (breath /
    hr / typing — V2 body axes). Hann window suppresses spectral leakage.

    Returns per-axis VLF / LF / HF band powers + peak frequency. Empty /
    too-short buffer → empty band dicts.
    """
    arr = np.asarray(body_buffer, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < BODY_MIN_SAMPLES or arr.shape[1] < 3:
        empty = {"VLF": 0.0, "LF": 0.0, "HF": 0.0, "peak": 0.0}
        return {"breath": dict(empty), "hr": dict(empty), "typing": dict(empty)}
    n = arr.shape[0]
    window = np.hanning(n)[:, None]
    spectrum = np.abs(np.fft.rfft(arr * window, axis=0))
    freqs = np.fft.rfftfreq(n, d=BODY_SAMPLE_DT)
    return {
        "breath": _band_powers(spectrum[:, 0], freqs),
        "hr":     _band_powers(spectrum[:, 1], freqs),
        "typing": _band_powers(spectrum[:, 2], freqs),
    }


def cortical_spectrum(phases: np.ndarray) -> dict:
    """Spatial FFT over N=64 cortical phase ring.

    Represents each unit as `exp(i·phi)` on the unit circle, runs FFT
    across the ring (spatial axis), and reports:

      - `peak_freq` — dominant spatial wavelength index (1..N/2).
        High = fine-grained pattern; low = coarse field.
      - `power_top3` — top-3 spatial-frequency powers (descending).
      - `uniformity` — std/mean ratio of the power spectrum. Low =
        flat / no structure; high = sharply peaked structure.

    DC bin (mean direction) dropped — captures uniform offset, not
    structure.
    """
    arr = np.asarray(phases, dtype=float)
    if arr.size < 2:
        return {"peak_freq": 0, "power_top3": [0.0, 0.0, 0.0], "uniformity": 0.0}
    complex_field = np.exp(1j * arr)
    spectrum = np.fft.fft(complex_field)
    half = arr.size // 2
    power = (np.abs(spectrum[1:half + 1]) ** 2).astype(float)
    if power.size == 0:
        return {"peak_freq": 0, "power_top3": [0.0, 0.0, 0.0], "uniformity": 0.0}
    peak_idx = int(np.argmax(power)) + 1   # +1 because we dropped DC bin
    top3 = sorted([float(x) for x in power], reverse=True)[:3]
    while len(top3) < 3:
        top3.append(0.0)
    mean_p = float(power.mean())
    uniformity = float(power.std() / mean_p) if mean_p > 0 else 0.0
    return {
        "peak_freq": peak_idx,
        "power_top3": top3,
        "uniformity": uniformity,
    }


def phase_locking_value(
    phases_a: np.ndarray, phases_b: np.ndarray,
) -> float:
    """Phase Locking Value (PLV) ∈ [0, 1] — coupling strength between
    two oscillatory phase series. 1 = perfect lock, 0 = independent.

    `|⟨exp(i·(φ_a − φ_b))⟩|`. Standard в neuroscience cross-spectral
    coupling literature.
    """
    a = np.asarray(phases_a, dtype=float)
    b = np.asarray(phases_b, dtype=float)
    if a.shape != b.shape or a.size == 0:
        return 0.0
    return float(np.abs(np.mean(np.exp(1j * (a - b)))))
