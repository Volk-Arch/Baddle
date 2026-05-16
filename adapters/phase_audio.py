"""V1 AudioPhaseAdapter port — audio waveform → cortical channel phases.

Port of v1/src/wave_engine/adapters.py:AudioPhaseAdapter (lightweight,
no external audio deps — just numpy). Production substitute: librosa MFCC
+ pitch + prosody contour для richer representation.

Features (6 lightweight, no librosa):
  - Energy (mean |amplitude|)
  - Variance (std)
  - Spectral centroid (FFT-derived freq centroid)
  - Zero-crossing rate (voicing/noise proxy)
  - Spectral rolloff (freq below 85% energy)
  - Spectral spread (variance around centroid)

Each feature normalized via tanh → [-1, 1] → phase [0, 2π].

V2 integration: writes к Runtime.cortical_channels slot [11, 19) (8 slots).
First 6 slots = features; remaining 2 slots = derived (energy×centroid,
spread×rolloff cross-terms) для full 8-slot fill.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


class AudioPhaseAdapter:
    """Audio waveform → phases array via lightweight spectral features.

    n_phases output channels:
      - 1-6: raw features (energy, var, centroid, zcr, rolloff, spread)
      - 7-8: cross-terms (energy×centroid, spread×rolloff) — fills 8 slots
        для V2 cortical resonator audio slot allocation
    """

    def __init__(self, n_phases: int = 8):
        self.n_phases = n_phases

    def encode(self, audio: Optional[np.ndarray]) -> np.ndarray:
        """Waveform array → (n_phases,) phases ∈ [0, 2π).

        Silent / empty input → zeros (no signal to encode).
        """
        if audio is None or len(audio) == 0:
            return np.zeros(self.n_phases)
        x = np.asarray(audio, dtype=np.float64)

        # Time-domain features
        energy = float(np.mean(np.abs(x)))
        variance = float(np.std(x))

        # Spectral features via FFT
        fft = np.abs(np.fft.rfft(x))
        total_e = float(fft.sum())
        n_freqs = max(len(fft) - 1, 1)
        if total_e > 1e-9:
            freqs = np.arange(len(fft), dtype=np.float64)
            centroid = float((freqs * fft).sum() / total_e / n_freqs)
            spread = float(
                np.sqrt(
                    ((freqs - centroid * n_freqs) ** 2 * fft).sum() / total_e
                ) / n_freqs
            )
            cumsum = np.cumsum(fft)
            rolloff_idx = int(np.searchsorted(cumsum, 0.85 * total_e))
            rolloff = float(rolloff_idx / n_freqs)
        else:
            centroid = spread = rolloff = 0.0

        # Zero-crossing rate
        if len(x) > 1:
            zcr = float(np.mean(np.diff(np.sign(x)) != 0))
        else:
            zcr = 0.0

        # Cross-terms (slots 7-8) — capture feature interactions
        energy_x_centroid = energy * centroid
        spread_x_rolloff = spread * rolloff

        all_features = np.array([
            energy, variance, centroid, zcr, rolloff, spread,
            energy_x_centroid, spread_x_rolloff,
        ])
        # Normalize via tanh — bounded к [-1, 1]
        normalized = np.tanh(all_features * 2 - 1)
        # Map [-1, 1] → [0, 2π]
        phases = (normalized + 1) * np.pi
        return (phases[:self.n_phases]) % (2 * np.pi)

    def encode_silent(self) -> np.ndarray:
        """Silent input shortcut — explicit zeros."""
        return np.zeros(self.n_phases)
