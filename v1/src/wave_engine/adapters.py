"""adapter.py — modality → channel phases conversion.

Все adapters follow same Protocol: `encode(signal) → np.ndarray[n_channels]`
with values в [0, 2π]. Это позволяет любую modality drive resonator через
unified phase coupling pipeline.

Adapters:
    PhaseTextAdapter         — text → 24 phases (sentence-transformer)
    StreamingPhaseAdapter    — per-word streaming с slerp interpolation
    HRVPhaseAdapter          — heart rate variability → 3 phases
    AudioPhaseAdapter        — audio prosody → 4 phases (lightweight)

Phase encoding convention: (normalized_value + 1) × π → [0, 2π].
"""
from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np


class PhaseTextAdapter:
    """Text → channel phases via sentence-transformer + projection.

    Pipeline:
        1. sentence-transformer encode (384-dim unit-norm)
        2. Random orthonormal projection (n_channels × 384) → n_channels-dim
        3. Scale × √(384/n_channels) для magnitude preservation
        4. tanh squash → [-1, 1]
        5. Map к phases: (value + 1) × π → [0, 2π]
    """
    _model = None
    _projection = None

    def __init__(self, n_channels: int = 24, model_name: str = "all-MiniLM-L6-v2",
                 seed: int = 42):
        self.n_channels = n_channels
        self._scale = float(np.sqrt(384 / n_channels))
        self._ensure_model()
        if type(self)._projection is None:
            rng = np.random.default_rng(seed)
            random_matrix = rng.standard_normal((384, 384))
            q, _ = np.linalg.qr(random_matrix)
            type(self)._projection = q[:, :n_channels].T

    @classmethod
    def _ensure_model(cls):
        if cls._model is None:
            from sentence_transformers import SentenceTransformer
            cls._model = SentenceTransformer("all-MiniLM-L6-v2")

    def encode(self, text: Optional[str]) -> np.ndarray:
        if not text:
            return np.zeros(self.n_channels)
        full = self._model.encode(text, convert_to_numpy=True, show_progress_bar=False)
        projected = (self._projection @ full) * self._scale
        normalized = np.tanh(projected)
        # Map [-1, 1] → [0, 2π]
        phases = (normalized + 1.0) * np.pi
        return phases


class StreamingPhaseAdapter:
    """Per-word streaming с slerp interpolation на круге.

    Phase interpolation использует slerp через complex exponentials —
    линейная интерполация phase прыгает через 0/2π discontinuity. С slerp
    smooth transitions independent of where на круге phases сидят.
    """

    def __init__(self, words_per_tick: float = 0.1, n_channels: int = 24,
                 seed: int = 42):
        self.n_channels = n_channels
        self.words_per_tick = words_per_tick
        self.ticks_per_word = max(1, int(round(1.0 / words_per_tick)))
        self._inner = PhaseTextAdapter(n_channels=n_channels, seed=seed)
        self._queue: deque[str] = deque()
        self._prev_phases = np.zeros(n_channels)
        self._current_phases = np.zeros(n_channels)
        self._current_word: Optional[str] = None
        self._ticks_since_advance = self.ticks_per_word

    def push_text(self, text: str) -> None:
        if not text:
            return
        for word in text.split():
            self._queue.append(word)

    def has_pending(self) -> bool:
        return bool(self._queue) or self._ticks_since_advance < self.ticks_per_word

    @property
    def current_word(self) -> Optional[str]:
        return self._current_word

    def at_peak(self) -> bool:
        return (self._current_word is not None
                and self._ticks_since_advance == self.ticks_per_word // 2)

    def encode(self) -> np.ndarray:
        # Advance to next word if current slot exhausted
        if self._ticks_since_advance >= self.ticks_per_word:
            self._prev_phases = self._current_phases.copy()
            if self._queue:
                next_word = self._queue.popleft()
                self._current_word = next_word
                self._current_phases = self._inner.encode(next_word)
            else:
                self._current_word = None
                self._current_phases = np.zeros(self.n_channels)
            self._ticks_since_advance = 0

        # Slerp на круге через complex exponentials (не linear interp в углах)
        t = self._ticks_since_advance / self.ticks_per_word
        blend = 0.5 * (1 - np.cos(np.pi * t))
        prev_x = np.cos(self._prev_phases)
        prev_y = np.sin(self._prev_phases)
        curr_x = np.cos(self._current_phases)
        curr_y = np.sin(self._current_phases)
        x = (1 - blend) * prev_x + blend * curr_x
        y = (1 - blend) * prev_y + blend * curr_y
        result = np.arctan2(y, x) % (2 * np.pi)

        self._ticks_since_advance += 1
        return result

    def reset(self) -> None:
        self._queue.clear()
        self._prev_phases = np.zeros(self.n_channels)
        self._current_phases = np.zeros(self.n_channels)
        self._current_word = None
        self._ticks_since_advance = self.ticks_per_word


# ── HRV adapter ──────────────────────────────────────────────────────────


class HRVPhaseAdapter:
    """Heart rate variability → channel phases.

    Input form 1: scalar HRV ∈ [0, 1] (already normalized).
        - 0 = autonomic stress (low variability, sympathetic dominance)
        - 1 = vagal tone high (parasympathetic, recovery)

    Input form 2: raw RR intervals (ms array) — RMSSD computed internally,
        scaled через tanh(RMSSD / 50ms) — 50 ms midpoint biological norm.

    Output: n_channels phases (rad). Multiple nonlinear projections дают
    encoding richness — similar к biological cell type diversity (different
    cells respond к same HRV via different transfer functions).
    """

    def __init__(self, n_channels: int = 3):
        self.n_channels = n_channels

    def encode(self, hrv: Optional[float]) -> np.ndarray:
        """Scalar HRV in [0, 1] → phases."""
        if hrv is None:
            return np.zeros(self.n_channels)
        h = float(np.clip(hrv, 0.0, 1.0))
        # Multiple encodings — linear / cyclical / saturating
        all_phases = np.array([
            (2 * h) * np.pi,                          # linear
            (np.sin(h * np.pi) + 1) * np.pi,          # cyclical
            (np.tanh(2 * h - 1) + 1) * np.pi,         # saturating
            (h ** 2) * 2 * np.pi,                     # quadratic
            (1 - np.cos(h * np.pi)) * np.pi,          # raised cosine
            np.exp(-(h - 0.5) ** 2 * 8) * 2 * np.pi,  # gaussian peak
        ])
        return (all_phases[:self.n_channels]) % (2 * np.pi)

    def encode_rr_intervals(self, rr_intervals_ms: Optional[np.ndarray]) -> np.ndarray:
        """Raw RR intervals (ms) → RMSSD → normalized scalar → phases.

        RMSSD = √mean(diff(RR)²) — standard time-domain HRV metric.
        Healthy adults RMSSD ~ 20-60 ms. tanh(RMSSD/50) maps к [0, 1] roughly.
        """
        if rr_intervals_ms is None or len(rr_intervals_ms) < 2:
            return np.zeros(self.n_channels)
        rr = np.asarray(rr_intervals_ms, dtype=np.float64)
        diffs = np.diff(rr)
        rmssd = float(np.sqrt(np.mean(diffs ** 2)))
        hrv_scalar = float(np.tanh(rmssd / 50.0))  # midpoint 50 ms
        return self.encode(hrv_scalar)


# ── Audio adapter ────────────────────────────────────────────────────────


class AudioPhaseAdapter:
    """Audio prosody → channel phases (lightweight, no librosa).

    Input: numpy waveform array.
    Features extracted (no external deps):
        - Energy (mean |amplitude|)
        - Variance (std)
        - Spectral centroid (FFT-derived frequency centroid)
        - Zero-crossing rate (proxy для voicing/noise)
        - Spectral rolloff (frequency below which 85% energy concentrated)
        - Spectral spread (variance around centroid)

    Each feature normalized via tanh → [-1, 1] → phase [0, 2π].

    Production: добавить librosa MFCC + pitch + prosody contour для richer
    representation. Lightweight version sufficient для prototype.
    """

    def __init__(self, n_channels: int = 4):
        self.n_channels = n_channels

    def encode(self, audio: Optional[np.ndarray]) -> np.ndarray:
        if audio is None or len(audio) == 0:
            return np.zeros(self.n_channels)
        x = np.asarray(audio, dtype=np.float64)

        energy = float(np.mean(np.abs(x)))
        var = float(np.std(x))

        # Spectral features через FFT
        fft = np.abs(np.fft.rfft(x))
        total_e = float(fft.sum())
        if total_e > 1e-9:
            freqs = np.arange(len(fft), dtype=np.float64)
            # Spectral centroid — normalized к [0, 1] dividing by len
            centroid = float((freqs * fft).sum() / total_e / max(len(fft) - 1, 1))
            # Spectral spread (variance around centroid)
            spread = float(np.sqrt(((freqs - centroid * (len(fft) - 1)) ** 2 * fft).sum()
                                   / total_e) / max(len(fft) - 1, 1))
            # Spectral rolloff — freq index below which 85% energy
            cumsum = np.cumsum(fft)
            rolloff_idx = int(np.searchsorted(cumsum, 0.85 * total_e))
            rolloff = float(rolloff_idx / max(len(fft) - 1, 1))
        else:
            centroid = spread = rolloff = 0.0

        # Zero-crossing rate
        if len(x) > 1:
            zcr = float(np.mean(np.diff(np.sign(x)) != 0))
        else:
            zcr = 0.0

        all_features = np.array([energy, var, centroid, zcr, rolloff, spread])
        # Normalize via tanh — maps unbounded к [-1, 1]
        normalized = np.tanh(all_features * 2 - 1)
        # Map [-1, 1] → [0, 2π]
        phases = (normalized + 1) * np.pi
        return (phases[:self.n_channels]) % (2 * np.pi)
