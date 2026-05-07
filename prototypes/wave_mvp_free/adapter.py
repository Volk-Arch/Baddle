"""adapter.py — text → channel phases conversion.

Текст конвертируется в channel phases через sentence-transformer + Xavier
projection. Phase encoding: (value + 1) × π → [0, 2π].

Streaming version delivers per-word с slerp interpolation на круге между
consecutive word embeddings — smooth phase transitions, не jumps.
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
