"""StreamingTextAdapter — words delivered sequentially as wave events.

Replaces snapshot encoding (whole phrase → single 8-dim vector applied 1 tick)
с per-word streaming:
- push_text("calm relaxed peaceful") → words queued
- encode() each tick: возвращает текущее word embedding для ticks_per_word
  ticks, then advances к next, then zeros когда queue empty
- Words ARE the wave — temporal sequence через time, no audio conversion

Зависит от RealTextAdapter (text_adapter_real.py) — sentence-transformer
embedding per word + projection 384→8.
"""
from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np

from text_adapter_real import RealTextAdapter


class StreamingTextAdapter:
    """Per-word streaming. Each word activates 8 text channels для
    `ticks_per_word` ticks, then transitions к next word или zeros.

    Делает text first-class wave: phrase «calm relaxed peaceful» приходит
    как 3 word-events во времени, не один snapshot. Cohesion emerges
    когда consecutive words have related embeddings (semantic continuity).
    """
    n_channels = 8

    def __init__(self, words_per_second: float = 3.0, dt: float = 0.1,
                 model_name: str = "all-MiniLM-L6-v2", seed: int = 42):
        self._inner = RealTextAdapter(model_name=model_name, seed=seed)
        self._queue: deque[str] = deque()
        self._current_embed = np.zeros(self.n_channels)
        self._current_word: Optional[str] = None
        self._ticks_per_word = max(1, int(1.0 / max(words_per_second * dt, 1e-6)))
        self._ticks_since_advance = self._ticks_per_word  # ready для first word

    def push_text(self, text: str) -> None:
        """Queue words from text. Splits on whitespace."""
        if not text:
            return
        for word in text.split():
            self._queue.append(word)

    def has_pending(self) -> bool:
        """True если still words to deliver или current word not finished."""
        return bool(self._queue) or self._ticks_since_advance < self._ticks_per_word

    @property
    def current_word(self) -> Optional[str]:
        """Word currently being delivered (None если silent)."""
        return self._current_word

    def just_advanced(self) -> bool:
        """True если new word started this tick — useful для memory recording."""
        return self._ticks_since_advance == 1 and self._current_word is not None

    def encode(self, _ignored=None) -> np.ndarray:
        """Per-tick encoding. Advances word при ticks_per_word elapsed."""
        if self._ticks_since_advance >= self._ticks_per_word:
            if self._queue:
                next_word = self._queue.popleft()
                self._current_word = next_word
                self._current_embed = self._inner.encode(next_word)
                self._ticks_since_advance = 0
            else:
                self._current_word = None
                self._current_embed = np.zeros(self.n_channels)
        self._ticks_since_advance += 1
        return self._current_embed

    def reset(self) -> None:
        self._queue.clear()
        self._current_embed = np.zeros(self.n_channels)
        self._current_word = None
        self._ticks_since_advance = self._ticks_per_word
